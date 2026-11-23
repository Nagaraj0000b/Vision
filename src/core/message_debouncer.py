import asyncio
import contextlib
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from src.core.auth_guard import AuthGuard
from src.domain.config import DebounceConfig
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.interfaces.channel import IMessagingChannel, MessageHandler

logger = logging.getLogger(__name__)


@dataclass
class _PendingBurst:
    """In-memory burst buffer for a single authenticated user."""

    user_id: str
    chat_id: str
    first_monotonic: float
    texts: list[str] = field(default_factory=list)
    timer_task: asyncio.Task[None] | None = None
    active_waiter: asyncio.Future[bool] | None = None


class MessageDebouncer:
    """Per-user burst coalescer, auth-first gate, and concurrency lock registry."""

    def __init__(
        self,
        guard: AuthGuard,
        handler: MessageHandler,
        channel: IMessagingChannel | None = None,
        config: DebounceConfig | None = None,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        """Initialize the debouncer wrapping ``handler`` with auth and per-user locks."""
        self._guard = guard
        self._handler = handler
        self._channel = channel
        self._config = config if config is not None else DebounceConfig()
        self._monotonic = monotonic if monotonic is not None else time.monotonic
        self._buffers: dict[str, _PendingBurst] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def get_lock(self, user_id: str) -> asyncio.Lock:
        """Return the per-user ``asyncio.Lock`` serializing turns for ``user_id``."""
        lock = self._locks.get(user_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[user_id] = lock
        return lock

    async def handle(self, message: IncomingMessage) -> OutgoingMessage | None:
        """Gate auth, bypass slash commands, coalesce burst texts, and serialize turns."""
        if not self._guard.is_allowed(message.user_id):
            return await self._handler(message)

        text = message.text.strip()
        if not text:
            return None

        if text.startswith("/"):
            command = text.split(maxsplit=1)[0].split("@", maxsplit=1)[0].lower()
            if command == "/clear":
                self._discard_user_buffer(message.user_id)
            return await self._handler(message)

        if not self._config.enabled:
            await self._send_typing_safe(message.chat_id)
            async with self.get_lock(message.user_id):
                return await self._handler(message)

        now = self._monotonic()
        user_id = message.user_id
        burst = self._buffers.get(user_id)
        if burst is None:
            burst = _PendingBurst(
                user_id=user_id,
                chat_id=message.chat_id,
                first_monotonic=now,
            )
            self._buffers[user_id] = burst
        else:
            burst.chat_id = message.chat_id
            self._cancel_burst_waiter(burst)

        burst.texts.append(text)
        elapsed = max(0.0, now - burst.first_monotonic)
        if (
            len(burst.texts) >= self._config.max_buffered_messages
            or elapsed >= self._config.max_wait_seconds
        ):
            self._buffers.pop(user_id, None)
            await self._send_typing_safe(message.chat_id)
            return await self._execute_burst(burst)

        delay = min(
            self._config.debounce_seconds,
            max(0.0, self._config.max_wait_seconds - elapsed),
        )
        waiter: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        burst.active_waiter = waiter
        burst.timer_task = asyncio.create_task(
            self._sleep_and_trigger(user_id, burst, waiter, delay),
            name=f"debounce-{user_id}",
        )

        await self._send_typing_safe(message.chat_id)
        should_flush = await waiter
        if not should_flush:
            return None
        return await self._execute_burst(burst)

    async def close(self) -> None:
        """Cancel all pending debounce timers and discard unsent buffers cleanly."""
        bursts = list(self._buffers.values())
        self._buffers.clear()
        tasks: list[asyncio.Task[None]] = []
        for burst in bursts:
            if burst.timer_task is not None and not burst.timer_task.done():
                burst.timer_task.cancel()
                tasks.append(burst.timer_task)
            if burst.active_waiter is not None and not burst.active_waiter.done():
                burst.active_waiter.set_result(False)
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _sleep_and_trigger(
        self,
        user_id: str,
        burst: _PendingBurst,
        waiter: asyncio.Future[bool],
        delay: float,
    ) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        if self._buffers.get(user_id) is burst and not waiter.done():
            self._buffers.pop(user_id, None)
            waiter.set_result(True)

    async def _execute_burst(self, burst: _PendingBurst) -> OutgoingMessage | None:
        coalesced = IncomingMessage(
            user_id=burst.user_id,
            chat_id=burst.chat_id,
            text="\n".join(burst.texts),
        )
        async with self.get_lock(burst.user_id):
            return await self._handler(coalesced)

    def _discard_user_buffer(self, user_id: str) -> None:
        burst = self._buffers.pop(user_id, None)
        if burst is not None:
            self._cancel_burst_waiter(burst)

    @staticmethod
    def _cancel_burst_waiter(burst: _PendingBurst) -> None:
        if burst.timer_task is not None and not burst.timer_task.done():
            burst.timer_task.cancel()
        burst.timer_task = None
        if burst.active_waiter is not None and not burst.active_waiter.done():
            burst.active_waiter.set_result(False)
        burst.active_waiter = None

    async def _send_typing_safe(self, chat_id: str) -> None:
        if self._channel is None:
            return
        try:
            await self._channel.send_typing(chat_id)
        except Exception:
            logger.warning(
                "Best-effort typing indicator failed for chat_id=%s",
                chat_id,
                exc_info=True,
            )
