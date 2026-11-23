import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from src.core.agent_loop import AgentLoop
from src.core.auth_guard import AuthGuard
from src.core.fact_memory import FactMemoryService
from src.core.retry_policy import (
    QUEUED_STATUS_TEXT,
    RETRY_BUSY_TEXT,
    RETRY_CANCELLED_TEXT,
    RETRY_TEMP_UNAVAILABLE_TEXT,
    new_retry_job,
)
from src.core.turn_runner import ConversationTurnRunner
from src.domain.config import MemoryConfig, RetryQueueConfig
from src.domain.errors import PermanentBrainError, TransientBrainError
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.domain.retry import RetryJob
from src.interfaces.brain import IChatBrain
from src.interfaces.channel import IMessagingChannel
from src.interfaces.memory import IMemoryStore
from src.interfaces.retry_queue import IRetryQueueStore

logger = logging.getLogger(__name__)

UNAUTHORIZED_REPLY = "🔒 This is a private bot. You do not have access."
HELP_REPLY = (
    "👋 Available commands:\n"
    "• /ping — check bot health\n"
    "• /model — show active brain and model\n"
    "• /memory — list your saved long-term memories\n"
    "• /forget <id|all> — delete a saved long-term memory\n"
    "• /clear — clear your short-term conversation history\n"
    "Or send any message to chat."
)
CLEAR_REPLY = "🧹 Conversation history cleared."
MEMORY_DISABLED_REPLY = "🧠 Long-term memory is currently disabled."
TIMEOUT_REPLY = "⏳ The brain took too long to respond. Please try again."
ERROR_REPLY = "⚠️ Sorry, something went wrong. Please try again."


class AgentOrchestrator:
    """Core message orchestrator enforcing auth, memory, retry queueing, and brain routing."""

    def __init__(
        self,
        guard: AuthGuard,
        brain: IChatBrain,
        memory: IMemoryStore,
        memory_config: MemoryConfig | None = None,
        fact_memory: FactMemoryService | None = None,
        retry_store: IRetryQueueStore | None = None,
        channel: IMessagingChannel | None = None,
        retry_config: RetryQueueConfig | None = None,
        agent_loop: AgentLoop | None = None,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the orchestrator with guard, brain, memory, and optional retry/tools."""
        self._guard = guard
        self._brain = brain
        self._memory = memory
        self._fact_memory = fact_memory
        self._retry_store = retry_store
        self._channel = channel
        self._retry_config = retry_config if retry_config is not None else RetryQueueConfig()
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._turns = ConversationTurnRunner(
            brain=brain,
            memory=memory,
            memory_config=memory_config if memory_config is not None else MemoryConfig(),
            fact_memory=fact_memory,
            agent_loop=agent_loop,
            timeout_seconds=timeout_seconds,
            clock=self._clock,
        )

    async def handle(self, message: IncomingMessage) -> OutgoingMessage | None:
        """Process an incoming message, enqueue transient failures, or return a safe reply."""
        if not self._guard.is_allowed(message.user_id):
            logger.warning("Unauthorized access attempt from user_id=%s", message.user_id)
            return self._reply(message, UNAUTHORIZED_REPLY)

        text = message.text.strip()
        if not text:
            return None

        if text.startswith("/"):
            return await self._handle_command(message, text)

        try:
            turn = await self._turns.prepare(message.user_id, text)
        except TransientBrainError as exc:
            logger.warning(
                "Transient brain error (%s) for user_id=%s",
                exc.reason,
                message.user_id,
            )
            return await self._handle_transient_error(message, text, exc)
        except PermanentBrainError as exc:
            logger.error(
                "Permanent brain error (%s) for user_id=%s",
                exc.reason,
                message.user_id,
            )
            return self._reply(message, ERROR_REPLY)
        except Exception:
            logger.exception("Error while handling message for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)

        await self._turns.commit(message.user_id, turn)
        return self._reply(message, turn.reply_text)

    async def execute_queued_turn(
        self,
        job: RetryJob,
        commit_guard: Callable[[], Awaitable[bool]],
    ) -> str | None:
        """Execute a queued retry turn without re-enqueuing on failure.

        Calls ``commit_guard()`` after a successful brain response and before writing to
        memory; returns ``None`` if the job was cancelled mid-flight (e.g. via ``/clear``).
        """
        turn = await self._turns.prepare(job.user_id, job.user_text)
        if not await commit_guard():
            logger.info("Discarding cancelled retry job %s for user_id=%s", job.id, job.user_id)
            return None
        await self._turns.commit(job.user_id, turn)
        return turn.reply_text

    async def _handle_transient_error(
        self,
        message: IncomingMessage,
        text: str,
        exc: TransientBrainError,
    ) -> OutgoingMessage | None:
        if (
            not self._retry_config.enabled
            or self._retry_store is None
            or self._channel is None
        ):
            fallback = (
                TIMEOUT_REPLY
                if exc.reason == "brain:timeout"
                else RETRY_TEMP_UNAVAILABLE_TEXT
            )
            return self._reply(message, fallback)

        try:
            pending = await self._retry_store.count_pending(message.user_id)
        except Exception:
            logger.exception("Retry queue count error for user_id=%s", message.user_id)
            return self._reply(message, RETRY_TEMP_UNAVAILABLE_TEXT)

        if pending >= self._retry_config.max_pending_per_user:
            return self._reply(message, RETRY_BUSY_TEXT)

        status_msg_id = await self._channel.send_message(self._reply(message, QUEUED_STATUS_TEXT))
        job = new_retry_job(
            user_id=message.user_id,
            chat_id=message.chat_id,
            user_text=text,
            status_message_id=status_msg_id,
            config=self._retry_config,
            now=self._clock(),
            last_error=exc.reason,
        )
        try:
            await self._retry_store.enqueue(job)
        except Exception:
            logger.exception("Retry queue enqueue error for user_id=%s", message.user_id)
            if status_msg_id is not None:
                await self._channel.edit_message(message.chat_id, status_msg_id, ERROR_REPLY)
                return None
            return self._reply(message, ERROR_REPLY)

        return None

    async def _handle_command(self, message: IncomingMessage, text: str) -> OutgoingMessage:
        parts = text.split(maxsplit=1)
        command = parts[0].split("@", maxsplit=1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if command == "/ping":
            return self._reply(message, "pong 🏓")
        if command == "/model":
            return self._reply(message, f"🧠 {self._brain.provider} · {self._brain.model_id}")
        if command == "/memory":
            return await self._handle_memory_command(message)
        if command == "/forget":
            return await self._handle_forget_command(message, arg)
        if command == "/clear":
            return await self._handle_clear_command(message)
        return self._reply(message, HELP_REPLY)

    async def _handle_clear_command(self, message: IncomingMessage) -> OutgoingMessage:
        try:
            await self._memory.clear_history(message.user_id)
        except Exception:
            logger.exception("Memory clear error for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)

        if self._retry_store is not None:
            try:
                cancelled = await self._retry_store.clear_user_jobs(message.user_id)
            except Exception:
                logger.exception("Retry queue clear error for user_id=%s", message.user_id)
            else:
                if self._channel is not None:
                    for job in cancelled:
                        if job.status_message_id is not None:
                            await self._channel.edit_message(
                                job.chat_id,
                                job.status_message_id,
                                RETRY_CANCELLED_TEXT,
                            )

        return self._reply(message, CLEAR_REPLY)

    async def _handle_memory_command(self, message: IncomingMessage) -> OutgoingMessage:
        if self._fact_memory is None:
            return self._reply(message, MEMORY_DISABLED_REPLY)
        try:
            body = await self._fact_memory.format_memory_list(message.user_id)
        except Exception:
            logger.exception("Long-term memory list error for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)
        return self._reply(message, body)

    async def _handle_forget_command(self, message: IncomingMessage, arg: str) -> OutgoingMessage:
        if self._fact_memory is None:
            return self._reply(message, MEMORY_DISABLED_REPLY)
        try:
            body = await self._fact_memory.handle_forget(message.user_id, arg)
        except Exception:
            logger.exception("Long-term memory forget error for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)
        return self._reply(message, body)

    @staticmethod
    def _reply(message: IncomingMessage, text: str) -> OutgoingMessage:
        return OutgoingMessage(
            user_id=message.user_id,
            chat_id=message.chat_id,
            text=text,
        )
