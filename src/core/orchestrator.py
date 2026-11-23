import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from src.core.agent_loop import AgentLoop
from src.core.auth_guard import AuthGuard
from src.core.command_handler import (
    CLEAR_REPLY,
    ERROR_REPLY,
    HELP_REPLY,
    MEMORY_DISABLED_REPLY,
    PREFS_DISABLED_REPLY,
    SlashCommandHandler,
)
from src.core.fact_memory import FactMemoryService
from src.core.prompt_composer import PromptComposer
from src.core.retry_policy import (
    QUEUED_STATUS_TEXT,
    RETRY_BUSY_TEXT,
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
TIMEOUT_REPLY = "⏳ The brain took too long to respond. Please try again."

__all__ = [
    "CLEAR_REPLY",
    "ERROR_REPLY",
    "HELP_REPLY",
    "MEMORY_DISABLED_REPLY",
    "PREFS_DISABLED_REPLY",
    "TIMEOUT_REPLY",
    "UNAUTHORIZED_REPLY",
    "AgentOrchestrator",
]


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
        prompt_composer: PromptComposer | None = None,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize orchestrator with guard, brain, memory, persona, retry, and tools."""
        self._guard = guard
        self._retry_store = retry_store
        self._channel = channel
        self._retry_config = retry_config if retry_config is not None else RetryQueueConfig()
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._commands = SlashCommandHandler(
            brain=brain,
            memory=memory,
            fact_memory=fact_memory,
            retry_store=retry_store,
            channel=channel,
            prompt_composer=prompt_composer,
        )
        self._turns = ConversationTurnRunner(
            brain=brain,
            memory=memory,
            memory_config=memory_config if memory_config is not None else MemoryConfig(),
            fact_memory=fact_memory,
            agent_loop=agent_loop,
            prompt_composer=prompt_composer,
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
            return await self._commands.handle(message, text)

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

    @staticmethod
    def _reply(message: IncomingMessage, text: str) -> OutgoingMessage:
        return OutgoingMessage(
            user_id=message.user_id,
            chat_id=message.chat_id,
            text=text,
        )
