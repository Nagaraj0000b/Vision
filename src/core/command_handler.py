import logging
from collections.abc import Awaitable

from src.core.fact_memory import FactMemoryService
from src.core.prompt_composer import PromptComposer
from src.core.retry_policy import RETRY_CANCELLED_TEXT
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.interfaces.brain import IChatBrain
from src.interfaces.channel import IMessagingChannel
from src.interfaces.memory import IMemoryStore
from src.interfaces.retry_queue import IRetryQueueStore

logger = logging.getLogger(__name__)

HELP_REPLY = (
    "👋 Available commands:\n"
    "• /ping — check bot health\n"
    "• /model — show active brain and model\n"
    "• /prefs — view or update your personal preferences\n"
    "• /memory — list your saved long-term memories\n"
    "• /forget <id|all> — delete a saved long-term memory\n"
    "• /clear — clear your short-term conversation history\n"
    "Or send any message to chat."
)
CLEAR_REPLY = "🧹 Conversation history cleared."
MEMORY_DISABLED_REPLY = "🧠 Long-term memory is currently disabled."
PREFS_DISABLED_REPLY = "⚙️ User preferences are currently unavailable."
ERROR_REPLY = "⚠️ Sorry, something went wrong. Please try again."


class SlashCommandHandler:
    """Dispatches authenticated slash commands (``/ping``, ``/model``, ``/prefs``, etc.)."""

    def __init__(
        self,
        brain: IChatBrain,
        memory: IMemoryStore,
        fact_memory: FactMemoryService | None = None,
        retry_store: IRetryQueueStore | None = None,
        channel: IMessagingChannel | None = None,
        prompt_composer: PromptComposer | None = None,
    ) -> None:
        """Initialize the slash command handler with core dependencies."""
        self._brain = brain
        self._memory = memory
        self._fact_memory = fact_memory
        self._retry_store = retry_store
        self._channel = channel
        self._prompt_composer = prompt_composer

    async def handle(self, message: IncomingMessage, text: str) -> OutgoingMessage:
        """Parse and execute a slash command for an authenticated user."""
        parts = text.split(maxsplit=1)
        command = parts[0].split("@", maxsplit=1)[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if command == "/ping":
            return self._reply(message, "pong 🏓")
        if command == "/model":
            return self._reply(message, f"🧠 {self._brain.provider} · {self._brain.model_id}")
        if command == "/prefs":
            return await self._run_optional(
                message,
                self._prompt_composer.handle_prefs_command(message.user_id, arg)
                if self._prompt_composer is not None
                else None,
                disabled_reply=PREFS_DISABLED_REPLY,
                label="Preferences command",
            )
        if command == "/memory":
            return await self._run_optional(
                message,
                self._fact_memory.format_memory_list(message.user_id)
                if self._fact_memory is not None
                else None,
                disabled_reply=MEMORY_DISABLED_REPLY,
                label="Long-term memory list",
            )
        if command == "/forget":
            return await self._run_optional(
                message,
                self._fact_memory.handle_forget(message.user_id, arg)
                if self._fact_memory is not None
                else None,
                disabled_reply=MEMORY_DISABLED_REPLY,
                label="Long-term memory forget",
            )
        if command == "/clear":
            return await self._handle_clear(message)
        return self._reply(message, HELP_REPLY)

    async def _run_optional(
        self,
        message: IncomingMessage,
        call: Awaitable[str] | None,
        *,
        disabled_reply: str,
        label: str,
    ) -> OutgoingMessage:
        if call is None:
            return self._reply(message, disabled_reply)
        try:
            body = await call
        except Exception:
            logger.exception("%s error for user_id=%s", label, message.user_id)
            return self._reply(message, ERROR_REPLY)
        return self._reply(message, body)

    async def _handle_clear(self, message: IncomingMessage) -> OutgoingMessage:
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

    @staticmethod
    def _reply(message: IncomingMessage, text: str) -> OutgoingMessage:
        return OutgoingMessage(
            user_id=message.user_id,
            chat_id=message.chat_id,
            text=text,
        )
