import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime

from src.core.auth_guard import AuthGuard
from src.core.fact_memory import FactMemoryService
from src.core.summarizer import ConversationSummarizer
from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.interfaces.brain import IChatBrain
from src.interfaces.memory import IMemoryStore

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
    """Core message orchestrator enforcing auth, memory, and brain routing."""

    def __init__(
        self,
        guard: AuthGuard,
        brain: IChatBrain,
        memory: IMemoryStore,
        memory_config: MemoryConfig | None = None,
        fact_memory: FactMemoryService | None = None,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the orchestrator with guard, brain, memory stores, and options."""
        self._guard = guard
        self._brain = brain
        self._memory = memory
        self._memory_config = memory_config if memory_config is not None else MemoryConfig()
        self._fact_memory = fact_memory
        self._timeout_seconds = timeout_seconds
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._summarizer = ConversationSummarizer(
            brain=brain,
            memory=memory,
            config=self._memory_config,
            timeout_seconds=timeout_seconds,
            clock=self._clock,
        )

    async def handle(self, message: IncomingMessage) -> OutgoingMessage | None:
        """Process an incoming message, persist valid turns, and return a safe reply.

        Args:
            message: Normalized inbound message from a channel adapter.

        Returns:
            An ``OutgoingMessage`` reply, or ``None`` if the input is blank.
        """
        if not self._guard.is_allowed(message.user_id):
            logger.warning("Unauthorized access attempt from user_id=%s", message.user_id)
            return self._reply(message, UNAUTHORIZED_REPLY)

        text = message.text.strip()
        if not text:
            return None

        if text.startswith("/"):
            return await self._handle_command(message, text)

        try:
            context = await self._memory.get_context(
                user_id=message.user_id,
                limit=self._memory_config.max_recent_messages,
            )
        except Exception:
            logger.exception("Memory read error for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)

        history = list(context.recent_messages)
        while history and history[0].role == "assistant":
            history.pop(0)

        user_msg = ChatMessage(role="user", content=text, created_at=self._clock())
        turn_messages = (*history, user_msg)
        recalled_facts = (
            await self._fact_memory.recall_facts(message.user_id, text)
            if self._fact_memory is not None
            else ()
        )
        system_prompt = FactMemoryService.build_system_prompt(context.summary, recalled_facts)

        try:
            response = await asyncio.wait_for(
                self._brain.generate(
                    user_id=message.user_id,
                    messages=turn_messages,
                    system_prompt=system_prompt,
                ),
                timeout=self._timeout_seconds,
            )
        except TimeoutError:
            logger.warning("Brain request timed out for user_id=%s", message.user_id)
            return self._reply(message, TIMEOUT_REPLY)
        except Exception:
            logger.exception("Brain error while handling message for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)

        reply_text = response.text.strip()
        if not reply_text:
            logger.error("Brain returned empty reply for user_id=%s", message.user_id)
            return self._reply(message, ERROR_REPLY)

        assistant_msg = ChatMessage(
            role="assistant",
            content=reply_text,
            created_at=self._clock(),
        )
        try:
            await self._memory.append_messages(message.user_id, (user_msg, assistant_msg))
        except Exception:
            logger.exception("Memory write error for user_id=%s", message.user_id)
            return self._reply(message, reply_text)

        await self._summarizer.maybe_summarize(message.user_id)
        if self._fact_memory is not None:
            await self._fact_memory.maybe_extract_and_save(message.user_id, text)
        return self._reply(message, reply_text)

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
            try:
                await self._memory.clear_history(message.user_id)
            except Exception:
                logger.exception("Memory clear error for user_id=%s", message.user_id)
                return self._reply(message, ERROR_REPLY)
            return self._reply(message, CLEAR_REPLY)
        return self._reply(message, HELP_REPLY)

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
