import asyncio
import logging

from src.core.auth_guard import AuthGuard
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.interfaces.brain import IChatBrain

logger = logging.getLogger(__name__)

UNAUTHORIZED_REPLY = "🔒 This is a private bot. You do not have access."
HELP_REPLY = (
    "👋 Available commands:\n"
    "• /ping — check bot health\n"
    "• /model — show active brain and model\n"
    "Or send any message to chat."
)
TIMEOUT_REPLY = "⏳ The brain took too long to respond. Please try again."
ERROR_REPLY = "⚠️ Sorry, something went wrong. Please try again."


class AgentOrchestrator:
    """Core message orchestrator enforcing auth before routing to ``IChatBrain``."""

    def __init__(
        self,
        guard: AuthGuard,
        brain: IChatBrain,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Initialize the orchestrator with an auth guard, brain, and timeout."""
        self._guard = guard
        self._brain = brain
        self._timeout_seconds = timeout_seconds

    async def handle(self, message: IncomingMessage) -> OutgoingMessage | None:
        """Process an incoming message and return a safe outgoing reply, if any.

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
            return self._handle_command(message, text)

        try:
            response = await asyncio.wait_for(
                self._brain.generate(user_id=message.user_id, prompt=text),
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

        return self._reply(message, reply_text)

    def _handle_command(self, message: IncomingMessage, text: str) -> OutgoingMessage:
        token = text.split(maxsplit=1)[0]
        command = token.split("@", maxsplit=1)[0].lower()

        if command == "/ping":
            return self._reply(message, "pong 🏓")
        if command == "/model":
            return self._reply(message, f"🧠 {self._brain.provider} · {self._brain.model_id}")
        return self._reply(message, HELP_REPLY)

    @staticmethod
    def _reply(message: IncomingMessage, text: str) -> OutgoingMessage:
        return OutgoingMessage(
            user_id=message.user_id,
            chat_id=message.chat_id,
            text=text,
        )
