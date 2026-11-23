from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage
from src.domain.messages import OutgoingMessage
from src.domain.tools import ToolDefinition
from src.interfaces.channel import MessageHandler


class FakeClock:
    """Deterministic injectable clock for offline retry timing tests."""

    def __init__(self, start: datetime | None = None) -> None:
        self._now = start if start is not None else datetime(2026, 11, 22, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now


class FakeChannel:
    """In-memory ``IMessagingChannel`` recording proactive sends, edits, and typing."""

    def __init__(
        self,
        *,
        edit_succeeds: bool = True,
        send_succeeds: bool = True,
        fail_typing: bool = False,
    ) -> None:
        self.edit_succeeds = edit_succeeds
        self.send_succeeds = send_succeeds
        self.fail_typing = fail_typing
        self.sent: list[tuple[str | None, OutgoingMessage]] = []
        self.edits: list[tuple[str, str, str]] = []
        self.typing_chats: list[str] = []
        self._next_id = 100

    async def run(self, handler: MessageHandler) -> None:
        _ = handler

    async def stop(self) -> None:
        return None

    async def send_message(self, message: OutgoingMessage) -> str | None:
        if not self.send_succeeds:
            self.sent.append((None, message))
            return None
        self._next_id += 1
        msg_id = str(self._next_id)
        self.sent.append((msg_id, message))
        return msg_id

    async def edit_message(self, chat_id: str, message_id: str, text: str) -> bool:
        self.edits.append((chat_id, message_id, text))
        return self.edit_succeeds

    async def send_typing(self, chat_id: str) -> None:
        self.typing_chats.append(chat_id)
        if self.fail_typing:
            raise RuntimeError("typing failed")


class FlakyBrain:
    """Scripted ``IChatBrain`` yielding exceptions or reply strings in order."""

    def __init__(
        self,
        outcomes: Sequence[str | Exception],
        provider: str = "fake",
        model_id: str = "flaky-v1",
    ) -> None:
        self._outcomes = list(outcomes)
        self._provider = provider
        self._model_id = model_id
        self.calls: list[tuple[str, tuple[ChatMessage, ...], str | None]] = []

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        self.calls.append((user_id, tuple(messages), system_prompt))
        if not self._outcomes:
            raise AssertionError("FlakyBrain ran out of scripted outcomes")
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return BrainResponse(text=outcome, provider=self._provider, model_id=self._model_id)
