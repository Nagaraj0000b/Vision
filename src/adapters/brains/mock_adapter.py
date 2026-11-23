from collections import deque
from collections.abc import Sequence

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage
from src.domain.tools import ToolDefinition


class MockBrainAdapter:
    """Offline ``IChatBrain`` adapter supporting echo mode and scripted ``ToolCall`` sequences."""

    def __init__(
        self,
        model_id: str = "mock-echo",
        scripted_responses: Sequence[BrainResponse] = (),
    ) -> None:
        """Initialize the mock adapter with a display ``model_id`` and optional script."""
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        self._model_id = model_id
        self._scripted: deque[BrainResponse] = deque(scripted_responses)
        self.received_calls: list[
            tuple[str, tuple[ChatMessage, ...], str | None, tuple[ToolDefinition, ...]]
        ] = []

    @property
    def provider(self) -> str:
        """Return ``'mock'``."""
        return "mock"

    @property
    def model_id(self) -> str:
        """Return the configured mock model identifier."""
        return self._model_id

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        """Return the next scripted ``BrainResponse`` or a deterministic echo response."""
        if not messages:
            raise ValueError("messages must not be empty")
        self.received_calls.append((user_id, tuple(messages), system_prompt, tuple(tools)))

        if self._scripted:
            return self._scripted.popleft()

        last_user = next(
            (msg.content for msg in reversed(messages) if msg.role == "user" and msg.content),
            messages[-1].content or "(tool-turn)",
        )
        summary_flag = "yes" if system_prompt else "no"
        return BrainResponse(
            text=(
                f"🤖 [{self._model_id}] You said: {last_user} "
                f"(history: {len(messages)} msgs, summary: {summary_flag})"
            ),
            provider=self.provider,
            model_id=self._model_id,
        )
