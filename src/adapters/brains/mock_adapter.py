from collections.abc import Sequence

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage


class MockBrainAdapter:
    """Offline ``IChatBrain`` adapter that echoes the latest user turn and memory state."""

    def __init__(self, model_id: str = "mock-echo") -> None:
        """Initialize the mock adapter with a display ``model_id``."""
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        self._model_id = model_id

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
    ) -> BrainResponse:
        """Return a deterministic echo ``BrainResponse`` without network calls."""
        _ = user_id
        if not messages:
            raise ValueError("messages must not be empty")
        last_user = next(
            (msg.content for msg in reversed(messages) if msg.role == "user"),
            messages[-1].content,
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
