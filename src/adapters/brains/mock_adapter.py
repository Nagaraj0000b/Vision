from src.domain.brain import BrainResponse


class MockBrainAdapter:
    """Offline ``IChatBrain`` adapter that echoes prompts for smoke and swap testing."""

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

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        """Return a deterministic echo ``BrainResponse`` without network calls."""
        _ = user_id
        return BrainResponse(
            text=f"🤖 [{self._model_id}] You said: {prompt}",
            provider=self.provider,
            model_id=self._model_id,
        )
