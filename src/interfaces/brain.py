from typing import Protocol

from src.domain.brain import BrainResponse


class IChatBrain(Protocol):
    """Contract for swappable LLM chat brain providers."""

    @property
    def provider(self) -> str:
        """Return the provider identifier (e.g., ``gemini`` or ``mock``)."""
        ...

    @property
    def model_id(self) -> str:
        """Return the active model identifier."""
        ...

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        """Generate a reply for ``user_id`` given ``prompt``.

        Args:
            user_id: Authenticated user identifier for isolation/tracing.
            prompt: Sanitized user text prompt.

        Returns:
            A normalized ``BrainResponse`` containing generated text.
        """
        ...
