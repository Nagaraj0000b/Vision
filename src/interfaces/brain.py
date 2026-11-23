from collections.abc import Sequence
from typing import Protocol

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage
from src.domain.tools import ToolDefinition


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

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        """Generate a reply for ``user_id`` given multi-turn ``messages``.

        Args:
            user_id: Authenticated user identifier for isolation/tracing.
            messages: Chronological sequence of conversation messages.
            system_prompt: Optional system instruction (e.g., rolling summary).
            tools: Optional sequence of callable tool definitions.

        Returns:
            A normalized ``BrainResponse`` containing generated text and/or ``tool_calls``.
        """
        ...
