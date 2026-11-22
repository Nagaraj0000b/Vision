from collections.abc import Sequence
from typing import Protocol

from src.domain.memory import ChatMessage, ConversationContext


class IMemoryStore(Protocol):
    """Contract for multi-tenant short-term conversation memory stores."""

    async def initialize(self) -> None:
        """Initialize the underlying storage backend and schema."""
        ...

    async def append_messages(self, user_id: str, messages: Sequence[ChatMessage]) -> None:
        """Append one or more chronological messages for ``user_id`` atomically."""
        ...

    async def get_context(
        self,
        user_id: str,
        limit: int | None = None,
    ) -> ConversationContext:
        """Load the rolling summary and up to ``limit`` most recent messages for ``user_id``."""
        ...

    async def save_summary_and_prune(
        self,
        user_id: str,
        summary: str,
        prune_count: int,
    ) -> None:
        """Save ``summary`` and delete the oldest ``prune_count`` messages for ``user_id``."""
        ...

    async def clear_history(self, user_id: str) -> None:
        """Delete all stored messages and summary for ``user_id``."""
        ...

    async def close(self) -> None:
        """Close the storage backend and release resources."""
        ...
