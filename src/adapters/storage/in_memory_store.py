from collections.abc import Sequence

from src.domain.memory import ChatMessage, ConversationContext


def _validate_user_id(user_id: str) -> None:
    if not user_id or not user_id.strip():
        raise ValueError("user_id must not be empty")


class InMemoryStore:
    """In-memory ``IMemoryStore`` adapter for offline tests and config swap checks."""

    def __init__(self) -> None:
        """Initialize empty per-user message and summary dictionaries."""
        self._messages: dict[str, list[ChatMessage]] = {}
        self._summaries: dict[str, str] = {}

    async def initialize(self) -> None:
        """No-op initialization for in-memory storage."""
        return None

    async def append_messages(self, user_id: str, messages: Sequence[ChatMessage]) -> None:
        """Append ``messages`` to ``user_id``'s in-memory history."""
        _validate_user_id(user_id)
        if not messages:
            return
        bucket = self._messages.setdefault(user_id, [])
        bucket.extend(messages)

    async def get_context(
        self,
        user_id: str,
        limit: int | None = None,
    ) -> ConversationContext:
        """Return the summary and up to ``limit`` recent messages for ``user_id``."""
        _validate_user_id(user_id)
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")

        summary = self._summaries.get(user_id)
        stored = self._messages.get(user_id, [])
        if limit == 0:
            selected: tuple[ChatMessage, ...] = ()
        elif limit is None:
            selected = tuple(stored)
        else:
            selected = tuple(stored[-limit:])
        return ConversationContext(summary=summary, recent_messages=selected)

    async def save_summary_and_prune(
        self,
        user_id: str,
        summary: str,
        prune_count: int,
    ) -> None:
        """Store ``summary`` and drop the oldest ``prune_count`` messages for ``user_id``."""
        _validate_user_id(user_id)
        cleaned = summary.strip()
        if not cleaned:
            raise ValueError("summary must not be empty")
        if prune_count < 0:
            raise ValueError("prune_count must be non-negative")

        self._summaries[user_id] = cleaned
        if prune_count > 0 and user_id in self._messages:
            del self._messages[user_id][:prune_count]

    async def clear_history(self, user_id: str) -> None:
        """Remove all messages and summary for ``user_id``."""
        _validate_user_id(user_id)
        self._messages.pop(user_id, None)
        self._summaries.pop(user_id, None)

    async def close(self) -> None:
        """No-op close for in-memory storage."""
        return None
