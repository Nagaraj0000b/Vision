from collections.abc import Sequence
from typing import Protocol

from src.domain.memory import (
    ChatMessage,
    ConversationContext,
    DecisionVerdict,
    FactSearchResult,
    MemoryFact,
)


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


class IEmbedder(Protocol):
    """Contract for swappable text embedding providers (single text per call)."""

    @property
    def provider(self) -> str:
        """Return the embedder provider identifier (e.g., ``gemini`` or ``mock``)."""
        ...

    @property
    def dimensions(self) -> int:
        """Return the fixed output vector dimensionality."""
        ...

    async def embed_document(self, text: str) -> tuple[float, ...]:
        """Embed a single document/fact string into an L2-normalized vector."""
        ...

    async def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed a single search query string into an L2-normalized vector."""
        ...


class IDecisionEngine(Protocol):
    """Contract for swappable binary yes/no decision engines."""

    @property
    def provider(self) -> str:
        """Return the decision engine provider identifier (e.g., ``gemini`` or ``mock``)."""
        ...

    async def decide_yes_no(self, context: str, question: str) -> DecisionVerdict:
        """Evaluate a binary yes/no ``question`` against ``context``."""
        ...


class IFactStore(Protocol):
    """Contract for multi-tenant long-term personal fact stores with hybrid search."""

    async def initialize(self) -> None:
        """Initialize the underlying storage backend and vector/FTS indices."""
        ...

    async def add_fact(
        self,
        user_id: str,
        content: str,
        category: str,
        embedding: Sequence[float],
    ) -> MemoryFact:
        """Store a new personal fact and its embedding strictly for ``user_id``."""
        ...

    async def find_closest_distance(
        self,
        user_id: str,
        embedding: Sequence[float],
    ) -> float | None:
        """Return cosine distance to ``user_id``'s nearest stored fact, or ``None`` if empty."""
        ...

    async def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> tuple[FactSearchResult, ...]:
        """Run hybrid vector + keyword search strictly scoped to ``user_id``."""
        ...

    async def list_facts(
        self,
        user_id: str,
        limit: int = 50,
    ) -> tuple[MemoryFact, ...]:
        """List stored facts strictly for ``user_id`` in chronological order."""
        ...

    async def delete_fact(self, user_id: str, fact_id: str) -> bool:
        """Delete a single fact owned by ``user_id``. Return ``True`` if deleted."""
        ...

    async def clear_facts(self, user_id: str) -> int:
        """Delete all facts owned by ``user_id``. Return number of deleted facts."""
        ...

    async def close(self) -> None:
        """Close the storage backend and release resources."""
        ...
