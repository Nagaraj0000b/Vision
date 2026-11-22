import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

from src.adapters.storage.fact_store_helpers import fuse_rrf, tokenize_text, validate_user_id
from src.domain.memory import FactSearchResult, MemoryFact


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 1.0
    similarity = max(-1.0, min(1.0, dot / (norm_a * norm_b)))
    return 1.0 - similarity


@dataclass(frozen=True)
class _StoredEntry:
    fact: MemoryFact
    embedding: tuple[float, ...]


class InMemoryFactStore:
    """In-memory multi-tenant ``IFactStore`` implementation for offline tests."""

    def __init__(self, embedding_dims: int = 768) -> None:
        """Initialize an empty in-memory fact store."""
        if embedding_dims <= 0:
            raise ValueError("embedding_dims must be positive")
        self._embedding_dims = embedding_dims
        self._next_id = 1
        self._facts: dict[str, list[_StoredEntry]] = {}

    async def initialize(self) -> None:
        """No-op initialization for in-memory storage."""

    async def add_fact(
        self,
        user_id: str,
        content: str,
        category: str,
        embedding: Sequence[float],
    ) -> MemoryFact:
        """Store a new fact strictly for ``user_id``."""
        validate_user_id(user_id)
        cleaned = content.strip()
        if not cleaned:
            raise ValueError("content must not be empty")
        if len(embedding) != self._embedding_dims:
            raise ValueError(
                f"Expected {self._embedding_dims}-dim embedding, got {len(embedding)}"
            )
        fact = MemoryFact(
            id=str(self._next_id),
            user_id=user_id,
            content=cleaned,
            category=category.strip() or "general",
            created_at=datetime.now(UTC),
        )
        self._next_id += 1
        self._facts.setdefault(user_id, []).append(
            _StoredEntry(fact=fact, embedding=tuple(float(v) for v in embedding))
        )
        return fact

    async def find_closest_distance(
        self,
        user_id: str,
        embedding: Sequence[float],
    ) -> float | None:
        """Return cosine distance to ``user_id``'s nearest stored fact."""
        validate_user_id(user_id)
        entries = self._facts.get(user_id, [])
        if not entries:
            return None
        return min(_cosine_distance(entry.embedding, embedding) for entry in entries)

    async def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> tuple[FactSearchResult, ...]:
        """Run cosine vector + keyword overlap search fused via RRF for ``user_id``."""
        validate_user_id(user_id)
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        entries = self._facts.get(user_id, [])
        if not entries:
            return ()

        vec_sorted = sorted(
            entries,
            key=lambda e: (_cosine_distance(e.embedding, query_embedding), int(e.fact.id)),
        )
        vec_ranks = {entry.fact.id: rank for rank, entry in enumerate(vec_sorted, start=1)}

        query_tokens = tokenize_text(query_text)
        kw_scored: list[tuple[int, str]] = []
        if query_tokens:
            for entry in entries:
                doc_tokens = tokenize_text(f"{entry.fact.content} {entry.fact.category}")
                overlap = len(query_tokens & doc_tokens)
                if overlap > 0:
                    kw_scored.append((overlap, entry.fact.id))
        kw_scored.sort(key=lambda item: (-item[0], int(item[1])))
        kw_ranks = {fid: rank for rank, (_, fid) in enumerate(kw_scored, start=1)}

        by_id = {entry.fact.id: entry.fact for entry in entries}
        top_items = fuse_rrf(vec_ranks, kw_ranks, top_k=top_k)
        return tuple(
            FactSearchResult(fact=by_id[fid], score=score, source=source)
            for score, fid, source in top_items
        )

    async def list_facts(self, user_id: str, limit: int = 50) -> tuple[MemoryFact, ...]:
        """List stored facts strictly for ``user_id``."""
        validate_user_id(user_id)
        if limit <= 0:
            raise ValueError("limit must be positive")
        return tuple(entry.fact for entry in self._facts.get(user_id, [])[:limit])

    async def delete_fact(self, user_id: str, fact_id: str) -> bool:
        """Delete a single fact owned by ``user_id``."""
        validate_user_id(user_id)
        entries = self._facts.get(user_id)
        if not entries:
            return False
        remaining = [entry for entry in entries if entry.fact.id != fact_id]
        if len(remaining) == len(entries):
            return False
        self._facts[user_id] = remaining
        return True

    async def clear_facts(self, user_id: str) -> int:
        """Delete all facts owned by ``user_id``."""
        validate_user_id(user_id)
        return len(self._facts.pop(user_id, []))

    async def close(self) -> None:
        """No-op close for in-memory storage."""
