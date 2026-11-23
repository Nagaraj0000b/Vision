from collections.abc import Sequence

from src.domain.tools import SearchHit


class MockSearchAdapter:
    """Deterministic offline ``ISearchProvider`` for unit tests and local mock runs."""

    def __init__(self, canned_hits: Sequence[SearchHit] | None = None) -> None:
        """Initialize the mock search provider with optional canned hits."""
        self._canned_hits: tuple[SearchHit, ...] | None = (
            tuple(canned_hits) if canned_hits is not None else None
        )
        self.queries: list[tuple[str, int]] = []

    async def search(self, query: str, max_results: int = 5) -> tuple[SearchHit, ...]:
        """Return canned or deterministic synthetic search results without network I/O."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("query must not be empty")
        clamped = max(1, min(max_results, 20))
        self.queries.append((cleaned, clamped))

        if self._canned_hits is not None:
            return self._canned_hits[:clamped]

        return (
            SearchHit(
                title=f"Mock result for: {cleaned}",
                url="https://example.com/mock-search",
                snippet=f"Offline mock snippet answering '{cleaned}'.",
            ),
        )
