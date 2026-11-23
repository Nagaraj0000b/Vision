from typing import Any

import httpx

from src.domain.tools import SearchHit

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


class TavilySearchAdapter:
    """Thin async ``ISearchProvider`` adapter backed by the Tavily REST API."""

    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 10.0,
        endpoint_url: str = TAVILY_SEARCH_URL,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the Tavily REST adapter with an API key and optional transport."""
        cleaned_key = api_key.strip()
        if not cleaned_key:
            raise ValueError("api_key must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._api_key = cleaned_key
        self._timeout_seconds = timeout_seconds
        self._endpoint_url = endpoint_url
        self._transport = transport

    async def search(self, query: str, max_results: int = 5) -> tuple[SearchHit, ...]:
        """Query Tavily REST API and return normalized ``SearchHit`` items."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("query must not be empty")
        clamped_max = max(1, min(max_results, 20))

        payload = {
            "query": cleaned_query,
            "max_results": clamped_max,
            "search_depth": "basic",
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    self._endpoint_url,
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            raise RuntimeError("Tavily search request timed out") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Tavily search network error: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise RuntimeError(f"Tavily search failed with HTTP {response.status_code}")

        body: Any = response.json()
        raw_results = body.get("results") if isinstance(body, dict) else None
        if not isinstance(raw_results, list):
            return ()

        hits: list[SearchHit] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            url = str(item.get("url") or "").strip()
            snippet = str(item.get("content") or item.get("snippet") or "").strip()
            if title and url:
                hits.append(SearchHit(title=title, url=url, snippet=snippet))
        return tuple(hits[:clamped_max])
