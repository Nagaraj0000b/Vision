from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from src.domain.tools import RiskTier, SearchHit
from src.interfaces.tools import ISearchProvider

RISK_TIER_META_KEY = "vision/risk_tier"


def _format_hits(query: str, hits: tuple[SearchHit, ...]) -> str:
    if not hits:
        return f"No web results found for query: {query}"
    lines: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        snippet = hit.snippet.strip() or "(no snippet)"
        lines.append(f"{idx}. **{hit.title}** — {hit.url}\n   {snippet}")
    return "\n\n".join(lines)


def create_web_search_mcp_server(
    search_provider: ISearchProvider,
    *,
    default_max_results: int = 5,
) -> MCPServer:
    """Build an MCP v2 ``MCPServer`` exposing ``web_search`` backed by ``ISearchProvider``."""
    server = MCPServer("vision-web-search")

    @server.tool(
        name="web_search",
        description=(
            "Search the live web for up-to-date facts, news, documentation, or references. "
            "Returns titles, URLs, and concise snippets."
        ),
        annotations=ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=True,
        ),
        meta={RISK_TIER_META_KEY: int(RiskTier.READ_ONLY)},
        structured_output=False,
    )
    async def web_search(query: str, max_results: int = default_max_results) -> str:
        """Search the web for ``query`` and return up to ``max_results`` concise hits."""
        cleaned = query.strip()
        if not cleaned:
            raise ToolError("query must not be empty")
        clamped = max(1, min(max_results, 20))
        try:
            hits = await search_provider.search(cleaned, max_results=clamped)
        except Exception as exc:
            raise ToolError(f"Web search failed: {exc}") from exc
        return _format_hits(cleaned, hits)

    return server
