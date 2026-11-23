from typing import Protocol

from src.domain.tools import SearchHit, ToolCall, ToolDefinition, ToolResult


class IToolRegistry(Protocol):
    """Contract for an agent tool host/registry (e.g., MCP host or mock registry)."""

    async def initialize(self) -> None:
        """Connect to backing tool servers and discover available tool schemas."""
        ...

    def list_tools(self) -> tuple[ToolDefinition, ...]:
        """Return all currently discovered tool definitions."""
        ...

    async def execute_tool(self, user_id: str, call: ToolCall) -> ToolResult:
        """Execute ``call`` on behalf of authenticated ``user_id``."""
        ...

    async def close(self) -> None:
        """Release all open tool-server connections and resources."""
        ...


class ISearchProvider(Protocol):
    """Contract for swappable web search engines (Tavily, Exa, Brave, SearXNG, Mock)."""

    async def search(self, query: str, max_results: int = 5) -> tuple[SearchHit, ...]:
        """Execute a web search for ``query`` and return normalized hits."""
        ...
