from collections.abc import Sequence
from contextlib import AsyncExitStack
from typing import Any, cast

from mcp import Client
from mcp.client._memory import InMemoryTransport
from mcp.server.mcpserver import MCPServer
from mcp.types import RequestParamsMeta, TextContent, Tool

from src.adapters.tools.web_search_mcp_server import RISK_TIER_META_KEY
from src.domain.tools import RiskTier, ToolCall, ToolDefinition, ToolResult


def _resolve_risk_tier(mcp_tool: Tool) -> RiskTier:
    meta = getattr(mcp_tool, "meta", None)
    if isinstance(meta, dict) and RISK_TIER_META_KEY in meta:
        try:
            return RiskTier(int(meta[RISK_TIER_META_KEY]))
        except (TypeError, ValueError):
            pass

    annotations = getattr(mcp_tool, "annotations", None)
    if annotations is not None:
        if getattr(annotations, "destructive_hint", None) is True:
            return RiskTier.REQUIRES_APPROVAL
        if getattr(annotations, "read_only_hint", None) is True:
            return RiskTier.READ_ONLY
    return RiskTier.SAFE_WRITE


def _to_tool_definition(mcp_tool: Tool) -> ToolDefinition:
    schema: dict[str, Any] = (
        dict(mcp_tool.input_schema)
        if isinstance(mcp_tool.input_schema, dict)
        else {"type": "object", "properties": {}}
    )
    if schema.get("type") != "object":
        schema["type"] = "object"
    description = (mcp_tool.description or mcp_tool.name).strip()
    return ToolDefinition(
        name=mcp_tool.name,
        description=description,
        parameters_schema=schema,
        risk_tier=_resolve_risk_tier(mcp_tool),
    )


def _extract_result_text(content: Sequence[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if isinstance(block, TextContent) and block.text:
            parts.append(block.text)
        else:
            text_attr = getattr(block, "text", None)
            if isinstance(text_attr, str) and text_attr:
                parts.append(text_attr)
    return "\n".join(parts).strip() or "(empty tool output)"


class MCPToolRegistry:
    """In-process MCP v2 Host/Client implementing ``IToolRegistry`` over async memory streams."""

    def __init__(self, servers: Sequence[MCPServer]) -> None:
        """Initialize the MCP host registry with in-process ``MCPServer`` instances."""
        self._servers = tuple(servers)
        self._exit_stack: AsyncExitStack | None = None
        self._tools: tuple[ToolDefinition, ...] = ()
        self._tool_clients: dict[str, Client] = {}

    async def initialize(self) -> None:
        """Connect to all registered ``MCPServer`` instances and discover their tools."""
        if self._exit_stack is not None:
            return
        stack = AsyncExitStack()
        discovered: list[ToolDefinition] = []
        routing: dict[str, Client] = {}
        try:
            for server in self._servers:
                transport = InMemoryTransport(server)
                client = await stack.enter_async_context(Client(transport))
                listing = await client.list_tools()
                for mcp_tool in listing.tools:
                    definition = _to_tool_definition(mcp_tool)
                    if definition.name in routing:
                        raise ValueError(f"Duplicate MCP tool registered: {definition.name!r}")
                    routing[definition.name] = client
                    discovered.append(definition)
        except Exception:
            await stack.aclose()
            raise

        self._exit_stack = stack
        self._tool_clients = routing
        self._tools = tuple(discovered)

    def list_tools(self) -> tuple[ToolDefinition, ...]:
        """Return all discovered ``ToolDefinition`` contracts."""
        return self._tools

    async def execute_tool(self, user_id: str, call: ToolCall) -> ToolResult:
        """Invoke ``call`` against the owning MCP server with ``user_id`` metadata."""
        if not user_id.strip():
            raise ValueError("user_id must not be empty")
        client = self._tool_clients.get(call.name)
        if client is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                content=f"Error: Unknown tool '{call.name}'.",
                is_error=True,
            )

        result = await client.call_tool(
            call.name,
            dict(call.arguments),
            meta=cast(RequestParamsMeta, {"vision/user_id": user_id}),
        )
        return ToolResult(
            call_id=call.call_id,
            name=call.name,
            content=_extract_result_text(result.content),
            is_error=bool(result.is_error),
        )

    async def close(self) -> None:
        """Close all in-process MCP client sessions and server tasks cleanly."""
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
        self._tool_clients.clear()
        self._tools = ()
