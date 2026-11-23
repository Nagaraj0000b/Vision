from collections.abc import Awaitable, Callable, Mapping, Sequence

from src.domain.tools import ToolCall, ToolDefinition, ToolResult

ToolHandler = Callable[[str, ToolCall], Awaitable[ToolResult]]


class MockToolRegistry:
    """In-memory ``IToolRegistry`` adapter for fast, deterministic offline tests."""

    def __init__(
        self,
        tools: Sequence[ToolDefinition] = (),
        handlers: Mapping[str, ToolHandler] | None = None,
    ) -> None:
        """Initialize the mock registry with static tool definitions and async handlers."""
        self._tools = tuple(tools)
        self._handlers = dict(handlers or {})
        self.executed_calls: list[tuple[str, ToolCall]] = []
        self.initialized = False
        self.closed = False

    async def initialize(self) -> None:
        """Mark the mock registry as initialized."""
        self.initialized = True

    def list_tools(self) -> tuple[ToolDefinition, ...]:
        """Return all registered mock tool definitions."""
        return self._tools

    async def execute_tool(self, user_id: str, call: ToolCall) -> ToolResult:
        """Invoke the registered handler for ``call.name`` or return an error result."""
        if not user_id.strip():
            raise ValueError("user_id must not be empty")
        self.executed_calls.append((user_id, call))
        handler = self._handlers.get(call.name)
        if handler is None:
            return ToolResult(
                call_id=call.call_id,
                name=call.name,
                content=f"Error: Unknown tool '{call.name}'.",
                is_error=True,
            )
        return await handler(user_id, call)

    async def close(self) -> None:
        """Mark the mock registry as closed."""
        self.closed = True
