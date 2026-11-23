import json

import httpx
import pytest
from pydantic import SecretStr

from src.adapters.tools.mcp_tool_registry import MCPToolRegistry
from src.adapters.tools.mock_search_adapter import MockSearchAdapter
from src.adapters.tools.tavily_search_adapter import TavilySearchAdapter
from src.adapters.tools.web_search_mcp_server import create_web_search_mcp_server
from src.bootstrap.settings import Secrets
from src.bootstrap.tools_container import build_search_provider, build_tool_registry
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
    ToolsConfig,
)
from src.domain.tools import RiskTier, SearchHit, ToolCall


def _make_config(web_search_backend: str = "tavily", enabled: bool = True) -> AppConfig:
    return AppConfig(
        app=AppMetadataConfig(name="vision"),
        brains=BrainsConfig(
            active="mock",
            providers={"mock": BrainProviderConfig(model="mock-echo")},
        ),
        channel=ChannelConfig(active="telegram"),
        tools=ToolsConfig.model_validate(
            {
                "enabled": enabled,
                "web_search_backend": web_search_backend,
                "web_search_max_results": 3,
            }
        ),
    )


def _make_secrets(tavily_key: str | None = None) -> Secrets:
    return Secrets(
        _env_file=None,
        telegram_bot_token=SecretStr("12345678:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
        owner_telegram_id="42",
        tavily_api_key=SecretStr(tavily_key) if tavily_key else None,
    )


async def test_mcp_v2_registry_and_web_search_server_integration() -> None:
    search = MockSearchAdapter(
        canned_hits=(
            SearchHit(
                title="Model Context Protocol v2",
                url="https://modelcontextprotocol.io",
                snippet="Official MCP v2 specification.",
            ),
        )
    )
    server = create_web_search_mcp_server(search, default_max_results=3)
    registry = MCPToolRegistry(servers=(server,))

    await registry.initialize()
    try:
        tools = registry.list_tools()
        assert len(tools) == 1
        assert tools[0].name == "web_search"
        assert tools[0].risk_tier == RiskTier.READ_ONLY
        assert "query" in tools[0].parameters_schema.get("properties", {})

        res = await registry.execute_tool(
            user_id="42",
            call=ToolCall(call_id="c1", name="web_search", arguments={"query": "mcp v2"}),
        )
        assert res.is_error is False
        assert "Model Context Protocol v2" in res.content
        assert "https://modelcontextprotocol.io" in res.content
        assert search.queries == [("mcp v2", 3)]

        unknown = await registry.execute_tool(
            user_id="42",
            call=ToolCall(call_id="c2", name="missing_tool", arguments={}),
        )
        assert unknown.is_error is True
    finally:
        await registry.close()


async def test_tavily_search_adapter_parses_results_and_handles_http_errors() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        if captured["body"] == {"query": "fail", "max_results": 2, "search_depth": "basic"}:
            return httpx.Response(429, json={"error": "rate limit"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Tavily Docs",
                        "url": "https://docs.tavily.com",
                        "content": "Search API for AI agents.",
                    }
                ]
            },
        )

    adapter = TavilySearchAdapter(
        api_key="tvly-test-secret-1234567890",
        transport=httpx.MockTransport(handler),
    )
    hits = await adapter.search("ai agents", max_results=2)
    assert len(hits) == 1
    assert hits[0].title == "Tavily Docs"
    assert hits[0].snippet == "Search API for AI agents."
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["auth"] == "Bearer tvly-test-secret-1234567890"

    with pytest.raises(RuntimeError, match="HTTP 429") as exc_info:
        await adapter.search("fail", max_results=2)
    assert "tvly-test-secret" not in str(exc_info.value)


async def test_search_provider_swap_and_missing_tavily_key_graceful_fallback() -> None:
    mock_provider = build_search_provider(_make_config("mock"), _make_secrets())
    assert isinstance(mock_provider, MockSearchAdapter)

    tavily_provider = build_search_provider(
        _make_config("tavily"),
        _make_secrets(tavily_key="tvly-live-test-key-123456"),
    )
    assert isinstance(tavily_provider, TavilySearchAdapter)

    # Missing TAVILY_API_KEY disables search gracefully without raising
    missing_provider = build_search_provider(_make_config("tavily"), _make_secrets(None))
    assert missing_provider is None
    assert build_tool_registry(_make_config("tavily"), _make_secrets(None)) is None

    # Mock backend builds a full MCPToolRegistry cleanly
    registry = build_tool_registry(_make_config("mock"), _make_secrets(None))
    assert isinstance(registry, MCPToolRegistry)
    await registry.initialize()
    try:
        assert [tool.name for tool in registry.list_tools()] == ["web_search"]
    finally:
        await registry.close()


async def test_tavily_timeout_and_network_error_hide_secret() -> None:
    def timeout_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    timeout_adapter = TavilySearchAdapter(
        api_key="tvly-secret-timeout-key-1234",
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(RuntimeError, match="timed out") as timeout_exc:
        await timeout_adapter.search("query")
    assert "tvly-secret-timeout-key" not in str(timeout_exc.value)

    def net_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    net_adapter = TavilySearchAdapter(
        api_key="tvly-secret-net-key-1234",
        transport=httpx.MockTransport(net_handler),
    )
    with pytest.raises(RuntimeError, match="network error") as net_exc:
        await net_adapter.search("query")
    assert "tvly-secret-net-key" not in str(net_exc.value)
