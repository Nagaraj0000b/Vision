import logging
from collections.abc import Callable

from src.adapters.tools.mcp_tool_registry import MCPToolRegistry
from src.adapters.tools.mock_search_adapter import MockSearchAdapter
from src.adapters.tools.tavily_search_adapter import TavilySearchAdapter
from src.adapters.tools.web_search_mcp_server import create_web_search_mcp_server
from src.bootstrap.settings import Secrets
from src.core.agent_loop import AgentLoop
from src.domain.config import AppConfig, ToolsConfig
from src.interfaces.brain import IChatBrain
from src.interfaces.tools import ISearchProvider, IToolRegistry

logger = logging.getLogger(__name__)

SearchProviderFactory = Callable[[ToolsConfig, Secrets], ISearchProvider | None]


def _build_tavily_search(cfg: ToolsConfig, secrets: Secrets) -> ISearchProvider | None:
    if secrets.tavily_api_key is None:
        logger.warning(
            "TAVILY_API_KEY is not configured; live web_search tool will be disabled "
            "while normal chat continues."
        )
        return None
    return TavilySearchAdapter(
        api_key=secrets.tavily_api_key.get_secret_value(),
        timeout_seconds=cfg.tool_timeout_seconds,
    )


def _build_mock_search(_cfg: ToolsConfig, _secrets: Secrets) -> ISearchProvider:
    return MockSearchAdapter()


_SEARCH_FACTORIES: dict[str, SearchProviderFactory] = {
    "tavily": _build_tavily_search,
    "mock": _build_mock_search,
}


def build_search_provider(config: AppConfig, secrets: Secrets) -> ISearchProvider | None:
    """Instantiate the configured ``ISearchProvider`` (returns ``None`` if key is missing)."""
    backend = config.tools.web_search_backend
    factory = _SEARCH_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"Unsupported web_search_backend: {backend!r}")
    return factory(config.tools, secrets)


def build_tool_registry(
    config: AppConfig,
    secrets: Secrets,
    search_provider: ISearchProvider | None = None,
) -> IToolRegistry | None:
    """Wire MCP v2 tool servers into ``MCPToolRegistry`` when tools are enabled."""
    if not config.tools.enabled:
        return None
    provider = (
        search_provider
        if search_provider is not None
        else build_search_provider(config, secrets)
    )
    if provider is None:
        return None
    web_search_server = create_web_search_mcp_server(
        provider,
        default_max_results=config.tools.web_search_max_results,
    )
    return MCPToolRegistry(servers=(web_search_server,))


def build_agent_loop(
    config: AppConfig,
    brain: IChatBrain,
    tool_registry: IToolRegistry | None = None,
) -> AgentLoop:
    """Wire ``IChatBrain``, ``IToolRegistry``, and ``ToolsConfig`` into ``AgentLoop``."""
    return AgentLoop(
        brain=brain,
        tool_registry=tool_registry,
        config=config.tools,
    )
