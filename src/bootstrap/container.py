from collections.abc import Callable

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.adapters.channels.telegram_adapter import TelegramChannelAdapter
from src.bootstrap.settings import Secrets
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import AgentOrchestrator
from src.domain.config import AppConfig, BrainProviderConfig
from src.interfaces.brain import IChatBrain
from src.interfaces.channel import IMessagingChannel

BrainFactory = Callable[[BrainProviderConfig, Secrets], IChatBrain]


def _build_gemini(provider_cfg: BrainProviderConfig, secrets: Secrets) -> IChatBrain:
    if secrets.gemini_api_key is None:
        env_name = provider_cfg.api_key_env or "GEMINI_API_KEY"
        raise ValueError(f"Missing required secret {env_name} for active brain 'gemini'")
    return GeminiBrainAdapter.from_api_key(
        api_key=secrets.gemini_api_key.get_secret_value(),
        model_id=provider_cfg.model,
    )


def _build_mock(provider_cfg: BrainProviderConfig, _secrets: Secrets) -> IChatBrain:
    return MockBrainAdapter(model_id=provider_cfg.model)


_BRAIN_FACTORIES: dict[str, BrainFactory] = {
    "gemini": _build_gemini,
    "mock": _build_mock,
}


def build_brain(config: AppConfig, secrets: Secrets) -> IChatBrain:
    """Instantiate the configured ``IChatBrain`` provider from ``config`` and ``secrets``."""
    active = config.brains.active
    factory = _BRAIN_FACTORIES.get(active)
    if factory is None:
        raise ValueError(f"Unsupported brain provider: {active!r}")
    provider_cfg = config.brains.providers[active]
    return factory(provider_cfg, secrets)


def build_orchestrator(
    config: AppConfig,
    secrets: Secrets,
    brain: IChatBrain | None = None,
) -> AgentOrchestrator:
    """Wire ``AuthGuard`` and ``IChatBrain`` into an ``AgentOrchestrator``."""
    guard = AuthGuard(owner_user_id=secrets.owner_telegram_id)
    active_brain = brain if brain is not None else build_brain(config, secrets)
    return AgentOrchestrator(guard=guard, brain=active_brain)


def build_channel(config: AppConfig, secrets: Secrets) -> IMessagingChannel:
    """Instantiate the configured ``IMessagingChannel`` adapter."""
    active = config.channel.active
    if active != "telegram":
        raise ValueError(f"Unsupported channel: {active!r}")
    return TelegramChannelAdapter(token=secrets.telegram_bot_token.get_secret_value())
