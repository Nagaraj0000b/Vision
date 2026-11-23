from collections.abc import Callable

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.gemini_decision_adapter import GeminiDecisionAdapter
from src.adapters.brains.gemini_embedder import GeminiEmbedder
from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.adapters.brains.mock_decision_adapter import MockDecisionAdapter
from src.adapters.brains.mock_embedder import MockEmbedder
from src.adapters.channels.telegram_adapter import TelegramChannelAdapter
from src.adapters.storage.in_memory_fact_store import InMemoryFactStore
from src.adapters.storage.in_memory_store import InMemoryStore
from src.adapters.storage.sqlite_fact_store import SQLiteFactStore
from src.adapters.storage.sqlite_memory_store import SQLiteMemoryStore
from src.bootstrap.settings import Secrets
from src.core.agent_loop import AgentLoop
from src.core.auth_guard import AuthGuard
from src.core.fact_memory import FactMemoryService
from src.core.orchestrator import AgentOrchestrator
from src.core.prompt_composer import PromptComposer
from src.domain.config import (
    AppConfig,
    BrainProviderConfig,
    LongTermMemoryConfig,
    MemoryConfig,
)
from src.interfaces.brain import IChatBrain
from src.interfaces.channel import IMessagingChannel
from src.interfaces.memory import IDecisionEngine, IEmbedder, IFactStore, IMemoryStore
from src.interfaces.retry_queue import IRetryQueueStore

BrainFactory = Callable[[BrainProviderConfig, Secrets], IChatBrain]
MemoryFactory = Callable[[MemoryConfig], IMemoryStore]
FactStoreFactory = Callable[[LongTermMemoryConfig], IFactStore]
EmbedderFactory = Callable[[LongTermMemoryConfig, Secrets], IEmbedder]
DecisionFactory = Callable[[LongTermMemoryConfig, Secrets], IDecisionEngine]


def _require_gemini_key(secrets: Secrets, context: str, env_name: str = "GEMINI_API_KEY") -> str:
    if secrets.gemini_api_key is None:
        raise ValueError(f"Missing required secret {env_name} for {context}")
    return secrets.gemini_api_key.get_secret_value()


def _build_gemini(provider_cfg: BrainProviderConfig, secrets: Secrets) -> IChatBrain:
    api_key = _require_gemini_key(
        secrets,
        context="active brain 'gemini'",
        env_name=provider_cfg.api_key_env or "GEMINI_API_KEY",
    )
    return GeminiBrainAdapter.from_api_key(api_key=api_key, model_id=provider_cfg.model)


def _build_mock(provider_cfg: BrainProviderConfig, _secrets: Secrets) -> IChatBrain:
    return MockBrainAdapter(model_id=provider_cfg.model)


def _build_sqlite_memory(memory_cfg: MemoryConfig) -> IMemoryStore:
    return SQLiteMemoryStore(db_path=memory_cfg.db_path)


def _build_in_memory(_memory_cfg: MemoryConfig) -> IMemoryStore:
    return InMemoryStore()


def _build_sqlite_fact_store(cfg: LongTermMemoryConfig) -> IFactStore:
    return SQLiteFactStore(db_path=cfg.db_path, embedding_dims=cfg.embedding_dims)


def _build_in_memory_fact_store(cfg: LongTermMemoryConfig) -> IFactStore:
    return InMemoryFactStore(embedding_dims=cfg.embedding_dims)


def _build_gemini_embedder(cfg: LongTermMemoryConfig, secrets: Secrets) -> IEmbedder:
    api_key = _require_gemini_key(secrets, context="embedder 'gemini'")
    return GeminiEmbedder.from_api_key(
        api_key=api_key,
        model_id=cfg.embedding_model,
        dimensions=cfg.embedding_dims,
    )


def _build_mock_embedder(cfg: LongTermMemoryConfig, _secrets: Secrets) -> IEmbedder:
    return MockEmbedder(dimensions=cfg.embedding_dims)


def _build_gemini_decision(cfg: LongTermMemoryConfig, secrets: Secrets) -> IDecisionEngine:
    api_key = _require_gemini_key(secrets, context="decision_engine 'gemini'")
    return GeminiDecisionAdapter.from_api_key(api_key=api_key, model_id=cfg.decision_model)


def _build_mock_decision(_cfg: LongTermMemoryConfig, _secrets: Secrets) -> IDecisionEngine:
    return MockDecisionAdapter()


_BRAIN_FACTORIES: dict[str, BrainFactory] = {
    "gemini": _build_gemini,
    "mock": _build_mock,
}
_MEMORY_FACTORIES: dict[str, MemoryFactory] = {
    "sqlite": _build_sqlite_memory,
    "memory": _build_in_memory,
}
_FACT_STORE_FACTORIES: dict[str, FactStoreFactory] = {
    "sqlite": _build_sqlite_fact_store,
    "memory": _build_in_memory_fact_store,
}
_EMBEDDER_FACTORIES: dict[str, EmbedderFactory] = {
    "gemini": _build_gemini_embedder,
    "mock": _build_mock_embedder,
}
_DECISION_FACTORIES: dict[str, DecisionFactory] = {
    "gemini": _build_gemini_decision,
    "mock": _build_mock_decision,
}


def build_brain(config: AppConfig, secrets: Secrets) -> IChatBrain:
    """Instantiate the configured ``IChatBrain`` provider from ``config`` and ``secrets``."""
    active = config.brains.active
    factory = _BRAIN_FACTORIES.get(active)
    if factory is None:
        raise ValueError(f"Unsupported brain provider: {active!r}")
    return factory(config.brains.providers[active], secrets)


def build_memory_store(config: AppConfig) -> IMemoryStore:
    """Instantiate the configured ``IMemoryStore`` backend from ``config``."""
    backend = config.memory.backend
    factory = _MEMORY_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"Unsupported memory backend: {backend!r}")
    return factory(config.memory)


def build_fact_store(config: AppConfig) -> IFactStore:
    """Instantiate the configured ``IFactStore`` backend from ``config``."""
    backend = config.long_term_memory.backend
    factory = _FACT_STORE_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"Unsupported fact store backend: {backend!r}")
    return factory(config.long_term_memory)


def build_embedder(config: AppConfig, secrets: Secrets) -> IEmbedder:
    """Instantiate the configured ``IEmbedder`` provider from ``config`` and ``secrets``."""
    active = config.long_term_memory.embedder
    factory = _EMBEDDER_FACTORIES.get(active)
    if factory is None:
        raise ValueError(f"Unsupported embedder provider: {active!r}")
    return factory(config.long_term_memory, secrets)


def build_decision_engine(config: AppConfig, secrets: Secrets) -> IDecisionEngine:
    """Instantiate the configured ``IDecisionEngine`` from ``config`` and ``secrets``."""
    active = config.long_term_memory.decision_engine
    factory = _DECISION_FACTORIES.get(active)
    if factory is None:
        raise ValueError(f"Unsupported decision engine provider: {active!r}")
    return factory(config.long_term_memory, secrets)


def build_fact_memory_service(
    config: AppConfig,
    secrets: Secrets,
    brain: IChatBrain | None = None,
    fact_store: IFactStore | None = None,
    embedder: IEmbedder | None = None,
    decision_engine: IDecisionEngine | None = None,
) -> FactMemoryService:
    """Wire long-term fact memory dependencies into ``FactMemoryService``."""
    active_brain = brain if brain is not None else build_brain(config, secrets)
    active_store = fact_store if fact_store is not None else build_fact_store(config)
    active_embedder = embedder if embedder is not None else build_embedder(config, secrets)
    active_decision = (
        decision_engine
        if decision_engine is not None
        else build_decision_engine(config, secrets)
    )
    return FactMemoryService(
        brain=active_brain,
        fact_store=active_store,
        embedder=active_embedder,
        decision_engine=active_decision,
        config=config.long_term_memory,
    )


def build_orchestrator(
    config: AppConfig,
    secrets: Secrets,
    brain: IChatBrain | None = None,
    memory: IMemoryStore | None = None,
    fact_memory: FactMemoryService | None = None,
    retry_store: IRetryQueueStore | None = None,
    channel: IMessagingChannel | None = None,
    agent_loop: AgentLoop | None = None,
    prompt_composer: PromptComposer | None = None,
) -> AgentOrchestrator:
    """Wire ``AuthGuard``, ``IChatBrain``, memory, persona, retry queue, and tools."""
    guard = AuthGuard(owner_user_id=secrets.owner_telegram_id)
    active_brain = brain if brain is not None else build_brain(config, secrets)
    active_memory = memory if memory is not None else build_memory_store(config)
    return AgentOrchestrator(
        guard=guard,
        brain=active_brain,
        memory=active_memory,
        memory_config=config.memory,
        fact_memory=fact_memory,
        retry_store=retry_store,
        channel=channel,
        retry_config=config.retry_queue,
        agent_loop=agent_loop,
        prompt_composer=prompt_composer,
    )


def build_channel(config: AppConfig, secrets: Secrets) -> IMessagingChannel:
    """Instantiate the configured ``IMessagingChannel`` adapter."""
    active = config.channel.active
    if active != "telegram":
        raise ValueError(f"Unsupported channel: {active!r}")
    return TelegramChannelAdapter(token=secrets.telegram_bot_token.get_secret_value())
