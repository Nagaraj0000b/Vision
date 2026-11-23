from collections.abc import Callable

from src.adapters.storage.in_memory_retry_store import InMemoryRetryQueueStore
from src.adapters.storage.sqlite_retry_store import SQLiteRetryQueueStore
from src.core.orchestrator import AgentOrchestrator
from src.core.retry_worker import RetryWorker
from src.domain.config import AppConfig, RetryQueueConfig
from src.interfaces.channel import IMessagingChannel
from src.interfaces.retry_queue import IRetryQueueStore

RetryStoreFactory = Callable[[RetryQueueConfig], IRetryQueueStore]


def _build_sqlite_retry_store(cfg: RetryQueueConfig) -> IRetryQueueStore:
    return SQLiteRetryQueueStore(db_path=cfg.db_path)


def _build_in_memory_retry_store(_cfg: RetryQueueConfig) -> IRetryQueueStore:
    return InMemoryRetryQueueStore()


_RETRY_STORE_FACTORIES: dict[str, RetryStoreFactory] = {
    "sqlite": _build_sqlite_retry_store,
    "memory": _build_in_memory_retry_store,
}


def build_retry_store(config: AppConfig) -> IRetryQueueStore:
    """Instantiate the configured ``IRetryQueueStore`` backend from ``config``."""
    backend = config.retry_queue.backend
    factory = _RETRY_STORE_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"Unsupported retry queue backend: {backend!r}")
    return factory(config.retry_queue)


def build_retry_worker(
    config: AppConfig,
    retry_store: IRetryQueueStore,
    channel: IMessagingChannel,
    orchestrator: AgentOrchestrator,
) -> RetryWorker:
    """Wire ``IRetryQueueStore``, ``IMessagingChannel``, and orchestrator into ``RetryWorker``."""
    return RetryWorker(
        store=retry_store,
        channel=channel,
        executor=orchestrator.execute_queued_turn,
        config=config.retry_queue,
    )
