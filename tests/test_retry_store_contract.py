from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.adapters.storage.in_memory_retry_store import InMemoryRetryQueueStore
from src.adapters.storage.sqlite_retry_store import SQLiteRetryQueueStore
from src.bootstrap.retry_container import build_retry_store
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
    RetryQueueConfig,
)
from src.domain.retry import RetryJob
from src.interfaces.retry_queue import IRetryQueueStore

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


def _make_job(
    job_id: str,
    user_id: str = "user-a",
    delay_seconds: int = 10,
    status_message_id: str | None = "101",
) -> RetryJob:
    return RetryJob(
        id=job_id,
        user_id=user_id,
        chat_id=f"chat-{user_id}",
        user_text=f"text-{job_id}",
        status_message_id=status_message_id,
        attempt_count=0,
        max_attempts=3,
        next_retry_at=_T0 + timedelta(seconds=delay_seconds),
        expires_at=_T0 + timedelta(seconds=300),
        created_at=_T0,
        last_error="gemini:503",
    )


@pytest.fixture(params=["memory", "sqlite"])
async def retry_store(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> AsyncIterator[IRetryQueueStore]:
    store: IRetryQueueStore
    if request.param == "memory":
        store = InMemoryRetryQueueStore()
    else:
        store = SQLiteRetryQueueStore(db_path=str(tmp_path / "retry.db"))
    await store.initialize()
    try:
        yield store
    finally:
        await store.close()


async def test_enqueue_claim_order_and_single_claim(retry_store: IRetryQueueStore) -> None:
    await retry_store.enqueue(_make_job("j2", delay_seconds=20))
    await retry_store.enqueue(_make_job("j1", delay_seconds=10))
    await retry_store.enqueue(_make_job("j3", delay_seconds=40))

    assert await retry_store.count_pending("user-a") == 3
    assert await retry_store.claim_due_jobs(_T0 + timedelta(seconds=5)) == ()

    claimed = await retry_store.claim_due_jobs(_T0 + timedelta(seconds=25), limit=10)
    assert [j.id for j in claimed] == ["j1", "j2"]
    assert [j.attempt_count for j in claimed] == [1, 1]

    # Claimed jobs are now 'processing' and must not be claimed again.
    assert await retry_store.claim_due_jobs(_T0 + timedelta(seconds=25)) == ()
    assert await retry_store.count_pending("user-a") == 3


async def test_reschedule_and_mark_succeeded_lifecycle(retry_store: IRetryQueueStore) -> None:
    await retry_store.enqueue(_make_job("j1", delay_seconds=10))
    claimed = await retry_store.claim_due_jobs(_T0 + timedelta(seconds=10))
    assert len(claimed) == 1

    await retry_store.reschedule("user-a", "j1", _T0 + timedelta(seconds=40), "gemini:429")
    assert await retry_store.claim_due_jobs(_T0 + timedelta(seconds=39)) == ()

    claimed_again = await retry_store.claim_due_jobs(_T0 + timedelta(seconds=40))
    assert len(claimed_again) == 1
    assert claimed_again[0].attempt_count == 2
    assert claimed_again[0].last_error == "gemini:429"

    assert await retry_store.mark_succeeded("user-a", "j1") is True
    assert await retry_store.mark_succeeded("user-a", "j1") is False
    assert await retry_store.count_pending("user-a") == 0


async def test_clear_user_jobs_is_strictly_tenant_isolated(retry_store: IRetryQueueStore) -> None:
    await retry_store.enqueue(_make_job("a1", user_id="user-a", status_message_id="11"))
    await retry_store.enqueue(_make_job("b1", user_id="user-b", status_message_id="22"))

    cancelled = await retry_store.clear_user_jobs("user-a")
    assert [j.id for j in cancelled] == ["a1"]
    assert await retry_store.count_pending("user-a") == 0
    assert await retry_store.count_pending("user-b") == 1
    assert await retry_store.mark_succeeded("user-a", "a1") is False
    assert await retry_store.mark_succeeded("user-b", "b1") is True


async def test_claim_respects_limit(retry_store: IRetryQueueStore) -> None:
    for idx in range(4):
        await retry_store.enqueue(_make_job(f"j{idx}", delay_seconds=10 + idx))

    first = await retry_store.claim_due_jobs(_T0 + timedelta(seconds=20), limit=2)
    second = await retry_store.claim_due_jobs(_T0 + timedelta(seconds=20), limit=2)
    assert len(first) == 2
    assert len(second) == 2


def test_storage_swap_via_config_builds_expected_retry_store(tmp_path: Path) -> None:
    base = AppConfig(
        app=AppMetadataConfig(name="vision"),
        brains=BrainsConfig(active="mock", providers={"mock": BrainProviderConfig(model="m")}),
        channel=ChannelConfig(active="telegram"),
        retry_queue=RetryQueueConfig(backend="memory"),
    )
    assert isinstance(build_retry_store(base), InMemoryRetryQueueStore)

    sqlite_cfg = base.model_copy(
        update={"retry_queue": RetryQueueConfig(backend="sqlite", db_path=str(tmp_path / "r.db"))}
    )
    assert isinstance(build_retry_store(sqlite_cfg), SQLiteRetryQueueStore)
