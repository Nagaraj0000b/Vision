from datetime import UTC, datetime, timedelta
from pathlib import Path

import aiosqlite

from src.adapters.storage.sqlite_retry_store import SQLiteRetryQueueStore
from src.domain.retry import RetryJob

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


def _job(job_id: str, user_id: str = "100001") -> RetryJob:
    return RetryJob(
        id=job_id,
        user_id=user_id,
        chat_id="501",
        user_text="persist me",
        status_message_id="77",
        attempt_count=0,
        max_attempts=3,
        next_retry_at=_T0 + timedelta(seconds=10),
        expires_at=_T0 + timedelta(seconds=300),
        created_at=_T0,
        last_error="gemini:503",
    )


async def test_sqlite_retry_store_persists_and_recovers_stuck_processing_on_restart(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "vision.db"
    store1 = SQLiteRetryQueueStore(db_path=str(db_file))
    await store1.initialize()
    await store1.enqueue(_job("job-stuck"))

    claimed = await store1.claim_due_jobs(_T0 + timedelta(seconds=10))
    assert len(claimed) == 1
    assert claimed[0].attempt_count == 1
    # Simulate process crash while job is in 'processing' state.
    await store1.close()

    store2 = SQLiteRetryQueueStore(db_path=str(db_file))
    await store2.initialize()
    try:
        assert await store2.count_pending("100001") == 1
        reclaimed = await store2.claim_due_jobs(_T0 + timedelta(seconds=10))
        assert len(reclaimed) == 1
        assert reclaimed[0].id == "job-stuck"
        # Attempt count from before crash is preserved + incremented on re-claim.
        assert reclaimed[0].attempt_count == 2
    finally:
        await store2.close()


async def test_sqlite_retry_store_sets_wal_and_busy_timeout(tmp_path: Path) -> None:
    db_file = tmp_path / "wal.db"
    store = SQLiteRetryQueueStore(db_path=str(db_file))
    await store.initialize()
    try:
        conn = store._require_conn()
        async with conn.execute("PRAGMA journal_mode") as cur:
            row = await cur.fetchone()
            assert row is not None and str(row[0]).lower() == "wal"
        async with conn.execute("PRAGMA busy_timeout") as cur:
            row = await cur.fetchone()
            assert row is not None and int(row[0]) == 5000
    finally:
        await store.close()


async def test_sqlite_retry_store_purges_old_terminal_rows_on_startup(tmp_path: Path) -> None:
    db_file = tmp_path / "purge.db"
    store = SQLiteRetryQueueStore(db_path=str(db_file))
    await store.initialize()
    await store.enqueue(_job("old-done"))
    await store.mark_succeeded("100001", "old-done")
    await store.close()

    old_ts = (datetime.now(UTC) - timedelta(hours=25)).timestamp()
    async with aiosqlite.connect(str(db_file)) as conn:
        await conn.execute("UPDATE retry_jobs SET updated_at = ? WHERE id = 'old-done'", (old_ts,))
        await conn.commit()

    store2 = SQLiteRetryQueueStore(db_path=str(db_file))
    await store2.initialize()
    try:
        conn2 = store2._require_conn()
        async with conn2.execute("SELECT COUNT(*) FROM retry_jobs") as cur:
            row = await cur.fetchone()
            assert row is not None and int(row[0]) == 0
    finally:
        await store2.close()


async def test_sqlite_retry_store_parameterizes_malicious_user_id(tmp_path: Path) -> None:
    store = SQLiteRetryQueueStore(db_path=str(tmp_path / "safe.db"))
    await store.initialize()
    try:
        await store.enqueue(_job("real-job", user_id="100001"))
        malicious = "100001' OR '1'='1"
        assert await store.count_pending(malicious) == 0
        assert await store.clear_user_jobs(malicious) == ()
        assert await store.count_pending("100001") == 1
    finally:
        await store.close()
