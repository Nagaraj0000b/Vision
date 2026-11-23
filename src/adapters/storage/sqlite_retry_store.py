import asyncio
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from src.domain.retry import RetryJob

_TERMINAL_RETENTION_SECONDS = 86400.0

_SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS retry_jobs (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        chat_id TEXT NOT NULL,
        user_text TEXT NOT NULL,
        status_message_id TEXT,
        status TEXT NOT NULL CHECK (status IN ('pending', 'processing', 'succeeded', 'failed')),
        attempt_count INTEGER NOT NULL DEFAULT 0,
        max_attempts INTEGER NOT NULL,
        next_retry_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        last_error TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_retry_jobs_status_next_retry "
    "ON retry_jobs (status, next_retry_at)",
    "CREATE INDEX IF NOT EXISTS idx_retry_jobs_user_status ON retry_jobs (user_id, status)",
)

_SELECT_COLS = (
    "id, user_id, chat_id, user_text, status_message_id, attempt_count, "
    "max_attempts, next_retry_at, expires_at, created_at, last_error"
)


def _validate_user_id(user_id: str) -> None:
    if not user_id or not user_id.strip():
        raise ValueError("user_id must not be empty")


def _to_epoch(dt: datetime) -> float:
    return dt.astimezone(UTC).timestamp()


def _row_to_job(row: tuple[object, ...]) -> RetryJob:
    return RetryJob(
        id=str(row[0]),
        user_id=str(row[1]),
        chat_id=str(row[2]),
        user_text=str(row[3]),
        status_message_id=str(row[4]) if row[4] is not None else None,
        attempt_count=int(str(row[5])),
        max_attempts=int(str(row[6])),
        next_retry_at=datetime.fromtimestamp(float(str(row[7])), tz=UTC),
        expires_at=datetime.fromtimestamp(float(str(row[8])), tz=UTC),
        created_at=datetime.fromtimestamp(float(str(row[9])), tz=UTC),
        last_error=str(row[10]) if row[10] is not None else None,
    )


class SQLiteRetryQueueStore:
    """Async ``IRetryQueueStore`` backed by SQLite in WAL mode via ``aiosqlite``."""

    def __init__(self, db_path: str) -> None:
        cleaned = db_path.strip()
        if not cleaned:
            raise ValueError("db_path must not be empty")
        self._db_path = cleaned
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Open SQLite in WAL mode, create schema, recover orphaned jobs, and purge old rows."""
        if self._conn is not None:
            return
        if self._db_path != ":memory:" and not self._db_path.startswith("file:"):
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._db_path)
        try:
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=NORMAL")
            await conn.execute("PRAGMA busy_timeout=5000")
            for stmt in _SCHEMA_SQL:
                await conn.execute(stmt)
            now_ts = datetime.now(UTC).timestamp()
            await conn.execute(
                "UPDATE retry_jobs SET status = 'pending', updated_at = ? "
                "WHERE status = 'processing'",
                (now_ts,),
            )
            await conn.execute(
                "DELETE FROM retry_jobs WHERE status IN ('succeeded', 'failed') AND updated_at < ?",
                (now_ts - _TERMINAL_RETENTION_SECONDS,),
            )
            await conn.commit()
        except Exception:
            await conn.close()
            raise
        self._conn = conn

    async def enqueue(self, job: RetryJob) -> None:
        """Insert a new ``pending`` retry job."""
        _validate_user_id(job.user_id)
        now_ts = _to_epoch(job.created_at)
        await self._execute_write(
            "INSERT INTO retry_jobs ("
            "id, user_id, chat_id, user_text, status_message_id, status, "
            "attempt_count, max_attempts, next_retry_at, expires_at, "
            "created_at, updated_at, last_error"
            ") VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)",
            (
                job.id, job.user_id, job.chat_id, job.user_text, job.status_message_id,
                job.attempt_count, job.max_attempts, _to_epoch(job.next_retry_at),
                _to_epoch(job.expires_at), now_ts, now_ts, job.last_error,
            ),
        )

    async def count_pending(self, user_id: str) -> int:
        """Return count of ``pending`` and ``processing`` jobs belonging to ``user_id``."""
        _validate_user_id(user_id)
        conn = self._require_conn()
        async with conn.execute(
            "SELECT COUNT(*) FROM retry_jobs "
            "WHERE user_id = ? AND status IN ('pending', 'processing')",
            (user_id,),
        ) as cur:
            row = await cur.fetchone()
        return int(row[0]) if row is not None else 0

    async def claim_due_jobs(self, now: datetime, limit: int = 10) -> tuple[RetryJob, ...]:
        """Atomically claim due ``pending`` jobs, moving them to ``processing``."""
        if limit <= 0:
            return ()
        conn = self._require_conn()
        now_ts = _to_epoch(now)
        claimed: list[RetryJob] = []
        async with self._write_lock:
            try:
                await conn.execute("BEGIN IMMEDIATE")
                async with conn.execute(
                    f"SELECT {_SELECT_COLS} FROM retry_jobs "
                    "WHERE status = 'pending' AND next_retry_at <= ? "
                    "ORDER BY next_retry_at ASC, created_at ASC LIMIT ?",
                    (now_ts, limit),
                ) as cur:
                    rows = list(await cur.fetchall())

                for row in rows:
                    job = _row_to_job(tuple(row))
                    new_attempt = job.attempt_count + 1
                    await conn.execute(
                        "UPDATE retry_jobs SET status = 'processing', "
                        "attempt_count = ?, updated_at = ? WHERE id = ? AND user_id = ?",
                        (new_attempt, now_ts, job.id, job.user_id),
                    )
                    claimed.append(job.model_copy(update={"attempt_count": new_attempt}))
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return tuple(claimed)

    async def mark_succeeded(self, user_id: str, job_id: str) -> bool:
        """Mark an active job as ``succeeded``; returns ``False`` if cancelled/missing."""
        _validate_user_id(user_id)
        updated = await self._execute_write(
            "UPDATE retry_jobs SET status = 'succeeded', updated_at = ? "
            "WHERE id = ? AND user_id = ? AND status IN ('pending', 'processing')",
            (datetime.now(UTC).timestamp(), job_id, user_id),
        )
        return updated > 0

    async def reschedule(
        self,
        user_id: str,
        job_id: str,
        next_retry_at: datetime,
        last_error: str,
    ) -> None:
        """Move an active job back to ``pending`` with updated backoff timestamp and reason."""
        _validate_user_id(user_id)
        await self._execute_write(
            "UPDATE retry_jobs SET status = 'pending', next_retry_at = ?, "
            "last_error = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND status IN ('pending', 'processing')",
            (_to_epoch(next_retry_at), last_error, datetime.now(UTC).timestamp(), job_id, user_id),
        )

    async def mark_failed(self, user_id: str, job_id: str, last_error: str) -> None:
        """Mark an active job as permanently ``failed``."""
        _validate_user_id(user_id)
        await self._execute_write(
            "UPDATE retry_jobs SET status = 'failed', last_error = ?, updated_at = ? "
            "WHERE id = ? AND user_id = ? AND status IN ('pending', 'processing')",
            (last_error, datetime.now(UTC).timestamp(), job_id, user_id),
        )

    async def clear_user_jobs(self, user_id: str) -> tuple[RetryJob, ...]:
        """Delete all active jobs for ``user_id`` and return the cancelled ``RetryJob`` tuples."""
        _validate_user_id(user_id)
        conn = self._require_conn()
        async with self._write_lock:
            try:
                async with conn.execute(
                    f"SELECT {_SELECT_COLS} FROM retry_jobs "
                    "WHERE user_id = ? AND status IN ('pending', 'processing')",
                    (user_id,),
                ) as cur:
                    rows = list(await cur.fetchall())
                await conn.execute(
                    "DELETE FROM retry_jobs "
                    "WHERE user_id = ? AND status IN ('pending', 'processing')",
                    (user_id,),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return tuple(_row_to_job(tuple(row)) for row in rows)

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        conn = self._conn
        if conn is None:
            return
        self._conn = None
        await conn.close()

    async def _execute_write(self, sql: str, params: tuple[object, ...]) -> int:
        conn = self._require_conn()
        async with self._write_lock:
            try:
                cur = await conn.execute(sql, params)
                await conn.commit()
                return cur.rowcount
            except Exception:
                await conn.rollback()
                raise

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteRetryQueueStore is not initialized; call initialize() first")
        return self._conn
