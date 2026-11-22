import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import aiosqlite

from src.domain.memory import ChatMessage, ChatRole, ConversationContext

_SCHEMA_SQL = (
    """
    CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        content TEXT NOT NULL,
        created_at TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chat_messages_user_id_id
    ON chat_messages (user_id, id)
    """,
    """
    CREATE TABLE IF NOT EXISTS conversation_summaries (
        user_id TEXT PRIMARY KEY,
        summary TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
)


def _validate_user_id(user_id: str) -> None:
    if not user_id or not user_id.strip():
        raise ValueError("user_id must not be empty")


class SQLiteMemoryStore:
    """Async ``IMemoryStore`` adapter backed by SQLite in WAL mode via ``aiosqlite``."""

    def __init__(self, db_path: str) -> None:
        """Initialize the store with the target SQLite database path."""
        cleaned = db_path.strip()
        if not cleaned:
            raise ValueError("db_path must not be empty")
        self._db_path = cleaned
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Open the SQLite connection, enable WAL mode, and ensure schema exists."""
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
            await conn.commit()
        except Exception:
            await conn.close()
            raise
        self._conn = conn

    async def append_messages(self, user_id: str, messages: Sequence[ChatMessage]) -> None:
        """Insert ``messages`` for ``user_id`` within a single transaction."""
        _validate_user_id(user_id)
        conn = self._require_conn()
        if not messages:
            return
        rows = [
            (user_id, msg.role, msg.content, msg.created_at.astimezone(UTC).isoformat())
            for msg in messages
        ]
        async with self._write_lock:
            try:
                await conn.executemany(
                    "INSERT INTO chat_messages (user_id, role, content, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    rows,
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def get_context(
        self,
        user_id: str,
        limit: int | None = None,
    ) -> ConversationContext:
        """Fetch ``user_id``'s summary and up to ``limit`` chronological recent messages."""
        _validate_user_id(user_id)
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        conn = self._require_conn()

        async with conn.execute(
            "SELECT summary FROM conversation_summaries WHERE user_id = ?",
            (user_id,),
        ) as cur:
            summary_row = await cur.fetchone()
        summary = str(summary_row[0]) if summary_row is not None else None

        if limit == 0:
            return ConversationContext(summary=summary, recent_messages=())

        if limit is None:
            async with conn.execute(
                "SELECT role, content, created_at FROM chat_messages "
                "WHERE user_id = ? ORDER BY id ASC",
                (user_id,),
            ) as cur:
                rows = list(await cur.fetchall())
        else:
            async with conn.execute(
                "SELECT role, content, created_at FROM chat_messages "
                "WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ) as cur:
                rows = list(reversed(list(await cur.fetchall())))

        messages = tuple(
            ChatMessage(
                role=cast(ChatRole, str(role)),
                content=str(content),
                created_at=datetime.fromisoformat(str(created_at)).astimezone(UTC),
            )
            for role, content, created_at in rows
        )
        return ConversationContext(summary=summary, recent_messages=messages)

    async def save_summary_and_prune(
        self,
        user_id: str,
        summary: str,
        prune_count: int,
    ) -> None:
        """Upsert ``summary`` and delete the oldest ``prune_count`` rows for ``user_id``."""
        _validate_user_id(user_id)
        cleaned = summary.strip()
        if not cleaned:
            raise ValueError("summary must not be empty")
        if prune_count < 0:
            raise ValueError("prune_count must be non-negative")
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()

        async with self._write_lock:
            try:
                await conn.execute(
                    "INSERT INTO conversation_summaries (user_id, summary, updated_at) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(user_id) DO UPDATE SET "
                    "summary = excluded.summary, updated_at = excluded.updated_at",
                    (user_id, cleaned, now_iso),
                )
                if prune_count > 0:
                    await conn.execute(
                        "DELETE FROM chat_messages WHERE user_id = ? AND id IN ("
                        "SELECT id FROM chat_messages WHERE user_id = ? ORDER BY id ASC LIMIT ?"
                        ")",
                        (user_id, user_id, prune_count),
                    )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def clear_history(self, user_id: str) -> None:
        """Delete all messages and summary rows belonging to ``user_id``."""
        _validate_user_id(user_id)
        conn = self._require_conn()
        async with self._write_lock:
            try:
                await conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
                await conn.execute(
                    "DELETE FROM conversation_summaries WHERE user_id = ?",
                    (user_id,),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def close(self) -> None:
        """Close the active SQLite connection if open."""
        conn = self._conn
        if conn is None:
            return
        self._conn = None
        await conn.close()

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteMemoryStore is not initialized; call initialize() first")
        return self._conn
