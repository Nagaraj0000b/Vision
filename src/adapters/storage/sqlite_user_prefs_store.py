import asyncio
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from src.adapters.storage.in_memory_user_prefs_store import apply_prefs_update
from src.domain.persona import UserPreferences, UserPreferencesUpdate

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS user_preferences (
    user_id TEXT PRIMARY KEY,
    preferred_name TEXT,
    tone TEXT NOT NULL,
    language TEXT NOT NULL,
    timezone TEXT NOT NULL,
    currency TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


def _validate_user_id(user_id: str) -> str:
    cleaned = user_id.strip()
    if not cleaned:
        raise ValueError("user_id must not be empty")
    return cleaned


class SQLiteUserPrefsStore:
    """Async ``IUserPrefsStore`` backed by SQLite in WAL mode via ``aiosqlite``."""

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
            await conn.execute(_SCHEMA_SQL)
            await conn.commit()
        except Exception:
            await conn.close()
            raise
        self._conn = conn

    async def get_prefs(self, user_id: str) -> UserPreferences:
        """Fetch saved preferences for ``user_id``, or defaults if none exist."""
        uid = _validate_user_id(user_id)
        conn = self._require_conn()
        async with conn.execute(
            "SELECT preferred_name, tone, language, timezone, currency "
            "FROM user_preferences WHERE user_id = ?",
            (uid,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return UserPreferences(user_id=uid)
        preferred_name, tone, language, timezone, currency = row
        return UserPreferences(
            user_id=uid,
            preferred_name=str(preferred_name) if preferred_name is not None else None,
            tone=str(tone),
            language=str(language),
            timezone=str(timezone),
            currency=str(currency),
        )

    async def update_prefs(
        self,
        user_id: str,
        update: UserPreferencesUpdate,
    ) -> UserPreferences:
        """Atomically read-modify-upsert ``user_id``'s preferences in SQLite."""
        uid = _validate_user_id(user_id)
        conn = self._require_conn()
        now_iso = datetime.now(UTC).isoformat()

        async with self._write_lock:
            current = await self.get_prefs(uid)
            updated = apply_prefs_update(current, update)
            try:
                await conn.execute(
                    "INSERT INTO user_preferences "
                    "(user_id, preferred_name, tone, language, timezone, currency, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(user_id) DO UPDATE SET "
                    "preferred_name = excluded.preferred_name, "
                    "tone = excluded.tone, "
                    "language = excluded.language, "
                    "timezone = excluded.timezone, "
                    "currency = excluded.currency, "
                    "updated_at = excluded.updated_at",
                    (
                        uid,
                        updated.preferred_name,
                        updated.tone,
                        updated.language,
                        updated.timezone,
                        updated.currency,
                        now_iso,
                    ),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
            return updated

    async def reset_prefs(self, user_id: str) -> None:
        """Delete ``user_id``'s saved preference row from SQLite."""
        uid = _validate_user_id(user_id)
        conn = self._require_conn()
        async with self._write_lock:
            try:
                await conn.execute("DELETE FROM user_preferences WHERE user_id = ?", (uid,))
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
            raise RuntimeError(
                "SQLiteUserPrefsStore is not initialized; call initialize() first"
            )
        return self._conn
