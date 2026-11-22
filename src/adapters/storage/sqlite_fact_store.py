import asyncio
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import sqlite_vec  # type: ignore[import-untyped]

from src.adapters.storage.fact_store_helpers import (
    fts_search_ranks,
    fuse_rrf,
    row_to_memory_fact,
    serialize_float32,
    sqlite_fact_schema_sql,
    validate_user_id,
    vec_search_ranks,
)
from src.domain.memory import FactSearchResult, MemoryFact


class SQLiteFactStore:
    """Async ``IFactStore`` backed by SQLite WAL + ``sqlite-vec`` + ``FTS5`` + RRF."""

    def __init__(self, db_path: str, embedding_dims: int = 768) -> None:
        """Initialize the store with SQLite path and fixed vector dimensionality."""
        cleaned = db_path.strip()
        if not cleaned:
            raise ValueError("db_path must not be empty")
        if embedding_dims <= 0:
            raise ValueError("embedding_dims must be positive")
        self._db_path = cleaned
        self._embedding_dims = embedding_dims
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    async def initialize(self) -> None:
        """Open SQLite WAL connection, safely load ``sqlite-vec``, and create schema."""
        if self._conn is not None:
            return
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self._db_path)
        try:
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA journal_mode=WAL")
            await conn.execute("PRAGMA synchronous=NORMAL")
            await conn.execute("PRAGMA busy_timeout=5000")

            await conn.enable_load_extension(True)
            try:
                await conn.load_extension(sqlite_vec.loadable_path())
            finally:
                await conn.enable_load_extension(False)

            for stmt in sqlite_fact_schema_sql(self._embedding_dims):
                await conn.execute(stmt)
            await conn.commit()
        except Exception:
            await conn.close()
            raise
        self._conn = conn

    async def add_fact(
        self, user_id: str, content: str, category: str, embedding: Sequence[float]
    ) -> MemoryFact:
        """Insert a fact into ``facts``, ``facts_vec``, and ``facts_fts`` atomically."""
        validate_user_id(user_id)
        cleaned_content = content.strip()
        cleaned_category = category.strip() or "general"
        if not cleaned_content:
            raise ValueError("content must not be empty")
        blob = serialize_float32(embedding, self._embedding_dims)
        now = datetime.now(UTC)

        conn = self._require_conn()
        async with self._write_lock:
            try:
                cursor = await conn.execute(
                    "INSERT INTO facts (user_id, content, category, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (user_id, cleaned_content, cleaned_category, now.isoformat()),
                )
                fact_id = cursor.lastrowid
                assert fact_id is not None
                await conn.execute(
                    "INSERT INTO facts_vec (fact_id, user_id, embedding) VALUES (?, ?, ?)",
                    (fact_id, user_id, blob),
                )
                await conn.execute(
                    "INSERT INTO facts_fts (rowid, content, category, user_id) "
                    "VALUES (?, ?, ?, ?)",
                    (fact_id, cleaned_content, cleaned_category, user_id),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

        return MemoryFact(
            id=str(fact_id),
            user_id=user_id,
            content=cleaned_content,
            category=cleaned_category,
            created_at=now,
        )

    async def find_closest_distance(
        self, user_id: str, embedding: Sequence[float]
    ) -> float | None:
        """Return cosine distance to ``user_id``'s nearest fact, or ``None``."""
        validate_user_id(user_id)
        blob = serialize_float32(embedding, self._embedding_dims)
        conn = self._require_conn()
        async with conn.execute(
            "SELECT distance FROM facts_vec WHERE embedding MATCH ? AND k = 1 AND user_id = ?",
            (blob, user_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        dist = float(row["distance"])
        return None if math.isnan(dist) else dist

    async def hybrid_search(
        self,
        user_id: str,
        query_text: str,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> tuple[FactSearchResult, ...]:
        """Fuse ``vec0`` semantic hits and ``FTS5`` keyword hits via RRF for ``user_id``."""
        validate_user_id(user_id)
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        blob = serialize_float32(query_embedding, self._embedding_dims)
        conn = self._require_conn()
        candidate_k = max(top_k * 3, 15)

        vec_ranks = await vec_search_ranks(conn, user_id, blob, candidate_k)
        fts_ranks = await fts_search_ranks(conn, user_id, query_text, candidate_k)
        top_items = fuse_rrf(vec_ranks, fts_ranks, top_k=top_k)
        if not top_items:
            return ()

        placeholders = ",".join("?" for _ in top_items)
        params: list[object] = [user_id, *(fid for _, fid, _ in top_items)]
        async with conn.execute(
            f"SELECT id, user_id, content, category, created_at FROM facts "
            f"WHERE user_id = ? AND id IN ({placeholders})",
            params,
        ) as cursor:
            rows_by_id = {int(row["id"]): row for row in await cursor.fetchall()}

        return tuple(
            FactSearchResult(
                fact=row_to_memory_fact(rows_by_id[fid]), score=score, source=source
            )
            for score, fid, source in top_items
            if fid in rows_by_id
        )

    async def list_facts(self, user_id: str, limit: int = 50) -> tuple[MemoryFact, ...]:
        """List stored facts strictly for ``user_id`` ordered by ID ascending."""
        validate_user_id(user_id)
        if limit <= 0:
            raise ValueError("limit must be positive")
        conn = self._require_conn()
        async with conn.execute(
            "SELECT id, user_id, content, category, created_at FROM facts "
            "WHERE user_id = ? ORDER BY id ASC LIMIT ?",
            (user_id, limit),
        ) as cursor:
            rows = await cursor.fetchall()
        return tuple(row_to_memory_fact(row) for row in rows)

    async def delete_fact(self, user_id: str, fact_id: str) -> bool:
        """Delete a single fact owned by ``user_id`` across all three tables."""
        validate_user_id(user_id)
        try:
            numeric_id = int(fact_id.strip())
        except ValueError:
            return False

        conn = self._require_conn()
        async with self._write_lock:
            try:
                cursor = await conn.execute(
                    "DELETE FROM facts WHERE id = ? AND user_id = ?", (numeric_id, user_id)
                )
                if cursor.rowcount <= 0:
                    await conn.rollback()
                    return False
                await conn.execute(
                    "DELETE FROM facts_vec WHERE fact_id = ? AND user_id = ?", (numeric_id, user_id)
                )
                await conn.execute(
                    "DELETE FROM facts_fts WHERE rowid = ? AND user_id = ?", (numeric_id, user_id)
                )
                await conn.commit()
                return True
            except Exception:
                await conn.rollback()
                raise

    async def clear_facts(self, user_id: str) -> int:
        """Delete all facts owned by ``user_id`` across all three tables."""
        validate_user_id(user_id)
        conn = self._require_conn()
        async with self._write_lock:
            try:
                cursor = await conn.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
                deleted = max(0, cursor.rowcount)
                await conn.execute("DELETE FROM facts_vec WHERE user_id = ?", (user_id,))
                await conn.execute("DELETE FROM facts_fts WHERE user_id = ?", (user_id,))
                await conn.commit()
                return deleted
            except Exception:
                await conn.rollback()
                raise

    async def close(self) -> None:
        """Close the SQLite connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _require_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SQLiteFactStore.initialize() must be called before use")
        return self._conn
