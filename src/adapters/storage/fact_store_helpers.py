import re
import struct
from collections.abc import Mapping, Sequence
from datetime import datetime

import aiosqlite

from src.domain.memory import FactSource, MemoryFact

RRF_K = 60
_FTS_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def validate_user_id(user_id: str) -> None:
    """Ensure ``user_id`` is non-empty and non-blank."""
    if not user_id or not user_id.strip():
        raise ValueError("user_id must not be empty")


def serialize_float32(embedding: Sequence[float], expected_dims: int) -> bytes:
    """Pack a fixed-length float sequence into little-endian float32 bytes for ``vec0``."""
    if len(embedding) != expected_dims:
        raise ValueError(f"Expected {expected_dims}-dim embedding, got {len(embedding)}")
    return struct.pack(f"<{expected_dims}f", *(float(v) for v in embedding))


def sanitize_fts_query(query_text: str) -> str | None:
    """Convert arbitrary user text into a safe FTS5 ``OR`` token query."""
    tokens = _FTS_TOKEN_RE.findall(query_text.lower())
    if not tokens:
        return None
    unique_tokens = list(dict.fromkeys(tokens))[:16]
    return " OR ".join(f'"{token}"' for token in unique_tokens)


def tokenize_text(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens for in-memory keyword matching."""
    return set(_FTS_TOKEN_RE.findall(text.lower()))


def fuse_rrf[K: (int, str)](
    vec_ranks: Mapping[K, int],
    keyword_ranks: Mapping[K, int],
    top_k: int,
) -> list[tuple[float, K, FactSource]]:
    """Combine vector and keyword 1-based rank maps using Reciprocal Rank Fusion."""
    fused_ids = set(vec_ranks) | set(keyword_ranks)
    scored: list[tuple[float, K, FactSource]] = []
    for item_id in fused_ids:
        in_vec = item_id in vec_ranks
        in_kw = item_id in keyword_ranks
        score = (1.0 / (RRF_K + vec_ranks[item_id]) if in_vec else 0.0) + (
            1.0 / (RRF_K + keyword_ranks[item_id]) if in_kw else 0.0
        )
        source: FactSource = (
            "hybrid" if (in_vec and in_kw) else ("vector" if in_vec else "keyword")
        )
        scored.append((score, item_id, source))
    scored.sort(key=lambda item: (-item[0], int(item[1])))
    return scored[:top_k]


def row_to_memory_fact(row: aiosqlite.Row) -> MemoryFact:
    """Convert a SQLite row into a frozen ``MemoryFact`` DTO."""
    return MemoryFact(
        id=str(row["id"]),
        user_id=str(row["user_id"]),
        content=str(row["content"]),
        category=str(row["category"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


async def vec_search_ranks(
    conn: aiosqlite.Connection, user_id: str, blob: bytes, limit: int
) -> dict[int, int]:
    """Return 1-based ``vec0`` cosine distance ranks for ``user_id``."""
    async with conn.execute(
        "SELECT fact_id, distance FROM facts_vec "
        "WHERE embedding MATCH ? AND k = ? AND user_id = ? ORDER BY distance ASC",
        (blob, limit, user_id),
    ) as cursor:
        rows = await cursor.fetchall()
        return {int(row["fact_id"]): rank for rank, row in enumerate(rows, 1)}


async def fts_search_ranks(
    conn: aiosqlite.Connection, user_id: str, query_text: str, limit: int
) -> dict[int, int]:
    """Return 1-based ``FTS5`` BM25 keyword ranks for ``user_id``."""
    fts_query = sanitize_fts_query(query_text)
    if fts_query is None:
        return {}
    async with conn.execute(
        "SELECT rowid AS fact_id, bm25(facts_fts) AS rank FROM facts_fts "
        "WHERE facts_fts MATCH ? AND user_id = ? ORDER BY rank ASC LIMIT ?",
        (fts_query, user_id, limit),
    ) as cursor:
        rows = await cursor.fetchall()
        return {int(row["fact_id"]): rank for rank, row in enumerate(rows, 1)}


def sqlite_fact_schema_sql(embedding_dims: int) -> tuple[str, ...]:
    """Return DDL statements for ``facts``, ``facts_vec``, and ``facts_fts``."""
    return (
        """
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            content TEXT NOT NULL,
            category TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_facts_user_id_id ON facts (user_id, id)",
        f"""
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec USING vec0(
            fact_id INTEGER PRIMARY KEY,
            user_id TEXT PARTITION KEY,
            embedding float[{embedding_dims}] distance_metric=cosine
        )
        """,
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
            content,
            category,
            user_id UNINDEXED
        )
        """,
    )
