---
name: sqlite-async-patterns
description: >-
  Enforces Vision's async SQLite storage conventions for aiosqlite, WAL mode,
  busy_timeout=5000, sqlite-vec vec0 virtual tables, FTS5 keyword search, RRF
  hybrid ranking, and multi-tenant user_id isolation. Use when building or
  reviewing adapters in src/adapters/storage/.
---

# Async SQLite + Hybrid Vector/FTS5 Patterns (`sqlite-async-patterns`)

Follow these exact rules for every SQLite adapter in `src/adapters/storage/`:

1. **Connection & WAL Lifecycle (`initialize()` / `close()`):**
   - Create parent dirs unless `db_path == ":memory:"` or starts with `"file:"`.
   - On connect, immediately execute:
     `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA busy_timeout=5000`.
   - On setup failure, call `await conn.close()` before re-raising.
2. **Safe `sqlite-vec` Extension Loading:**
   - Wrap `await conn.load_extension(sqlite_vec.loadable_path())` inside `await conn.enable_load_extension(True)` and a `finally: await conn.enable_load_extension(False)` block.
   - Pack embeddings as little-endian float32 blobs (`struct.pack(f"<{dims}f", ...)`).
3. **Single-Writer Serialization & Atomic Transactions:**
   - Guard all writes (`INSERT`, `UPDATE`, `DELETE`) with `async with self._write_lock:`.
   - Wrap multi-statement mutations in `try: ... await conn.commit() except Exception: await conn.rollback(); raise`.
   - Use `BEGIN IMMEDIATE` when atomically claiming queued rows (`claim_due_jobs`).
4. **Multi-Tenant `user_id` Partitioning & Hybrid Search (`RRF_K = 60`):**
   - Validate `user_id.strip()` on every public method before touching SQLite.
   - Partition `vec0` tables with `user_id TEXT PARTITION KEY` (`WHERE embedding MATCH ? AND k = ? AND user_id = ?`).
   - Include `user_id UNINDEXED` in `FTS5` tables, sanitize user text into quoted alphanumeric tokens (`"tok1" OR "tok2"`), and fuse vector + FTS5 1-based ranks via Reciprocal Rank Fusion (`1 / (60 + rank)`).
   - Always pair each SQLite store with an identical-contract `InMemory*Store` fake and shared contract tests.
