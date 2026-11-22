from datetime import UTC, datetime
from pathlib import Path

import aiosqlite
import pytest

from src.adapters.storage.sqlite_memory_store import SQLiteMemoryStore
from src.domain.memory import ChatMessage

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


async def test_initialize_creates_parent_dirs_wal_mode_and_index(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "deep" / "vision.db"
    store = SQLiteMemoryStore(db_path=str(db_path))

    await store.initialize()
    await store.initialize()  # idempotent
    try:
        assert db_path.exists()
        async with aiosqlite.connect(str(db_path)) as inspector:
            async with inspector.execute("PRAGMA journal_mode") as cur:
                row = await cur.fetchone()
            assert row is not None
            assert str(row[0]).lower() == "wal"

            async with inspector.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name=?",
                ("idx_chat_messages_user_id_id",),
            ) as cur:
                idx_row = await cur.fetchone()
            assert idx_row is not None
    finally:
        await store.close()


async def test_sqlite_persists_messages_and_summary_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "restart.db"

    store1 = SQLiteMemoryStore(db_path=str(db_path))
    await store1.initialize()
    await store1.append_messages(
        "100001",
        (
            ChatMessage(role="user", content="remember my favorite color is teal", created_at=_T0),
            ChatMessage(role="assistant", content="Noted: teal.", created_at=_T0),
        ),
    )
    await store1.save_summary_and_prune("100001", "User likes teal.", prune_count=0)
    await store1.close()

    store2 = SQLiteMemoryStore(db_path=str(db_path))
    await store2.initialize()
    try:
        ctx = await store2.get_context("100001")
        assert ctx.summary == "User likes teal."
        assert [m.content for m in ctx.recent_messages] == [
            "remember my favorite color is teal",
            "Noted: teal.",
        ]
    finally:
        await store2.close()


async def test_sql_injection_style_user_id_is_treated_literally(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "inject.db"))
    await store.initialize()
    try:
        await store.append_messages(
            "100001",
            (ChatMessage(role="user", content="private note", created_at=_T0),),
        )
        attacker_id = "1' OR '1'='1"
        ctx = await store.get_context(attacker_id)
        assert ctx.summary is None
        assert ctx.recent_messages == ()

        await store.clear_history(attacker_id)
        owner_ctx = await store.get_context("100001")
        assert [m.content for m in owner_ctx.recent_messages] == ["private note"]
    finally:
        await store.close()


async def test_lifecycle_guards_uninitialized_and_double_close(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "life.db"))

    with pytest.raises(RuntimeError, match="not initialized"):
        await store.get_context("100001")

    await store.initialize()
    await store.close()
    await store.close()  # idempotent

    with pytest.raises(ValueError, match="db_path"):
        SQLiteMemoryStore(db_path="   ")
