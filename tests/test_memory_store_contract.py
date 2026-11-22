from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from src.adapters.storage.in_memory_store import InMemoryStore
from src.adapters.storage.sqlite_memory_store import SQLiteMemoryStore
from src.domain.memory import ChatMessage
from src.interfaces.memory import IMemoryStore

_BASE_TIME = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


def _msg(role: str, content: str, offset_sec: int = 0) -> ChatMessage:
    assert role in ("user", "assistant")
    return ChatMessage(
        role=role,
        content=content,
        created_at=_BASE_TIME + timedelta(seconds=offset_sec),
    )


@pytest.fixture(params=["memory", "sqlite"])
async def store(request: pytest.FixtureRequest, tmp_path: Path) -> AsyncIterator[IMemoryStore]:
    backend = str(request.param)
    mem_store: IMemoryStore = (
        InMemoryStore()
        if backend == "memory"
        else SQLiteMemoryStore(db_path=str(tmp_path / "contract.db"))
    )
    await mem_store.initialize()
    try:
        yield mem_store
    finally:
        await mem_store.close()


async def test_append_and_get_context_chronological_and_limited(store: IMemoryStore) -> None:
    msgs = tuple(
        _msg("user" if i % 2 == 0 else "assistant", f"m{i}", offset_sec=i) for i in range(5)
    )
    await store.append_messages("user-a", msgs)

    full = await store.get_context("user-a")
    assert full.summary is None
    assert [m.content for m in full.recent_messages] == ["m0", "m1", "m2", "m3", "m4"]

    window = await store.get_context("user-a", limit=2)
    assert [m.content for m in window.recent_messages] == ["m3", "m4"]

    zero = await store.get_context("user-a", limit=0)
    assert zero.recent_messages == ()


async def test_unknown_user_returns_empty_context(store: IMemoryStore) -> None:
    ctx = await store.get_context("nobody")
    assert ctx.summary is None
    assert ctx.recent_messages == ()


async def test_multi_tenant_isolation_across_all_operations(store: IMemoryStore) -> None:
    await store.append_messages(
        "user-a",
        (_msg("user", "A secret 1", 1), _msg("assistant", "A reply 1", 2)),
    )
    await store.append_messages(
        "user-b",
        (_msg("user", "B secret 1", 3), _msg("assistant", "B reply 1", 4)),
    )

    await store.save_summary_and_prune("user-a", "Summary A", prune_count=1)
    await store.save_summary_and_prune("user-b", "Summary B", prune_count=0)

    ctx_a = await store.get_context("user-a")
    ctx_b = await store.get_context("user-b")
    assert ctx_a.summary == "Summary A"
    assert [m.content for m in ctx_a.recent_messages] == ["A reply 1"]
    assert ctx_b.summary == "Summary B"
    assert [m.content for m in ctx_b.recent_messages] == ["B secret 1", "B reply 1"]

    await store.clear_history("user-a")
    assert (await store.get_context("user-a")).summary is None
    assert (await store.get_context("user-a")).recent_messages == ()

    ctx_b_after = await store.get_context("user-b")
    assert ctx_b_after.summary == "Summary B"
    assert [m.content for m in ctx_b_after.recent_messages] == ["B secret 1", "B reply 1"]


async def test_save_summary_and_prune_edges(store: IMemoryStore) -> None:
    msgs = tuple(_msg("user", f"m{i}", i) for i in range(4))
    await store.append_messages("user-a", msgs)

    await store.save_summary_and_prune("user-a", "First summary", prune_count=2)
    ctx1 = await store.get_context("user-a")
    assert ctx1.summary == "First summary"
    assert [m.content for m in ctx1.recent_messages] == ["m2", "m3"]

    await store.save_summary_and_prune("user-a", "Updated summary", prune_count=10)
    ctx2 = await store.get_context("user-a")
    assert ctx2.summary == "Updated summary"
    assert ctx2.recent_messages == ()

    with pytest.raises(ValueError, match="prune_count"):
        await store.save_summary_and_prune("user-a", "Bad", prune_count=-1)
    with pytest.raises(ValueError, match="summary"):
        await store.save_summary_and_prune("user-a", "   ", prune_count=0)


@pytest.mark.parametrize("bad_user", ["", "   "])
async def test_empty_user_id_rejected_on_every_method(
    store: IMemoryStore,
    bad_user: str,
) -> None:
    sample = (_msg("user", "hi"),)
    with pytest.raises(ValueError, match="user_id"):
        await store.append_messages(bad_user, sample)
    with pytest.raises(ValueError, match="user_id"):
        await store.get_context(bad_user)
    with pytest.raises(ValueError, match="user_id"):
        await store.save_summary_and_prune(bad_user, "sum", prune_count=0)
    with pytest.raises(ValueError, match="user_id"):
        await store.clear_history(bad_user)


async def test_negative_limit_and_empty_append_edges(store: IMemoryStore) -> None:
    await store.append_messages("user-a", ())
    assert (await store.get_context("user-a")).recent_messages == ()

    with pytest.raises(ValueError, match="limit"):
        await store.get_context("user-a", limit=-1)
