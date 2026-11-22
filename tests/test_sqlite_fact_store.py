from pathlib import Path

import pytest

from src.adapters.brains.mock_embedder import MockEmbedder
from src.adapters.storage.sqlite_fact_store import SQLiteFactStore


async def test_sqlite_fact_store_hybrid_search_semantic_and_keyword(tmp_path: Path) -> None:
    store = SQLiteFactStore(db_path=str(tmp_path / "facts.db"), embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)
    await store.initialize()
    try:
        v1 = await embedder.embed_document("User prefers dark roast Ethiopian coffee")
        v2 = await embedder.embed_document("User works as a backend engineer in Seattle")
        v3 = await embedder.embed_document("User runs 5k every Tuesday morning")

        f1 = await store.add_fact("user-a", "Prefers dark roast Ethiopian coffee", "preference", v1)
        await store.add_fact("user-a", "Works as a backend engineer in Seattle", "profile", v2)
        await store.add_fact("user-a", "Runs 5k every Tuesday morning", "routine", v3)

        q_vec = await embedder.embed_query("Ethiopian coffee")
        results = await store.hybrid_search("user-a", "Ethiopian coffee", q_vec, top_k=3)

        assert len(results) == 3
        assert results[0].fact.id == f1.id
        assert results[0].source == "hybrid"
        assert results[0].score > results[1].score
    finally:
        await store.close()


async def test_sqlite_fact_store_dedup_distance_and_fts_special_chars(tmp_path: Path) -> None:
    store = SQLiteFactStore(db_path=str(tmp_path / "dedup.db"), embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)
    await store.initialize()
    try:
        assert await store.find_closest_distance("user-a", [1.0] + [0.0] * 15) is None

        vec = await embedder.embed_document("User loves Neovim and Rust")
        await store.add_fact("user-a", "Loves Neovim and Rust", "preference", vec)

        same_dist = await store.find_closest_distance("user-a", vec)
        assert same_dist is not None
        assert same_dist < 0.01

        other_vec = await embedder.embed_document("Allergic to peanuts and shellfish")
        far_dist = await store.find_closest_distance("user-a", other_vec)
        assert far_dist is not None
        assert far_dist > 0.2

        # Special FTS5 syntax characters must never raise OperationalError
        results = await store.hybrid_search(
            "user-a",
            'Neovim* "Rust": NEAR/2 OR NOT (test)?!',
            vec,
            top_k=5,
        )
        assert len(results) == 1
        assert results[0].fact.content == "Loves Neovim and Rust"
    finally:
        await store.close()


async def test_sqlite_fact_store_strict_multi_tenant_isolation(tmp_path: Path) -> None:
    store = SQLiteFactStore(db_path=str(tmp_path / "isolation.db"), embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)
    await store.initialize()
    try:
        vec_a = await embedder.embed_document("Secret project codename Apollo")
        vec_b = await embedder.embed_document("Prefers green tea in the afternoon")

        fact_a = await store.add_fact("user-a", "Secret project codename Apollo", "project", vec_a)
        fact_b = await store.add_fact("user-b", "Prefers green tea", "preference", vec_b)

        # User B's hybrid search must never return User A's fact
        b_hits = await store.hybrid_search("user-b", "Apollo", vec_a, top_k=5)
        assert all(hit.fact.user_id == "user-b" for hit in b_hits)
        assert all("Apollo" not in hit.fact.content for hit in b_hits)

        # User B cannot list, delete, or clear User A's facts
        assert [f.id for f in await store.list_facts("user-b")] == [fact_b.id]
        assert await store.delete_fact("user-b", fact_a.id) is False
        assert await store.clear_facts("user-b") == 1
        assert [f.id for f in await store.list_facts("user-a")] == [fact_a.id]
    finally:
        await store.close()


async def test_sqlite_fact_store_delete_and_clear_syncs_vec_and_fts(tmp_path: Path) -> None:
    store = SQLiteFactStore(db_path=str(tmp_path / "sync.db"), embedding_dims=8)
    embedder = MockEmbedder(dimensions=8)
    await store.initialize()
    try:
        v1 = await embedder.embed_document("Lives in Tokyo")
        v2 = await embedder.embed_document("Speaks Japanese")
        f1 = await store.add_fact("user-a", "Lives in Tokyo", "profile", v1)
        f2 = await store.add_fact("user-a", "Speaks Japanese", "profile", v2)

        assert await store.delete_fact("user-a", f1.id) is True
        assert await store.delete_fact("user-a", f1.id) is False
        assert await store.delete_fact("user-a", "not-an-int") is False

        hits = await store.hybrid_search("user-a", "Tokyo", v1, top_k=5)
        assert [h.fact.id for h in hits] == [f2.id]

        assert await store.clear_facts("user-a") == 1
        assert await store.list_facts("user-a") == ()
        assert await store.hybrid_search("user-a", "Japanese", v2, top_k=5) == ()
        assert await store.find_closest_distance("user-a", v2) is None
    finally:
        await store.close()


async def test_sqlite_fact_store_validates_inputs(tmp_path: Path) -> None:
    store = SQLiteFactStore(db_path=str(tmp_path / "val.db"), embedding_dims=4)
    await store.initialize()
    try:
        with pytest.raises(ValueError, match="user_id"):
            await store.list_facts("   ")
        with pytest.raises(ValueError, match="4-dim"):
            await store.add_fact("user-a", "hello", "general", [1.0, 0.0])
    finally:
        await store.close()
