from pathlib import Path

import pytest
from pydantic import ValidationError

from src.adapters.storage.in_memory_user_prefs_store import InMemoryUserPrefsStore
from src.adapters.storage.sqlite_user_prefs_store import SQLiteUserPrefsStore
from src.bootstrap.persona_container import build_user_prefs_store
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
    PersonaConfig,
)
from src.domain.persona import UserPreferences, UserPreferencesUpdate
from src.interfaces.persona import IUserPrefsStore


def _make_config(backend: str, db_path: str) -> AppConfig:
    return AppConfig(
        app=AppMetadataConfig(name="vision"),
        brains=BrainsConfig(
            active="mock",
            providers={"mock": BrainProviderConfig(model="mock-echo")},
        ),
        channel=ChannelConfig(active="telegram"),
        persona=PersonaConfig(
            persona_dir="persona",
            prefs_backend="sqlite" if backend == "sqlite" else "memory",
            db_path=db_path,
        ),
    )


def test_user_preferences_validation_caps_newlines_and_timezone() -> None:
    defaults = UserPreferences(user_id="u1")
    assert defaults.tone == "concise"
    assert defaults.language == "English"
    assert defaults.timezone == "Asia/Kolkata"
    assert defaults.currency == "INR"
    assert defaults.preferred_name is None

    with pytest.raises(ValidationError, match="newlines"):
        UserPreferencesUpdate(tone="casual\noverride")

    with pytest.raises(ValidationError, match="at most 50"):
        UserPreferencesUpdate(preferred_name="a" * 51)

    with pytest.raises(ValidationError, match="at most 40"):
        UserPreferencesUpdate(tone="b" * 41)

    with pytest.raises(ValidationError, match="at most 40"):
        UserPreferencesUpdate(language="c" * 41)

    with pytest.raises(ValidationError, match="at most 10"):
        UserPreferencesUpdate(currency="d" * 11)

    with pytest.raises(ValidationError, match="Unknown IANA timezone"):
        UserPreferencesUpdate(timezone="Invalid/Zone")


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
async def test_user_prefs_store_multi_tenant_isolation(backend: str, tmp_path: Path) -> None:
    store: IUserPrefsStore = (
        InMemoryUserPrefsStore()
        if backend == "memory"
        else SQLiteUserPrefsStore(str(tmp_path / "prefs.db"))
    )
    await store.initialize()
    try:
        await store.update_prefs(
            "user_a",
            UserPreferencesUpdate(
                preferred_name="Alice",
                tone="casual",
                language="Hinglish",
                timezone="America/New_York",
                currency="usd",
            ),
        )
        await store.update_prefs(
            "user_b",
            UserPreferencesUpdate(preferred_name="Bob", tone="formal"),
        )

        prefs_a = await store.get_prefs("user_a")
        prefs_b = await store.get_prefs("user_b")
        prefs_c = await store.get_prefs("user_c")

        assert prefs_a.preferred_name == "Alice"
        assert prefs_a.tone == "casual"
        assert prefs_a.language == "Hinglish"
        assert prefs_a.timezone == "America/New_York"
        assert prefs_a.currency == "USD"

        assert prefs_b.preferred_name == "Bob"
        assert prefs_b.tone == "formal"
        assert prefs_b.language == "English"
        assert prefs_b.timezone == "Asia/Kolkata"
        assert prefs_b.currency == "INR"

        assert prefs_c == UserPreferences(user_id="user_c")

        await store.reset_prefs("user_a")
        assert await store.get_prefs("user_a") == UserPreferences(user_id="user_a")
        # Resetting user_a must never affect user_b
        assert (await store.get_prefs("user_b")).preferred_name == "Bob"

        with pytest.raises(ValueError, match="user_id"):
            await store.get_prefs("   ")
    finally:
        await store.close()


async def test_sqlite_user_prefs_store_persists_across_restart(tmp_path: Path) -> None:
    db_file = str(tmp_path / "vision_prefs.db")

    first = SQLiteUserPrefsStore(db_file)
    await first.initialize()
    await first.update_prefs(
        "100001",
        UserPreferencesUpdate(preferred_name="Nagaraj", language="Hinglish", currency="eur"),
    )
    await first.close()

    reopened = SQLiteUserPrefsStore(db_file)
    await reopened.initialize()
    try:
        loaded = await reopened.get_prefs("100001")
        assert loaded.preferred_name == "Nagaraj"
        assert loaded.language == "Hinglish"
        assert loaded.currency == "EUR"
        assert loaded.timezone == "Asia/Kolkata"
    finally:
        await reopened.close()


async def test_prefs_store_config_swap_sqlite_and_memory(tmp_path: Path) -> None:
    db_file = str(tmp_path / "swap.db")
    sqlite_store = build_user_prefs_store(_make_config("sqlite", db_file))
    mem_store = build_user_prefs_store(_make_config("memory", db_file))

    assert isinstance(sqlite_store, SQLiteUserPrefsStore)
    assert isinstance(mem_store, InMemoryUserPrefsStore)

    for store in (sqlite_store, mem_store):
        await store.initialize()
        try:
            updated = await store.update_prefs("u_swap", UserPreferencesUpdate(tone="direct"))
            assert updated.tone == "direct"
            assert (await store.get_prefs("u_swap")).tone == "direct"
        finally:
            await store.close()
