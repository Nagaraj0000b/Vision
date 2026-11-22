from pathlib import Path
from typing import Literal

import pytest
from pydantic import SecretStr, ValidationError

from src.adapters.brains.gemini_decision_adapter import GeminiDecisionAdapter
from src.adapters.brains.gemini_embedder import GeminiEmbedder
from src.adapters.brains.mock_decision_adapter import MockDecisionAdapter
from src.adapters.brains.mock_embedder import MockEmbedder
from src.adapters.storage.in_memory_fact_store import InMemoryFactStore
from src.adapters.storage.sqlite_fact_store import SQLiteFactStore
from src.bootstrap.container import (
    build_decision_engine,
    build_embedder,
    build_fact_memory_service,
    build_fact_store,
)
from src.bootstrap.settings import Secrets
from src.core.fact_memory import FactMemoryService
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
    LongTermMemoryConfig,
)


def _make_config(
    *,
    embedder: Literal["gemini", "mock"] = "mock",
    decision_engine: Literal["gemini", "mock"] = "mock",
    backend: Literal["sqlite", "memory"] = "memory",
    db_path: str = "data/vision.db",
) -> AppConfig:
    return AppConfig(
        app=AppMetadataConfig(name="vision", log_level="INFO"),
        brains=BrainsConfig(
            active="mock",
            fallback=None,
            providers={"mock": BrainProviderConfig(model="mock-echo")},
        ),
        channel=ChannelConfig(active="telegram"),
        long_term_memory=LongTermMemoryConfig(
            enabled=True,
            backend=backend,
            db_path=db_path,
            embedder=embedder,
            decision_engine=decision_engine,
            embedding_dims=16,
        ),
    )


def _make_secrets(gemini_api_key: str | None = None) -> Secrets:
    return Secrets(
        _env_file=None,
        telegram_bot_token=SecretStr("123456789:AAFakeTestBotToken0123456789abcdefg"),
        owner_telegram_id="100001",
        gemini_api_key=SecretStr(gemini_api_key) if gemini_api_key else None,
    )


def test_solid_swap_embedder_and_decision_engine_via_config_only() -> None:
    secrets = _make_secrets(gemini_api_key="AIzaSyFakeTestKey0123456789abcdefghijk")

    mock_emb = build_embedder(_make_config(embedder="mock"), _make_secrets())
    gemini_emb = build_embedder(_make_config(embedder="gemini"), secrets)
    assert isinstance(mock_emb, MockEmbedder)
    assert isinstance(gemini_emb, GeminiEmbedder)

    mock_dec = build_decision_engine(_make_config(decision_engine="mock"), _make_secrets())
    gemini_dec = build_decision_engine(_make_config(decision_engine="gemini"), secrets)
    assert isinstance(mock_dec, MockDecisionAdapter)
    assert isinstance(gemini_dec, GeminiDecisionAdapter)

    svc_mock = build_fact_memory_service(_make_config(), _make_secrets())
    svc_gemini = build_fact_memory_service(
        _make_config(embedder="gemini", decision_engine="gemini"),
        secrets,
    )
    assert type(svc_mock) is FactMemoryService
    assert type(svc_gemini) is FactMemoryService


def test_solid_swap_fact_store_backend_via_config_only(tmp_path: Path) -> None:
    sqlite_store = build_fact_store(
        _make_config(backend="sqlite", db_path=str(tmp_path / "ltm.db"))
    )
    mem_store = build_fact_store(_make_config(backend="memory"))
    assert isinstance(sqlite_store, SQLiteFactStore)
    assert isinstance(mem_store, InMemoryFactStore)


def test_gemini_long_term_adapters_fail_fast_without_api_key() -> None:
    secrets = _make_secrets(gemini_api_key=None)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_embedder(_make_config(embedder="gemini"), secrets)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_decision_engine(_make_config(decision_engine="gemini"), secrets)


def test_long_term_memory_config_validation() -> None:
    with pytest.raises(ValidationError):
        LongTermMemoryConfig(db_path="   ")
    with pytest.raises(ValidationError):
        LongTermMemoryConfig(decision_threshold=1.5)
    with pytest.raises(ValidationError):
        LongTermMemoryConfig(top_k=0)
