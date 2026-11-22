from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.bootstrap.config_loader import load_app_config
from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage, ConversationContext

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_yaml_loads_memory_defaults() -> None:
    config = load_app_config(REPO_ROOT / "config.yaml")

    assert config.memory.backend == "sqlite"
    assert config.memory.db_path == "data/vision.db"
    assert config.memory.max_recent_messages == 20
    assert config.memory.summarize_after_messages == 20
    assert config.memory.keep_recent_messages == 8


@pytest.mark.parametrize(
    "kwargs",
    [
        {"backend": "postgres"},
        {"db_path": "   "},
        {"keep_recent_messages": 0, "summarize_after_messages": 6, "max_recent_messages": 10},
        {"keep_recent_messages": 6, "summarize_after_messages": 6, "max_recent_messages": 10},
        {"keep_recent_messages": 8, "summarize_after_messages": 6, "max_recent_messages": 10},
        {"keep_recent_messages": 4, "summarize_after_messages": 12, "max_recent_messages": 10},
        {"max_recent_messages": 0},
    ],
)
def test_memory_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        MemoryConfig.model_validate(kwargs)


def test_memory_dtos_are_frozen_and_validated() -> None:
    now = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    msg = ChatMessage(role="user", content="hello", created_at=now)
    ctx = ConversationContext(summary="sum", recent_messages=(msg,))

    assert isinstance(ctx.recent_messages, tuple)

    with pytest.raises(ValidationError):
        msg.content = "mutated"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ctx.summary = "mutated"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        ChatMessage.model_validate({"role": "system", "content": "bad role", "created_at": now})
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="", created_at=now)
    with pytest.raises(ValidationError):
        ChatMessage(role="user", content="naive", created_at=datetime(2026, 11, 22, 12, 0))
