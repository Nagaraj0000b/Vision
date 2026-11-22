from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ChatRole = Literal["user", "assistant"]
FactSource = Literal["vector", "keyword", "hybrid"]


def _require_tz_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("created_at must be timezone-aware")
    return value


class ChatMessage(BaseModel):
    """Single immutable conversation turn stored for a user."""

    model_config = ConfigDict(frozen=True)

    role: ChatRole
    content: str = Field(min_length=1)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _validate_tz_aware(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class ConversationContext(BaseModel):
    """Rolling summary and recent chronological messages for a user."""

    model_config = ConfigDict(frozen=True)

    summary: str | None = None
    recent_messages: tuple[ChatMessage, ...] = ()


class MemoryFact(BaseModel):
    """Single immutable long-term personal fact stored for a user."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    category: str = Field(default="general", min_length=1)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _validate_tz_aware(cls, value: datetime) -> datetime:
        return _require_tz_aware(value)


class FactSearchResult(BaseModel):
    """Ranked long-term fact match returned from hybrid memory search."""

    model_config = ConfigDict(frozen=True)

    fact: MemoryFact
    score: float
    source: FactSource


class DecisionVerdict(BaseModel):
    """Binary decision verdict with calibrated confidence in ``[0.0, 1.0]``."""

    model_config = ConfigDict(frozen=True)

    answer: bool
    confidence: float = Field(ge=0.0, le=1.0)
