from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ChatRole = Literal["user", "assistant"]


class ChatMessage(BaseModel):
    """Single immutable conversation turn stored for a user."""

    model_config = ConfigDict(frozen=True)

    role: ChatRole
    content: str = Field(min_length=1)
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def _validate_tz_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware")
        return value


class ConversationContext(BaseModel):
    """Rolling summary and recent chronological messages for a user."""

    model_config = ConfigDict(frozen=True)

    summary: str | None = None
    recent_messages: tuple[ChatMessage, ...] = ()
