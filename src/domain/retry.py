from datetime import datetime
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _require_tz_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")
    return value


class RetryJob(BaseModel):
    """Immutable queued message turn awaiting retry after a transient brain error."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    user_text: str = Field(min_length=1)
    status_message_id: str | None = None
    attempt_count: int = Field(default=0, ge=0)
    max_attempts: int = Field(ge=1)
    next_retry_at: datetime
    expires_at: datetime
    created_at: datetime
    last_error: str | None = None

    @field_validator("next_retry_at")
    @classmethod
    def _validate_next_retry_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "next_retry_at")

    @field_validator("expires_at")
    @classmethod
    def _validate_expires_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "expires_at")

    @field_validator("created_at")
    @classmethod
    def _validate_created_tz(cls, value: datetime) -> datetime:
        return _require_tz_aware(value, "created_at")

    @model_validator(mode="after")
    def _validate_expiry_window(self) -> Self:
        if self.expires_at <= self.created_at:
            raise ValueError("expires_at must be strictly after created_at")
        return self
