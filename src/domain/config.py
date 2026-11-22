from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class AppMetadataConfig(BaseModel):
    """Application metadata and logging configuration."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    log_level: str = "INFO"

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in _VALID_LOG_LEVELS:
            raise ValueError(f"Unsupported log_level: {value!r}")
        return normalized


class BrainProviderConfig(BaseModel):
    """Configuration for a single LLM brain provider."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(min_length=1)
    api_key_env: str | None = None


class BrainsConfig(BaseModel):
    """Brain selection and provider registry configuration."""

    model_config = ConfigDict(frozen=True)

    active: str = Field(min_length=1)
    fallback: str | None = None
    providers: dict[str, BrainProviderConfig]

    @model_validator(mode="after")
    def _validate_provider_refs(self) -> Self:
        if self.active not in self.providers:
            raise ValueError(f"Active brain {self.active!r} not found in providers")
        if self.fallback is not None:
            if self.fallback not in self.providers:
                raise ValueError(f"Fallback brain {self.fallback!r} not found in providers")
            if self.fallback == self.active:
                raise ValueError("Fallback brain must differ from active brain")
        return self


class ChannelConfig(BaseModel):
    """Messaging channel selection configuration."""

    model_config = ConfigDict(frozen=True)

    active: str = Field(min_length=1)


class MemoryConfig(BaseModel):
    """Short-term chat memory and rolling summarization configuration."""

    model_config = ConfigDict(frozen=True)

    backend: Literal["sqlite", "memory"] = "sqlite"
    db_path: str = Field(default="data/vision.db", min_length=1)
    max_recent_messages: int = Field(default=20, ge=1)
    summarize_after_messages: int = Field(default=20, ge=2)
    keep_recent_messages: int = Field(default=8, ge=1)

    @field_validator("db_path")
    @classmethod
    def _validate_db_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("db_path must not be blank")
        return cleaned

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Self:
        if not (
            0
            < self.keep_recent_messages
            < self.summarize_after_messages
            <= self.max_recent_messages
        ):
            raise ValueError(
                "Memory thresholds must satisfy "
                "0 < keep_recent_messages < summarize_after_messages <= max_recent_messages"
            )
        return self


class AppConfig(BaseModel):
    """Top-level validated application configuration loaded from ``config.yaml``."""

    model_config = ConfigDict(frozen=True)

    app: AppMetadataConfig
    brains: BrainsConfig
    channel: ChannelConfig
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
