from typing import Self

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


class AppConfig(BaseModel):
    """Top-level validated application configuration loaded from ``config.yaml``."""

    model_config = ConfigDict(frozen=True)

    app: AppMetadataConfig
    brains: BrainsConfig
    channel: ChannelConfig
