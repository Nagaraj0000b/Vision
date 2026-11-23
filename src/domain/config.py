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


class LongTermMemoryConfig(BaseModel):
    """Long-term personal fact memory and hybrid vector search configuration."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    backend: Literal["sqlite", "memory"] = "sqlite"
    db_path: str = Field(default="data/vision.db", min_length=1)
    embedder: Literal["gemini", "mock"] = "gemini"
    decision_engine: Literal["gemini", "mock"] = "gemini"
    embedding_model: str = Field(default="gemini-embedding-2", min_length=1)
    embedding_dims: int = Field(default=768, ge=8, le=3072)
    decision_model: str = Field(default="gemini-decision-1", min_length=1)
    decision_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=20)
    dedup_distance_threshold: float = Field(default=0.15, ge=0.0, le=2.0)

    @field_validator("db_path")
    @classmethod
    def _validate_db_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("db_path must not be blank")
        return cleaned


class RetryQueueConfig(BaseModel):
    """Bounded async retry queue configuration for transient brain errors."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    backend: Literal["sqlite", "memory"] = "sqlite"
    db_path: str = Field(default="data/vision.db", min_length=1)
    max_attempts: int = Field(default=3, ge=1)
    backoff_seconds: tuple[int, ...] = (10, 30, 90)
    max_age_seconds: int = Field(default=300, ge=1)
    poll_interval_seconds: float = Field(default=2.0, gt=0.0)
    max_pending_per_user: int = Field(default=3, ge=1)

    @field_validator("db_path")
    @classmethod
    def _validate_db_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("db_path must not be blank")
        return cleaned

    @field_validator("backoff_seconds")
    @classmethod
    def _validate_backoff_positive(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value or any(delay <= 0 for delay in value):
            raise ValueError("backoff_seconds must contain only positive integers")
        return value

    @model_validator(mode="after")
    def _validate_retry_schedule(self) -> Self:
        if len(self.backoff_seconds) != self.max_attempts:
            raise ValueError(
                f"len(backoff_seconds) ({len(self.backoff_seconds)}) "
                f"must equal max_attempts ({self.max_attempts})"
            )
        if sum(self.backoff_seconds) > self.max_age_seconds:
            raise ValueError(
                f"sum(backoff_seconds) ({sum(self.backoff_seconds)}s) "
                f"must not exceed max_age_seconds ({self.max_age_seconds}s)"
            )
        return self


class DebounceConfig(BaseModel):
    """Per-user inbound message burst debouncing and coalescing configuration."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    debounce_seconds: float = Field(default=1.5, gt=0.0)
    max_wait_seconds: float = Field(default=6.0, gt=0.0)
    max_buffered_messages: int = Field(default=10, ge=1)

    @model_validator(mode="after")
    def _validate_wait_bounds(self) -> Self:
        if self.max_wait_seconds < self.debounce_seconds:
            raise ValueError(
                f"max_wait_seconds ({self.max_wait_seconds}s) must be >= "
                f"debounce_seconds ({self.debounce_seconds}s)"
            )
        return self


class ToolsConfig(BaseModel):
    """Agentic tool-calling loop, MCP host, and web search configuration."""

    model_config = ConfigDict(frozen=True)

    enabled: bool = True
    max_steps: int = Field(default=5, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=15.0, gt=0.0)
    max_tool_output_chars: int = Field(default=8000, ge=256)
    web_search_backend: Literal["tavily", "mock"] = "tavily"
    web_search_max_results: int = Field(default=5, ge=1, le=20)


class PersonaConfig(BaseModel):
    """Modular agent persona directory and per-user preferences store configuration."""

    model_config = ConfigDict(frozen=True)

    persona_dir: str = Field(default="persona", min_length=1)
    prefs_backend: Literal["sqlite", "memory"] = "sqlite"
    db_path: str = Field(default="data/vision.db", min_length=1)

    @field_validator("persona_dir", "db_path")
    @classmethod
    def _validate_non_blank_path(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("path must not be blank")
        return cleaned


class AppConfig(BaseModel):
    """Top-level validated application configuration loaded from ``config.yaml``."""

    model_config = ConfigDict(frozen=True)

    app: AppMetadataConfig
    brains: BrainsConfig
    channel: ChannelConfig
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    long_term_memory: LongTermMemoryConfig = Field(default_factory=LongTermMemoryConfig)
    retry_queue: RetryQueueConfig = Field(default_factory=RetryQueueConfig)
    debounce: DebounceConfig = Field(default_factory=DebounceConfig)
    tools: ToolsConfig = Field(default_factory=ToolsConfig)
    persona: PersonaConfig = Field(default_factory=PersonaConfig)
