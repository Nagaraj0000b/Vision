from enum import IntEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RiskTier(IntEnum):
    """Safety classification for every registered agent tool."""

    READ_ONLY = 0
    SAFE_WRITE = 1
    REQUIRES_APPROVAL = 2


class ToolDefinition(BaseModel):
    """Provider-agnostic schema and safety metadata for an executable tool."""

    model_config = ConfigDict(frozen=True)

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    risk_tier: RiskTier = RiskTier.READ_ONLY

    @field_validator("name", "description")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned

    @field_validator("parameters_schema")
    @classmethod
    def _validate_schema_object(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("parameters_schema must have 'type': 'object'")
        return value


class ToolCall(BaseModel):
    """Single immutable tool invocation requested by an ``IChatBrain``."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    provider_metadata: tuple[tuple[str, str], ...] = ()

    @field_validator("call_id", "name")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class ToolResult(BaseModel):
    """Normalized immutable result returned by ``IToolRegistry.execute_tool``."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    content: str = Field(min_length=1)
    is_error: bool = False

    @field_validator("call_id", "name")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned


class SearchHit(BaseModel):
    """Single web search result returned by an ``ISearchProvider``."""

    model_config = ConfigDict(frozen=True)

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    snippet: str = ""

    @field_validator("title", "url")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be blank")
        return cleaned
