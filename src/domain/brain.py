from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.tools import ToolCall


class BrainResponse(BaseModel):
    """Normalized response produced by an ``IChatBrain`` provider."""

    model_config = ConfigDict(frozen=True)

    text: str = ""
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    tool_calls: tuple[ToolCall, ...] = ()
    provider_metadata: tuple[tuple[str, str], ...] = ()

    @model_validator(mode="after")
    def _require_text_or_tool_calls(self) -> Self:
        if not self.text.strip() and not self.tool_calls:
            raise ValueError("BrainResponse must contain non-empty text or tool_calls")
        return self
