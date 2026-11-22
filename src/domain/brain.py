from pydantic import BaseModel, ConfigDict, Field


class BrainResponse(BaseModel):
    """Normalized response produced by an ``IChatBrain`` provider."""

    model_config = ConfigDict(frozen=True)

    text: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
