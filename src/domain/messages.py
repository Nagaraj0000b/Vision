from pydantic import BaseModel, ConfigDict, Field


class IncomingMessage(BaseModel):
    """Normalized inbound message received from a messaging channel."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class OutgoingMessage(BaseModel):
    """Normalized outbound message returned by the agent orchestrator."""

    model_config = ConfigDict(frozen=True)

    user_id: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
