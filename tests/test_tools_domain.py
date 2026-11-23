from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from src.bootstrap.config_loader import load_app_config
from src.bootstrap.settings import Secrets
from src.core.redaction import REDACTED, RedactingLogFilter
from src.domain.brain import BrainResponse
from src.domain.config import ToolsConfig
from src.domain.memory import ChatMessage
from src.domain.tools import RiskTier, SearchHit, ToolCall, ToolDefinition, ToolResult

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_yaml_loads_tools_defaults() -> None:
    config = load_app_config(REPO_ROOT / "config.yaml")

    assert config.tools.enabled is True
    assert config.tools.max_steps == 5
    assert config.tools.tool_timeout_seconds == 15.0
    assert config.tools.max_tool_output_chars == 8000
    assert config.tools.web_search_backend == "tavily"
    assert config.tools.web_search_max_results == 5


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_steps": 0},
        {"max_steps": 21},
        {"tool_timeout_seconds": 0},
        {"max_tool_output_chars": 100},
        {"web_search_backend": "bing"},
        {"web_search_max_results": 0},
    ],
)
def test_tools_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ToolsConfig.model_validate(kwargs)


def test_tool_dtos_are_frozen_and_validated() -> None:
    tool_def = ToolDefinition(
        name="web_search",
        description="Search the live web",
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        risk_tier=RiskTier.READ_ONLY,
    )
    call = ToolCall(
        call_id="call_1",
        name="web_search",
        arguments={"query": "python 3.12"},
        provider_metadata=(("thought_signature_b64", "c2ln"),),
    )
    result = ToolResult(call_id="call_1", name="web_search", content="1. Python", is_error=False)
    hit = SearchHit(title="Python", url="https://python.org", snippet="Official site")

    assert tool_def.risk_tier == RiskTier.READ_ONLY
    assert call.provider_metadata == (("thought_signature_b64", "c2ln"),)
    assert result.is_error is False
    assert hit.title == "Python"

    with pytest.raises(ValidationError):
        tool_def.name = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        ToolDefinition(name="bad", description="bad", parameters_schema={"type": "array"})
    with pytest.raises(ValidationError):
        ToolCall(call_id=" ", name="web_search")
    with pytest.raises(ValidationError):
        ToolResult(call_id="c1", name="web_search", content="")


def test_brain_response_and_chat_message_support_tool_turns() -> None:
    now = datetime(2026, 11, 23, 6, 0, tzinfo=UTC)
    call = ToolCall(call_id="c1", name="web_search", arguments={"query": "news"})
    result = ToolResult(call_id="c1", name="web_search", content="Headline", is_error=False)

    resp = BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(call,))
    assert resp.tool_calls == (call,)

    with pytest.raises(ValidationError):
        BrainResponse(text="   ", provider="mock", model_id="m1")

    assistant_turn = ChatMessage(role="assistant", content="", tool_calls=(call,), created_at=now)
    tool_turn = ChatMessage(role="tool", content="", tool_results=(result,), created_at=now)
    assert assistant_turn.tool_calls == (call,)
    assert tool_turn.tool_results == (result,)


def test_tavily_api_key_redaction_and_secrets_registration() -> None:
    fake_tavily_key = "tvly-dev-abcdefghijklmnopqrstuvwxyz1234"
    secrets = Secrets(
        _env_file=None,
        telegram_bot_token=SecretStr("12345678:ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"),
        owner_telegram_id="42",
        tavily_api_key=SecretStr(fake_tavily_key),
    )
    assert fake_tavily_key in secrets.secret_values()

    log_filter = RedactingLogFilter()
    assert log_filter.redact(f"Error calling Tavily with {fake_tavily_key}") == (
        f"Error calling Tavily with {REDACTED}"
    )
