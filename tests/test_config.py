from pathlib import Path

import pytest
from pydantic import SecretStr, ValidationError

from src.bootstrap.config_loader import load_app_config
from src.bootstrap.settings import Secrets
from src.domain.brain import BrainResponse
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
)
from src.domain.messages import IncomingMessage, OutgoingMessage

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_yaml_loads_into_app_config() -> None:
    config = load_app_config(REPO_ROOT / "config.yaml")

    assert config.app.name == "vision"
    assert config.app.log_level == "INFO"
    assert config.brains.active == "gemini"
    assert config.brains.providers["gemini"].model == "gemini-3.5-flash-lite"
    assert config.brains.providers["mock"].model == "mock-echo"
    assert config.channel.active == "telegram"


def test_app_config_rejects_unknown_active_brain() -> None:
    with pytest.raises(ValidationError):
        AppConfig(
            app=AppMetadataConfig(name="vision", log_level="INFO"),
            brains=BrainsConfig(
                active="nonexistent",
                fallback=None,
                providers={"mock": BrainProviderConfig(model="mock-echo")},
            ),
            channel=ChannelConfig(active="telegram"),
        )


def test_domain_dtos_are_frozen() -> None:
    incoming = IncomingMessage(user_id="1", chat_id="2", text="hi")
    outgoing = OutgoingMessage(user_id="1", chat_id="2", text="hello")
    brain_resp = BrainResponse(text="ok", provider="mock", model_id="mock-echo")

    with pytest.raises(ValidationError):
        incoming.text = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        outgoing.text = "changed"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        brain_resp.text = "changed"  # type: ignore[misc]


def test_app_config_rejects_invalid_log_level_and_fallback() -> None:
    with pytest.raises(ValidationError):
        AppConfig(
            app=AppMetadataConfig(name="vision", log_level="VERBOSE"),
            brains=BrainsConfig(
                active="mock",
                fallback=None,
                providers={"mock": BrainProviderConfig(model="mock-echo")},
            ),
            channel=ChannelConfig(active="telegram"),
        )

    with pytest.raises(ValidationError):
        AppConfig(
            app=AppMetadataConfig(name="vision", log_level="INFO"),
            brains=BrainsConfig(
                active="mock",
                fallback="mock",
                providers={"mock": BrainProviderConfig(model="mock-echo")},
            ),
            channel=ChannelConfig(active="telegram"),
        )


def test_secrets_validates_owner_id_and_bot_token() -> None:
    with pytest.raises(ValidationError):
        Secrets(
            _env_file=None,
            telegram_bot_token=SecretStr("123456789:AAFakeTestBotToken0123456789abcdefg"),
            owner_telegram_id="not-a-number",
        )

    with pytest.raises(ValidationError):
        Secrets(
            _env_file=None,
            telegram_bot_token=SecretStr("   "),
            owner_telegram_id="100001",
        )
