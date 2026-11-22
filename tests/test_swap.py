import ast
from pathlib import Path

import pytest
from pydantic import SecretStr

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.bootstrap.container import build_brain, build_orchestrator
from src.bootstrap.settings import Secrets
from src.domain.config import (
    AppConfig,
    AppMetadataConfig,
    BrainProviderConfig,
    BrainsConfig,
    ChannelConfig,
)
from src.domain.messages import IncomingMessage

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_VENDOR_MODULES = frozenset(
    {
        "aiogram",
        "google",
        "openai",
        "groq",
        "anthropic",
        "httpx",
        "sqlite3",
        "aiosqlite",
        "playwright",
        "yaml",
        "pydantic_settings",
    }
)


def _make_config(active_brain: str) -> AppConfig:
    return AppConfig(
        app=AppMetadataConfig(name="vision", log_level="INFO"),
        brains=BrainsConfig(
            active=active_brain,
            fallback=None,
            providers={
                "gemini": BrainProviderConfig(
                    model="gemini-3.5-flash-lite",
                    api_key_env="GEMINI_API_KEY",
                ),
                "mock": BrainProviderConfig(model="mock-echo"),
            },
        ),
        channel=ChannelConfig(active="telegram"),
    )


def _make_secrets(gemini_api_key: str | None = None) -> Secrets:
    return Secrets(
        _env_file=None,
        telegram_bot_token=SecretStr("123456789:AAFakeTestBotToken0123456789abcdefg"),
        owner_telegram_id="100001",
        gemini_api_key=SecretStr(gemini_api_key) if gemini_api_key else None,
    )


def test_build_brain_swaps_between_mock_and_gemini_by_config() -> None:
    mock_brain = build_brain(_make_config("mock"), _make_secrets(gemini_api_key=None))
    assert isinstance(mock_brain, MockBrainAdapter)
    assert mock_brain.provider == "mock"
    assert mock_brain.model_id == "mock-echo"

    gemini_brain = build_brain(
        _make_config("gemini"),
        _make_secrets(gemini_api_key="AIzaSyFakeTestKey0123456789abcdefghijk"),
    )
    assert isinstance(gemini_brain, GeminiBrainAdapter)
    assert gemini_brain.provider == "gemini"
    assert gemini_brain.model_id == "gemini-3.5-flash-lite"


async def test_same_orchestrator_serves_swapped_brains_via_config_only() -> None:
    secrets = _make_secrets(gemini_api_key="AIzaSyFakeTestKey0123456789abcdefghijk")

    mock_orch = build_orchestrator(_make_config("mock"), secrets)
    gemini_orch = build_orchestrator(_make_config("gemini"), secrets)
    assert type(mock_orch) is type(gemini_orch)

    model_cmd = IncomingMessage(user_id="100001", chat_id="chat-1", text="/model")
    mock_reply = await mock_orch.handle(model_cmd)
    gemini_reply = await gemini_orch.handle(model_cmd)

    assert mock_reply is not None
    assert gemini_reply is not None
    assert mock_reply.text == "🧠 mock · mock-echo"
    assert gemini_reply.text == "🧠 gemini · gemini-3.5-flash-lite"


def test_build_brain_fails_fast_on_missing_key_or_unknown_provider() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        build_brain(_make_config("gemini"), _make_secrets(gemini_api_key=None))

    unknown_config = AppConfig(
        app=AppMetadataConfig(name="vision", log_level="INFO"),
        brains=BrainsConfig(
            active="unknown",
            fallback=None,
            providers={"unknown": BrainProviderConfig(model="x")},
        ),
        channel=ChannelConfig(active="telegram"),
    )
    with pytest.raises(ValueError, match="Unsupported brain provider"):
        build_brain(unknown_config, _make_secrets())


def _extract_top_level_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    return imports


def test_core_domain_interfaces_have_no_vendor_imports() -> None:
    layers = [
        (REPO_ROOT / "src" / "domain", FORBIDDEN_VENDOR_MODULES),
        (REPO_ROOT / "src" / "interfaces", FORBIDDEN_VENDOR_MODULES | {"pydantic"}),
        (REPO_ROOT / "src" / "core", FORBIDDEN_VENDOR_MODULES | {"pydantic"}),
    ]

    for layer_dir, forbidden in layers:
        for py_file in layer_dir.rglob("*.py"):
            imported = _extract_top_level_imports(py_file)
            violations = imported & forbidden
            assert not violations, f"{py_file} imports forbidden modules: {sorted(violations)}"
