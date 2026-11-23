import importlib
import re
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_VAR_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")

HEXAGONAL_PACKAGES = [
    "src",
    "src.domain",
    "src.interfaces",
    "src.core",
    "src.adapters",
    "src.adapters.brains",
    "src.adapters.channels",
    "src.adapters.storage",
    "src.adapters.tools",
    "src.bootstrap",
]

REQUIRED_ENV_KEYS = {
    "TELEGRAM_BOT_TOKEN",
    "OWNER_TELEGRAM_ID",
    "GEMINI_API_KEY",
    "TAVILY_API_KEY",
}


def _load_config() -> dict[str, Any]:
    raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    return raw


def test_python_version_is_312() -> None:
    assert sys.version_info[:2] == (3, 12)


@pytest.mark.parametrize("package_name", HEXAGONAL_PACKAGES)
def test_hexagonal_packages_importable(package_name: str) -> None:
    module = importlib.import_module(package_name)
    assert module.__name__ == package_name


def test_config_brain_selection_valid() -> None:
    config = _load_config()
    brains = config["brains"]
    providers = brains["providers"]

    assert isinstance(providers, dict)
    assert "active" in brains
    assert "fallback" in brains

    active = brains["active"]
    fallback = brains["fallback"]

    assert active == "gemini"
    assert set(providers.keys()) == {"gemini", "mock"}
    assert active in providers
    assert fallback is None or (fallback in providers and fallback != active)


def test_config_contains_no_secrets() -> None:
    config = _load_config()
    providers = config["brains"]["providers"]

    assert isinstance(providers, dict)
    for name, settings in providers.items():
        assert isinstance(settings, dict), f"Provider {name} must be a mapping"
        assert "api_key" not in settings
        if name == "mock":
            assert "api_key_env" not in settings or settings["api_key_env"] is None
        else:
            api_key_env = settings.get("api_key_env")
            assert isinstance(api_key_env, str)
            assert ENV_VAR_PATTERN.match(api_key_env)


def test_env_example_has_required_empty_keys() -> None:
    lines = (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    entries: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition("=")
        assert sep == "=", f"Malformed line in .env.example: {line}"
        entries[key] = value

    assert set(entries.keys()) == REQUIRED_ENV_KEYS
    for key in REQUIRED_ENV_KEYS:
        assert entries[key] == "", f"{key} must be empty in .env.example"
