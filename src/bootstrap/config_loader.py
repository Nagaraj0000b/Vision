from pathlib import Path

import yaml

from src.domain.config import AppConfig

DEFAULT_CONFIG_PATH = Path("config.yaml")


def load_app_config(path: Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load and validate ``config.yaml`` into an immutable ``AppConfig``."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file: {path}")
    return AppConfig.model_validate(raw)
