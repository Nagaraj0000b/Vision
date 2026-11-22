import asyncio
import logging
from pathlib import Path

from src.bootstrap.config_loader import DEFAULT_CONFIG_PATH, load_app_config
from src.bootstrap.container import build_brain, build_channel, build_orchestrator
from src.bootstrap.logging_setup import configure_logging
from src.bootstrap.settings import Secrets

logger = logging.getLogger(__name__)


async def run_app(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load config/secrets, configure secret-redacting logging, and start polling."""
    config = load_app_config(config_path)
    secrets = Secrets()
    configure_logging(level=config.app.log_level, secret_values=secrets.secret_values())

    brain = build_brain(config, secrets)
    orchestrator = build_orchestrator(config, secrets, brain=brain)
    channel = build_channel(config, secrets)

    logger.info(
        "Starting %s (brain=%s, model=%s, channel=%s)",
        config.app.name,
        brain.provider,
        brain.model_id,
        config.channel.active,
    )
    await channel.run(orchestrator.handle)


def main() -> None:
    """CLI entrypoint for ``python -m src.bootstrap.main``."""
    try:
        asyncio.run(run_app())
    except KeyboardInterrupt:
        logger.info("Vision bot stopped.")


if __name__ == "__main__":
    main()
