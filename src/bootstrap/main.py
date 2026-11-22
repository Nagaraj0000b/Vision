import asyncio
import logging
from pathlib import Path

from src.bootstrap.config_loader import DEFAULT_CONFIG_PATH, load_app_config
from src.bootstrap.container import (
    build_brain,
    build_channel,
    build_memory_store,
    build_orchestrator,
)
from src.bootstrap.logging_setup import configure_logging
from src.bootstrap.settings import Secrets

logger = logging.getLogger(__name__)


async def run_app(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load config/secrets, initialize memory, and run the channel until stopped."""
    config = load_app_config(config_path)
    secrets = Secrets()
    configure_logging(level=config.app.log_level, secret_values=secrets.secret_values())

    brain = build_brain(config, secrets)
    memory = build_memory_store(config)
    await memory.initialize()
    try:
        orchestrator = build_orchestrator(config, secrets, brain=brain, memory=memory)
        channel = build_channel(config, secrets)

        logger.info(
            "Starting %s (brain=%s, model=%s, channel=%s, memory=%s)",
            config.app.name,
            brain.provider,
            brain.model_id,
            config.channel.active,
            config.memory.backend,
        )
        await channel.run(orchestrator.handle)
    finally:
        await memory.close()


def main() -> None:
    """CLI entrypoint for ``python -m src.bootstrap.main``."""
    try:
        asyncio.run(run_app())
    except KeyboardInterrupt:
        logger.info("Vision bot stopped.")


if __name__ == "__main__":
    main()
