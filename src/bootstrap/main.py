import asyncio
import logging
from pathlib import Path

from src.bootstrap.config_loader import DEFAULT_CONFIG_PATH, load_app_config
from src.bootstrap.container import (
    build_brain,
    build_channel,
    build_fact_memory_service,
    build_fact_store,
    build_memory_store,
    build_orchestrator,
)
from src.bootstrap.logging_setup import configure_logging
from src.bootstrap.settings import Secrets
from src.core.fact_memory import FactMemoryService
from src.interfaces.memory import IFactStore

logger = logging.getLogger(__name__)


async def run_app(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load config/secrets, initialize memory stores, and run the channel until stopped."""
    config = load_app_config(config_path)
    secrets = Secrets()
    configure_logging(level=config.app.log_level, secret_values=secrets.secret_values())

    brain = build_brain(config, secrets)
    memory = build_memory_store(config)
    fact_store: IFactStore | None = None
    fact_memory: FactMemoryService | None = None

    await memory.initialize()
    try:
        if config.long_term_memory.enabled:
            fact_store = build_fact_store(config)
            await fact_store.initialize()
            fact_memory = build_fact_memory_service(
                config,
                secrets,
                brain=brain,
                fact_store=fact_store,
            )

        orchestrator = build_orchestrator(
            config,
            secrets,
            brain=brain,
            memory=memory,
            fact_memory=fact_memory,
        )
        channel = build_channel(config, secrets)

        logger.info(
            "Starting %s (brain=%s, model=%s, channel=%s, memory=%s, long_term_memory=%s)",
            config.app.name,
            brain.provider,
            brain.model_id,
            config.channel.active,
            config.memory.backend,
            config.long_term_memory.backend if config.long_term_memory.enabled else "disabled",
        )
        await channel.run(orchestrator.handle)
    finally:
        if fact_store is not None:
            await fact_store.close()
        await memory.close()


def main() -> None:
    """CLI entrypoint for ``python -m src.bootstrap.main``."""
    try:
        asyncio.run(run_app())
    except KeyboardInterrupt:
        logger.info("Vision bot stopped.")


if __name__ == "__main__":
    main()
