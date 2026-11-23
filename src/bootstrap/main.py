import asyncio
import contextlib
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
from src.bootstrap.persona_container import (
    build_persona_loader,
    build_prompt_composer,
    build_user_prefs_store,
)
from src.bootstrap.retry_container import (
    build_message_debouncer,
    build_retry_store,
    build_retry_worker,
)
from src.bootstrap.settings import Secrets
from src.bootstrap.tools_container import build_agent_loop, build_tool_registry
from src.core.fact_memory import FactMemoryService
from src.core.message_debouncer import MessageDebouncer
from src.interfaces.memory import IFactStore
from src.interfaces.persona import IUserPrefsStore
from src.interfaces.retry_queue import IRetryQueueStore
from src.interfaces.tools import IToolRegistry

logger = logging.getLogger(__name__)


async def run_app(config_path: Path = DEFAULT_CONFIG_PATH) -> None:
    """Load config/secrets, initialize stores & retry worker, and run channel until stopped."""
    config = load_app_config(config_path)
    secrets = Secrets()
    configure_logging(level=config.app.log_level, secret_values=secrets.secret_values())

    brain = build_brain(config, secrets)
    memory = build_memory_store(config)
    fact_store: IFactStore | None = None
    fact_memory: FactMemoryService | None = None
    prefs_store: IUserPrefsStore | None = None
    retry_store: IRetryQueueStore | None = None
    tool_registry: IToolRegistry | None = None
    debouncer: MessageDebouncer | None = None
    worker_task: asyncio.Task[None] | None = None

    await memory.initialize()
    try:
        prefs_store = build_user_prefs_store(config)
        await prefs_store.initialize()
        persona_loader = build_persona_loader(config)
        prompt_composer = build_prompt_composer(
            config,
            persona_loader=persona_loader,
            prefs_store=prefs_store,
        )

        if config.long_term_memory.enabled:
            fact_store = build_fact_store(config)
            await fact_store.initialize()
            fact_memory = build_fact_memory_service(
                config,
                secrets,
                brain=brain,
                fact_store=fact_store,
            )

        if config.retry_queue.enabled:
            retry_store = build_retry_store(config)
            await retry_store.initialize()

        if config.tools.enabled:
            tool_registry = build_tool_registry(config, secrets)
            if tool_registry is not None:
                await tool_registry.initialize()

        agent_loop = build_agent_loop(config, brain=brain, tool_registry=tool_registry)
        channel = build_channel(config, secrets)
        orchestrator = build_orchestrator(
            config,
            secrets,
            brain=brain,
            memory=memory,
            fact_memory=fact_memory,
            retry_store=retry_store,
            channel=channel,
            agent_loop=agent_loop,
            prompt_composer=prompt_composer,
        )

        debouncer = build_message_debouncer(
            config,
            secrets,
            orchestrator=orchestrator,
            channel=channel,
        )

        if retry_store is not None:
            worker = build_retry_worker(
                config,
                retry_store,
                channel,
                orchestrator,
                user_lock=debouncer.get_lock,
            )
            worker_task = asyncio.create_task(worker.run(), name="retry-worker")

        logger.info(
            "Starting %s (brain=%s, model=%s, channel=%s, memory=%s, "
            "long_term_memory=%s, prefs=%s, retry_queue=%s, debounce=%s, tools=%s)",
            config.app.name,
            brain.provider,
            brain.model_id,
            config.channel.active,
            config.memory.backend,
            config.long_term_memory.backend if config.long_term_memory.enabled else "disabled",
            config.persona.prefs_backend,
            config.retry_queue.backend if config.retry_queue.enabled else "disabled",
            f"{config.debounce.debounce_seconds}s" if config.debounce.enabled else "disabled",
            len(tool_registry.list_tools()) if tool_registry is not None else 0,
        )
        await channel.run(debouncer.handle)
    finally:
        if debouncer is not None:
            await debouncer.close()
        if worker_task is not None:
            worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker_task
        if tool_registry is not None:
            await tool_registry.close()
        if retry_store is not None:
            await retry_store.close()
        if fact_store is not None:
            await fact_store.close()
        if prefs_store is not None:
            await prefs_store.close()
        await memory.close()


def main() -> None:
    """CLI entrypoint for ``python -m src.bootstrap.main``."""
    try:
        asyncio.run(run_app())
    except KeyboardInterrupt:
        logger.info("Vision bot stopped.")


if __name__ == "__main__":
    main()
