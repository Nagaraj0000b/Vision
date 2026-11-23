from collections.abc import Callable

from src.adapters.storage.file_persona_loader import FilePersonaLoader
from src.adapters.storage.in_memory_user_prefs_store import InMemoryUserPrefsStore
from src.adapters.storage.sqlite_user_prefs_store import SQLiteUserPrefsStore
from src.core.prompt_composer import PromptComposer
from src.domain.config import AppConfig, PersonaConfig
from src.interfaces.persona import IPersonaLoader, IUserPrefsStore

PrefsStoreFactory = Callable[[PersonaConfig], IUserPrefsStore]


def _build_sqlite_prefs_store(cfg: PersonaConfig) -> IUserPrefsStore:
    return SQLiteUserPrefsStore(db_path=cfg.db_path)


def _build_in_memory_prefs_store(_cfg: PersonaConfig) -> IUserPrefsStore:
    return InMemoryUserPrefsStore()


_PREFS_STORE_FACTORIES: dict[str, PrefsStoreFactory] = {
    "sqlite": _build_sqlite_prefs_store,
    "memory": _build_in_memory_prefs_store,
}


def build_persona_loader(config: AppConfig) -> IPersonaLoader:
    """Instantiate the file-backed ``IPersonaLoader`` from ``config``."""
    return FilePersonaLoader(persona_dir=config.persona.persona_dir)


def build_user_prefs_store(config: AppConfig) -> IUserPrefsStore:
    """Instantiate the configured ``IUserPrefsStore`` backend from ``config``."""
    backend = config.persona.prefs_backend
    factory = _PREFS_STORE_FACTORIES.get(backend)
    if factory is None:
        raise ValueError(f"Unsupported prefs backend: {backend!r}")
    return factory(config.persona)


def build_prompt_composer(
    config: AppConfig,
    persona_loader: IPersonaLoader | None = None,
    prefs_store: IUserPrefsStore | None = None,
) -> PromptComposer:
    """Wire ``IPersonaLoader`` and ``IUserPrefsStore`` into ``PromptComposer``."""
    active_loader = persona_loader if persona_loader is not None else build_persona_loader(config)
    active_store = prefs_store if prefs_store is not None else build_user_prefs_store(config)
    return PromptComposer(persona_loader=active_loader, prefs_store=active_store)
