from typing import Protocol

from src.domain.persona import AgentPersona, UserPreferences, UserPreferencesUpdate


class IPersonaLoader(Protocol):
    """Port for loading Vision's modular ``AgentPersona`` documents."""

    def load(self) -> AgentPersona:
        """Load and return the current ``AgentPersona`` (supporting safe fallbacks)."""
        ...


class IUserPrefsStore(Protocol):
    """Multi-tenant async storage port for per-user preferences scoped by ``user_id``."""

    async def initialize(self) -> None:
        """Initialize the backing store and ensure required schema exists."""
        ...

    async def get_prefs(self, user_id: str) -> UserPreferences:
        """Return saved preferences for ``user_id``, or defaults if none are stored."""
        ...

    async def update_prefs(
        self,
        user_id: str,
        update: UserPreferencesUpdate,
    ) -> UserPreferences:
        """Apply a typed partial ``update`` for ``user_id`` and return the updated preferences."""
        ...

    async def reset_prefs(self, user_id: str) -> None:
        """Delete saved preferences for ``user_id``, reverting to defaults."""
        ...

    async def close(self) -> None:
        """Release any open storage connections or resources."""
        ...
