from src.domain.persona import UserPreferences, UserPreferencesUpdate


def _validate_user_id(user_id: str) -> str:
    cleaned = user_id.strip()
    if not cleaned:
        raise ValueError("user_id must not be empty")
    return cleaned


def apply_prefs_update(
    current: UserPreferences,
    update: UserPreferencesUpdate,
) -> UserPreferences:
    """Merge a validated ``UserPreferencesUpdate`` onto ``current`` preferences."""
    preferred_name = (
        None
        if update.clear_preferred_name
        else (
            update.preferred_name
            if update.preferred_name is not None
            else current.preferred_name
        )
    )
    return UserPreferences(
        user_id=current.user_id,
        preferred_name=preferred_name,
        tone=update.tone if update.tone is not None else current.tone,
        language=update.language if update.language is not None else current.language,
        timezone=update.timezone if update.timezone is not None else current.timezone,
        currency=update.currency if update.currency is not None else current.currency,
    )


class InMemoryUserPrefsStore:
    """In-memory ``IUserPrefsStore`` adapter for offline tests and config-driven swaps."""

    def __init__(self) -> None:
        """Initialize an empty per-user preference dictionary."""
        self._prefs: dict[str, UserPreferences] = {}

    async def initialize(self) -> None:
        """No-op initialization matching ``IUserPrefsStore``."""

    async def get_prefs(self, user_id: str) -> UserPreferences:
        """Return ``user_id``'s saved preferences or defaults."""
        uid = _validate_user_id(user_id)
        return self._prefs.get(uid, UserPreferences(user_id=uid))

    async def update_prefs(
        self,
        user_id: str,
        update: UserPreferencesUpdate,
    ) -> UserPreferences:
        """Apply ``update`` to ``user_id``'s preferences and persist in memory."""
        uid = _validate_user_id(user_id)
        current = self._prefs.get(uid, UserPreferences(user_id=uid))
        updated = apply_prefs_update(current, update)
        self._prefs[uid] = updated
        return updated

    async def reset_prefs(self, user_id: str) -> None:
        """Remove saved preferences for ``user_id``."""
        uid = _validate_user_id(user_id)
        self._prefs.pop(uid, None)

    async def close(self) -> None:
        """No-op close matching ``IUserPrefsStore``."""
