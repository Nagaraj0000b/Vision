import hmac


class AuthGuard:
    """Gateway guard that restricts access exclusively to the configured owner."""

    def __init__(self, owner_user_id: str) -> None:
        """Initialize the guard with the sole permitted ``owner_user_id``."""
        if not owner_user_id or owner_user_id != owner_user_id.strip():
            raise ValueError("owner_user_id must be a non-empty string without outer whitespace")
        self._owner_user_id = owner_user_id

    def is_allowed(self, user_id: str) -> bool:
        """Return ``True`` only when ``user_id`` matches the configured owner ID."""
        if not user_id:
            return False
        return hmac.compare_digest(user_id, self._owner_user_id)
