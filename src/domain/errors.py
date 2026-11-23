class BrainError(Exception):
    """Base domain error raised by ``IChatBrain`` adapters.

    Carries a sanitized, secret-free ``reason`` suitable for persistence or logs
    and an optional HTTP ``status_code``.
    """

    def __init__(self, reason: str, *, status_code: int | None = None) -> None:
        cleaned = reason.strip() or "brain:error"
        super().__init__(cleaned)
        self.reason = cleaned
        self.status_code = status_code


class TransientBrainError(BrainError):
    """Retryable brain failure (408, 429, 5xx, timeouts, network errors)."""


class PermanentBrainError(BrainError):
    """Non-retryable brain failure (400, 401, 403, 404, invalid config/key)."""
