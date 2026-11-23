import logging
import re
from collections.abc import Iterable

REDACTED = "[REDACTED]"
_MIN_SECRET_LENGTH = 8

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), REDACTED),
    (re.compile(r"tvly-[0-9A-Za-z_-]{16,}"), REDACTED),
    (re.compile(r"(?<![0-9])\d{6,12}:[A-Za-z0-9_-]{30,}"), REDACTED),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+"), f"Bearer {REDACTED}"),
)

_EXCEPTION_FORMATTER = logging.Formatter()


class RedactingLogFilter(logging.Filter):
    """Logging filter that scrubs known secret patterns and values with ``[REDACTED]``."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        """Initialize the filter with optional exact secret values to redact."""
        super().__init__()
        unique = {value for value in secrets if len(value) >= _MIN_SECRET_LENGTH}
        self._secrets: tuple[str, ...] = tuple(sorted(unique, key=len, reverse=True))

    def redact(self, text: str) -> str:
        """Return ``text`` with all configured secrets and secret patterns replaced."""
        scrubbed = text
        for secret in self._secrets:
            scrubbed = scrubbed.replace(secret, REDACTED)
        for pattern, replacement in _SECRET_PATTERNS:
            scrubbed = pattern.sub(replacement, scrubbed)
        return scrubbed

    def filter(self, record: logging.LogRecord) -> bool:
        """Scrub secrets from the log message, formatted exception, and stack info."""
        record.msg = self.redact(record.getMessage())
        record.args = None

        if record.exc_info:
            formatted = record.exc_text or _EXCEPTION_FORMATTER.formatException(record.exc_info)
            record.exc_text = self.redact(formatted)
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = self.redact(record.exc_text)

        if isinstance(record.stack_info, str):
            record.stack_info = self.redact(record.stack_info)

        return True
