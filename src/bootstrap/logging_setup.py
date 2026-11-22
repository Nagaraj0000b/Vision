import logging
from collections.abc import Iterable

from src.core.redaction import RedactingLogFilter

_LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def configure_logging(
    level: str = "INFO",
    secret_values: Iterable[str] = (),
) -> RedactingLogFilter:
    """Configure root logging with a ``RedactingLogFilter`` on every handler."""
    redactor = RedactingLogFilter(secrets=secret_values)
    root = logging.getLogger()
    root.setLevel(level.upper())

    if not root.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root.addHandler(stream_handler)

    for handler in root.handlers:
        for existing in list(handler.filters):
            if isinstance(existing, RedactingLogFilter):
                handler.removeFilter(existing)
        handler.addFilter(redactor)

    return redactor
