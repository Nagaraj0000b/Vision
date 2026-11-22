import io
import logging

from src.core.redaction import REDACTED, RedactingLogFilter

FAKE_GOOGLE_KEY = "AIzaSyFakeTestKey0123456789abcdefghijk"
FAKE_BOT_TOKEN = "123456789:AAFakeTestBotToken0123456789abcdefg"
FAKE_BEARER = "eyJhbGciOiJIUzI1NiJ9.fake.payload"
FAKE_CUSTOM_SECRET = "super-secret-custom-value-99"


def _make_logger_with_buffer(secrets: list[str]) -> tuple[logging.Logger, io.StringIO]:
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler.addFilter(RedactingLogFilter(secrets=secrets))

    test_logger = logging.getLogger(f"test.redaction.{id(buffer)}")
    test_logger.handlers.clear()
    test_logger.setLevel(logging.DEBUG)
    test_logger.propagate = False
    test_logger.addHandler(handler)
    return test_logger, buffer


def test_redacts_known_patterns_and_exact_secrets_for_args_and_fstrings() -> None:
    test_logger, buffer = _make_logger_with_buffer([FAKE_CUSTOM_SECRET])

    test_logger.info("google=%s", FAKE_GOOGLE_KEY)
    test_logger.info(f"url=https://api.telegram.org/bot{FAKE_BOT_TOKEN}/getUpdates")
    test_logger.info("auth=Bearer %s", FAKE_BEARER)
    test_logger.info("custom=%s", FAKE_CUSTOM_SECRET)

    output = buffer.getvalue()
    assert FAKE_GOOGLE_KEY not in output
    assert FAKE_BOT_TOKEN not in output
    assert FAKE_BEARER not in output
    assert FAKE_CUSTOM_SECRET not in output
    assert output.count(REDACTED) == 4


def test_redacts_secret_inside_logged_exception_traceback() -> None:
    test_logger, buffer = _make_logger_with_buffer([FAKE_CUSTOM_SECRET])

    try:
        raise RuntimeError(
            f"request failed key={FAKE_GOOGLE_KEY} token={FAKE_BOT_TOKEN} ext={FAKE_CUSTOM_SECRET}"
        )
    except RuntimeError:
        test_logger.exception("Unhandled failure")

    output = buffer.getvalue()
    assert "RuntimeError" in output
    assert FAKE_GOOGLE_KEY not in output
    assert FAKE_BOT_TOKEN not in output
    assert FAKE_CUSTOM_SECRET not in output
    assert REDACTED in output


def test_ignores_short_secrets_and_preserves_normal_text() -> None:
    redactor = RedactingLogFilter(secrets=["", "short", "1234567"])
    message = "Normal log message with short token 1234567 and status=200"

    assert redactor.redact(message) == message
