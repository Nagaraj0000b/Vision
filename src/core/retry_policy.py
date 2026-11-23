from datetime import UTC, datetime, timedelta
from uuid import uuid4

from src.domain.config import RetryQueueConfig
from src.domain.retry import RetryJob

QUEUED_STATUS_TEXT = (
    "⏳ Temporary AI hiccup — I've queued your message and am retrying automatically..."
)
RETRY_BUSY_TEXT = (
    "⚠️ The AI is temporarily busy and you already have messages queued. "
    "Please wait a moment or send /clear to cancel pending retries."
)
RETRY_TEMP_UNAVAILABLE_TEXT = "⚠️ Temporary AI hiccup. Please try again in a moment."
RETRY_GAVE_UP_TEXT = (
    "⚠️ Sorry, I couldn't reach the AI after several automatic retries. Please resend your message."
)
RETRY_EXPIRED_TEXT = (
    "⌛ Your queued message expired before the AI recovered. Please resend if you still need it."
)
RETRY_CANCELLED_TEXT = "🚫 Queued retry cancelled by /clear."


def new_retry_job(
    *,
    user_id: str,
    chat_id: str,
    user_text: str,
    status_message_id: str | None,
    config: RetryQueueConfig,
    now: datetime,
    last_error: str,
) -> RetryJob:
    """Build a new pending ``RetryJob`` scheduled for its first backoff delay."""
    now_utc = now.astimezone(UTC)
    return RetryJob(
        id=uuid4().hex,
        user_id=user_id,
        chat_id=chat_id,
        user_text=user_text,
        status_message_id=status_message_id,
        attempt_count=0,
        max_attempts=config.max_attempts,
        next_retry_at=now_utc + timedelta(seconds=config.backoff_seconds[0]),
        expires_at=now_utc + timedelta(seconds=config.max_age_seconds),
        created_at=now_utc,
        last_error=last_error,
    )


def compute_next_retry_at(
    config: RetryQueueConfig,
    attempt_count: int,
    now: datetime,
) -> datetime | None:
    """Return the next retry timestamp after ``attempt_count`` retries, or ``None`` if exhausted."""
    if attempt_count >= config.max_attempts or attempt_count >= len(config.backoff_seconds):
        return None
    delay = config.backoff_seconds[attempt_count]
    return now.astimezone(UTC) + timedelta(seconds=delay)
