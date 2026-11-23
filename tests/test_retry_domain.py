from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.bootstrap.config_loader import load_app_config
from src.domain.config import RetryQueueConfig
from src.domain.errors import BrainError, PermanentBrainError, TransientBrainError
from src.domain.retry import RetryJob

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


def test_brain_error_hierarchy_and_fields() -> None:
    transient = TransientBrainError("gemini:503", status_code=503)
    permanent = PermanentBrainError("gemini:401", status_code=401)
    blank = BrainError("   ")

    assert isinstance(transient, BrainError)
    assert isinstance(permanent, BrainError)
    assert transient.reason == "gemini:503"
    assert transient.status_code == 503
    assert permanent.reason == "gemini:401"
    assert permanent.status_code == 401
    assert blank.reason == "brain:error"


def test_retry_job_is_frozen_and_validates_timestamps() -> None:
    job = RetryJob(
        id="job-1",
        user_id="100001",
        chat_id="chat-1",
        user_text="hello",
        status_message_id="42",
        attempt_count=0,
        max_attempts=3,
        next_retry_at=_T0 + timedelta(seconds=10),
        expires_at=_T0 + timedelta(seconds=300),
        created_at=_T0,
        last_error="gemini:503",
    )
    with pytest.raises(ValidationError):
        job.attempt_count = 1  # type: ignore[misc]

    naive = datetime(2026, 11, 22, 12, 0)
    with pytest.raises(ValidationError, match="timezone-aware"):
        RetryJob(
            id="job-2",
            user_id="100001",
            chat_id="chat-1",
            user_text="hi",
            max_attempts=3,
            next_retry_at=naive,
            expires_at=_T0 + timedelta(seconds=300),
            created_at=_T0,
        )

    with pytest.raises(ValidationError, match="expires_at"):
        RetryJob(
            id="job-3",
            user_id="100001",
            chat_id="chat-1",
            user_text="hi",
            max_attempts=3,
            next_retry_at=_T0 + timedelta(seconds=10),
            expires_at=_T0,
            created_at=_T0,
        )


def test_retry_queue_config_defaults_and_validators() -> None:
    cfg = RetryQueueConfig()
    assert cfg.enabled is True
    assert cfg.backend == "sqlite"
    assert cfg.db_path == "data/vision.db"
    assert cfg.max_attempts == 3
    assert cfg.backoff_seconds == (10, 30, 90)
    assert cfg.max_age_seconds == 300
    assert cfg.poll_interval_seconds == 2.0
    assert cfg.max_pending_per_user == 3

    with pytest.raises(ValidationError, match="backoff_seconds"):
        RetryQueueConfig(max_attempts=3, backoff_seconds=(10, 30))

    with pytest.raises(ValidationError, match="positive"):
        RetryQueueConfig(max_attempts=2, backoff_seconds=(10, 0))

    with pytest.raises(ValidationError, match="max_age_seconds"):
        RetryQueueConfig(max_attempts=3, backoff_seconds=(100, 100, 101), max_age_seconds=300)

    with pytest.raises(ValidationError, match="db_path"):
        RetryQueueConfig(db_path="   ")

    with pytest.raises(ValidationError):
        RetryQueueConfig(poll_interval_seconds=0.0)

    with pytest.raises(ValidationError):
        RetryQueueConfig(max_pending_per_user=0)


def test_app_config_loads_retry_queue_from_repo_yaml() -> None:
    cfg = load_app_config(Path("config.yaml"))
    assert cfg.retry_queue.enabled is True
    assert cfg.retry_queue.backend == "sqlite"
    assert cfg.retry_queue.max_attempts == 3
    assert cfg.retry_queue.backoff_seconds == (10, 30, 90)
