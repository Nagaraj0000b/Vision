from datetime import datetime
from typing import Protocol

from src.domain.retry import RetryJob


class IRetryQueueStore(Protocol):
    """Contract for bounded, multi-tenant async retry job persistence."""

    async def initialize(self) -> None:
        """Prepare storage resources and recover any orphaned in-flight jobs."""
        ...

    async def enqueue(self, job: RetryJob) -> None:
        """Persist a new pending ``RetryJob`` scoped to ``job.user_id``."""
        ...

    async def count_pending(self, user_id: str) -> int:
        """Return the number of active (``pending`` or ``processing``) jobs for ``user_id``."""
        ...

    async def claim_due_jobs(self, now: datetime, limit: int = 10) -> tuple[RetryJob, ...]:
        """Atomically claim up to ``limit`` due pending jobs and increment ``attempt_count``."""
        ...

    async def mark_succeeded(self, user_id: str, job_id: str) -> bool:
        """Mark ``job_id`` for ``user_id`` as succeeded.

        Returns ``False`` if the job is no longer active (e.g., cancelled by ``/clear``).
        """
        ...

    async def reschedule(
        self,
        user_id: str,
        job_id: str,
        next_retry_at: datetime,
        last_error: str,
    ) -> None:
        """Return an active job to ``pending`` with an updated ``next_retry_at`` and error."""
        ...

    async def mark_failed(self, user_id: str, job_id: str, last_error: str) -> None:
        """Mark an active job as permanently ``failed`` with a sanitized ``last_error``."""
        ...

    async def clear_user_jobs(self, user_id: str) -> tuple[RetryJob, ...]:
        """Cancel and remove all active jobs for ``user_id``, returning the cancelled jobs."""
        ...

    async def close(self) -> None:
        """Release underlying storage connections cleanly."""
        ...
