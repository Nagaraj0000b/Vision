from datetime import UTC, datetime

from src.domain.retry import RetryJob

_ACTIVE_STATUSES = frozenset({"pending", "processing"})


def _validate_user_id(user_id: str) -> None:
    if not user_id or not user_id.strip():
        raise ValueError("user_id must not be empty")


class InMemoryRetryQueueStore:
    """Fast offline ``IRetryQueueStore`` for unit tests and the Storage Swap Test."""

    def __init__(self) -> None:
        self._jobs: dict[str, RetryJob] = {}
        self._status: dict[str, str] = {}

    async def initialize(self) -> None:
        """Recover any orphaned ``processing`` jobs back to ``pending``."""
        for job_id, status in list(self._status.items()):
            if status == "processing":
                self._status[job_id] = "pending"

    async def enqueue(self, job: RetryJob) -> None:
        """Store a new ``pending`` job."""
        _validate_user_id(job.user_id)
        if job.id in self._jobs:
            raise ValueError(f"Duplicate retry job id: {job.id}")
        self._jobs[job.id] = job
        self._status[job.id] = "pending"

    async def count_pending(self, user_id: str) -> int:
        """Return count of ``pending`` or ``processing`` jobs for ``user_id``."""
        _validate_user_id(user_id)
        return sum(
            1
            for job_id, job in self._jobs.items()
            if job.user_id == user_id and self._status.get(job_id) in _ACTIVE_STATUSES
        )

    async def claim_due_jobs(self, now: datetime, limit: int = 10) -> tuple[RetryJob, ...]:
        """Claim up to ``limit`` due pending jobs ordered by ``next_retry_at``."""
        if limit <= 0:
            return ()
        now_utc = now.astimezone(UTC)
        due = [
            job
            for job_id, job in self._jobs.items()
            if self._status.get(job_id) == "pending"
            and job.next_retry_at.astimezone(UTC) <= now_utc
        ]
        due.sort(key=lambda j: (j.next_retry_at.astimezone(UTC), j.created_at.astimezone(UTC)))
        claimed: list[RetryJob] = []
        for job in due[:limit]:
            updated = job.model_copy(update={"attempt_count": job.attempt_count + 1})
            self._jobs[job.id] = updated
            self._status[job.id] = "processing"
            claimed.append(updated)
        return tuple(claimed)

    def _get_active(self, user_id: str, job_id: str) -> RetryJob | None:
        job = self._jobs.get(job_id)
        if (
            job is None
            or job.user_id != user_id
            or self._status.get(job_id) not in _ACTIVE_STATUSES
        ):
            return None
        return job

    async def mark_succeeded(self, user_id: str, job_id: str) -> bool:
        """Mark an active job as ``succeeded``; return ``False`` if cancelled/missing."""
        _validate_user_id(user_id)
        if self._get_active(user_id, job_id) is None:
            return False
        self._status[job_id] = "succeeded"
        return True

    async def reschedule(
        self,
        user_id: str,
        job_id: str,
        next_retry_at: datetime,
        last_error: str,
    ) -> None:
        """Return an active job to ``pending`` with updated retry timestamp and error."""
        _validate_user_id(user_id)
        job = self._get_active(user_id, job_id)
        if job is None:
            return
        self._jobs[job_id] = job.model_copy(
            update={"next_retry_at": next_retry_at, "last_error": last_error}
        )
        self._status[job_id] = "pending"

    async def mark_failed(self, user_id: str, job_id: str, last_error: str) -> None:
        """Mark an active job as permanently ``failed``."""
        _validate_user_id(user_id)
        job = self._get_active(user_id, job_id)
        if job is None:
            return
        self._jobs[job_id] = job.model_copy(update={"last_error": last_error})
        self._status[job_id] = "failed"

    async def clear_user_jobs(self, user_id: str) -> tuple[RetryJob, ...]:
        """Remove and return all active jobs belonging to ``user_id``."""
        _validate_user_id(user_id)
        cancelled: list[RetryJob] = []
        for job_id, job in list(self._jobs.items()):
            if job.user_id == user_id and self._status.get(job_id) in _ACTIVE_STATUSES:
                cancelled.append(job)
                del self._jobs[job_id]
                del self._status[job_id]
        return tuple(cancelled)

    async def close(self) -> None:
        """No-op close for in-memory store."""
