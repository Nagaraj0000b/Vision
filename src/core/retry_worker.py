import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

from src.core.retry_policy import (
    RETRY_EXPIRED_TEXT,
    RETRY_GAVE_UP_TEXT,
    compute_next_retry_at,
)
from src.domain.config import RetryQueueConfig
from src.domain.errors import PermanentBrainError, TransientBrainError
from src.domain.messages import OutgoingMessage
from src.domain.retry import RetryJob
from src.interfaces.channel import IMessagingChannel
from src.interfaces.retry_queue import IRetryQueueStore

logger = logging.getLogger(__name__)

CommitGuard = Callable[[], Awaitable[bool]]
QueuedTurnExecutor = Callable[[RetryJob, CommitGuard], Awaitable[str | None]]
UserLockProvider = Callable[[str], asyncio.Lock]


class RetryWorker:
    """Async background worker that drains due ``RetryJob`` items with bounded backoff."""

    def __init__(
        self,
        store: IRetryQueueStore,
        channel: IMessagingChannel,
        executor: QueuedTurnExecutor,
        config: RetryQueueConfig | None = None,
        clock: Callable[[], datetime] | None = None,
        batch_limit: int = 10,
        user_lock: UserLockProvider | None = None,
    ) -> None:
        """Initialize the retry worker with store, channel, executor, and optional user lock."""
        self._store = store
        self._channel = channel
        self._executor = executor
        self._config = config if config is not None else RetryQueueConfig()
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._batch_limit = batch_limit
        self._user_lock = user_lock

    async def run(self) -> None:
        """Continuously poll and process due retry jobs until cancelled."""
        logger.info(
            "RetryWorker started (poll_interval=%.1fs, max_attempts=%d)",
            self._config.poll_interval_seconds,
            self._config.max_attempts,
        )
        try:
            while True:
                try:
                    await self.process_due_jobs()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.exception("RetryWorker tick failed")
                await asyncio.sleep(self._config.poll_interval_seconds)
        except asyncio.CancelledError:
            logger.info("RetryWorker stopped.")
            raise

    async def process_due_jobs(self) -> int:
        """Claim and sequentially process all currently due retry jobs.

        Returns:
            Number of claimed jobs handled in this tick.
        """
        now = self._clock().astimezone(UTC)
        jobs = await self._store.claim_due_jobs(now=now, limit=self._batch_limit)
        for job in jobs:
            await self._process_one(job)
        return len(jobs)

    async def _process_one(self, job: RetryJob) -> None:
        if self._user_lock is None:
            await self._process_one_unlocked(job)
            return
        async with self._user_lock(job.user_id):
            await self._process_one_unlocked(job)

    async def _process_one_unlocked(self, job: RetryJob) -> None:
        now = self._clock().astimezone(UTC)
        if now > job.expires_at:
            logger.warning("Retry job %s expired for user_id=%s", job.id, job.user_id)
            await self._store.mark_failed(job.user_id, job.id, "expired")
            await self._deliver(job, RETRY_EXPIRED_TEXT)
            return

        async def _commit_guard() -> bool:
            return await self._store.mark_succeeded(job.user_id, job.id)

        try:
            reply_text = await self._executor(job, _commit_guard)
        except TransientBrainError as exc:
            await self._handle_transient_failure(job, exc)
            return
        except PermanentBrainError as exc:
            logger.error(
                "Permanent brain error (%s) retrying job %s for user_id=%s",
                exc.reason,
                job.id,
                job.user_id,
            )
            await self._store.mark_failed(job.user_id, job.id, exc.reason)
            await self._deliver(job, RETRY_GAVE_UP_TEXT)
            return
        except Exception:
            logger.exception("Unexpected error retrying job %s for user_id=%s", job.id, job.user_id)
            await self._store.mark_failed(job.user_id, job.id, "unexpected_error")
            await self._deliver(job, RETRY_GAVE_UP_TEXT)
            return

        if reply_text is None:
            return

        await self._deliver(job, reply_text)

    async def _handle_transient_failure(
        self,
        job: RetryJob,
        exc: TransientBrainError,
    ) -> None:
        now = self._clock().astimezone(UTC)
        next_at = compute_next_retry_at(self._config, job.attempt_count, now)
        if next_at is not None and next_at <= job.expires_at:
            logger.warning(
                "Retry %d/%d failed (%s) for job %s; rescheduling at %s",
                job.attempt_count,
                job.max_attempts,
                exc.reason,
                job.id,
                next_at.isoformat(),
            )
            await self._store.reschedule(job.user_id, job.id, next_at, exc.reason)
            return

        logger.error(
            "Retry job %s exhausted (%d/%d, %s) for user_id=%s",
            job.id,
            job.attempt_count,
            job.max_attempts,
            exc.reason,
            job.user_id,
        )
        await self._store.mark_failed(job.user_id, job.id, exc.reason)
        await self._deliver(job, RETRY_GAVE_UP_TEXT)

    async def _deliver(self, job: RetryJob, text: str) -> None:
        if job.status_message_id is not None:
            edited = await self._channel.edit_message(job.chat_id, job.status_message_id, text)
            if edited:
                return
        await self._channel.send_message(
            OutgoingMessage(user_id=job.user_id, chat_id=job.chat_id, text=text)
        )
