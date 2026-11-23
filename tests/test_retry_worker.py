import asyncio
import contextlib
from collections.abc import Sequence

from src.adapters.storage.in_memory_retry_store import InMemoryRetryQueueStore
from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import AgentOrchestrator
from src.core.retry_policy import (
    QUEUED_STATUS_TEXT,
    RETRY_EXPIRED_TEXT,
    RETRY_GAVE_UP_TEXT,
)
from src.core.retry_worker import RetryWorker
from src.domain.brain import BrainResponse
from src.domain.config import RetryQueueConfig
from src.domain.errors import PermanentBrainError, TransientBrainError
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from src.domain.tools import ToolDefinition
from tests.retry_fakes import FakeChannel, FakeClock, FlakyBrain

OWNER_ID = "100001"


def _wire(
    outcomes: list[str | Exception],
    *,
    config: RetryQueueConfig | None = None,
    edit_succeeds: bool = True,
) -> tuple[
    FakeClock,
    InMemoryStore,
    InMemoryRetryQueueStore,
    FakeChannel,
    FlakyBrain,
    AgentOrchestrator,
    RetryWorker,
]:
    clock = FakeClock()
    memory = InMemoryStore()
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel(edit_succeeds=edit_succeeds)
    brain = FlakyBrain(outcomes)
    cfg = config if config is not None else RetryQueueConfig()
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=memory,
        retry_store=retry_store,
        channel=channel,
        retry_config=cfg,
        clock=clock,
    )
    worker = RetryWorker(
        store=retry_store,
        channel=channel,
        executor=orch.execute_queued_turn,
        config=cfg,
        clock=clock,
    )
    return clock, memory, retry_store, channel, brain, orch, worker


async def test_transient_then_retry_2_succeeds_edits_status_and_saves_memory() -> None:
    clock, memory, store, channel, brain, orch, worker = _wire(
        [
            TransientBrainError("gemini:503", status_code=503),
            TransientBrainError("gemini:429", status_code=429),
            "Recovered answer!",
        ]
    )

    assert await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hello")) is None
    assert channel.sent[0][1].text == QUEUED_STATUS_TEXT
    status_id = channel.sent[0][0]
    assert status_id is not None

    clock.advance(10)
    assert await worker.process_due_jobs() == 1
    assert await store.count_pending(OWNER_ID) == 1
    assert channel.edits == []

    clock.advance(29)
    assert await worker.process_due_jobs() == 0

    clock.advance(1)
    assert await worker.process_due_jobs() == 1
    assert await store.count_pending(OWNER_ID) == 0
    assert channel.edits == [("501", status_id, "Recovered answer!")]

    ctx = await memory.get_context(OWNER_ID)
    assert [(m.role, m.content) for m in ctx.recent_messages] == [
        ("user", "hello"),
        ("assistant", "Recovered answer!"),
    ]
    assert len(brain.calls) == 3


async def test_exhausted_retries_marks_failed_and_stops() -> None:
    clock, memory, store, channel, brain, orch, worker = _wire(
        [TransientBrainError("gemini:503")] * 4
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="ping"))
    status_id = channel.sent[0][0]
    assert status_id is not None

    for delay in (10, 30, 90):
        clock.advance(delay)
        assert await worker.process_due_jobs() == 1

    assert await store.count_pending(OWNER_ID) == 0
    assert channel.edits == [("501", status_id, RETRY_GAVE_UP_TEXT)]

    clock.advance(500)
    assert await worker.process_due_jobs() == 0
    assert len(brain.calls) == 4
    assert (await memory.get_context(OWNER_ID)).recent_messages == ()


async def test_expired_job_fails_gracefully_without_calling_brain() -> None:
    clock, _, store, channel, brain, orch, worker = _wire(
        [TransientBrainError("gemini:503"), "should not be called"]
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="old"))
    status_id = channel.sent[0][0]
    assert status_id is not None
    assert len(brain.calls) == 1

    clock.advance(301)
    assert await worker.process_due_jobs() == 1
    assert len(brain.calls) == 1
    assert await store.count_pending(OWNER_ID) == 0
    assert channel.edits == [("501", status_id, RETRY_EXPIRED_TEXT)]


async def test_permanent_error_during_retry_fails_immediately() -> None:
    clock, _, store, channel, brain, orch, worker = _wire(
        [TransientBrainError("gemini:503"), PermanentBrainError("gemini:401", status_code=401)]
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))
    status_id = channel.sent[0][0]
    assert status_id is not None

    clock.advance(10)
    assert await worker.process_due_jobs() == 1
    assert await store.count_pending(OWNER_ID) == 0
    assert channel.edits == [("501", status_id, RETRY_GAVE_UP_TEXT)]
    assert len(brain.calls) == 2


async def test_edit_failure_falls_back_to_send_message() -> None:
    clock, _, _, channel, _, orch, worker = _wire(
        [TransientBrainError("gemini:503"), "Fallback reply"],
        edit_succeeds=False,
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))
    clock.advance(10)
    assert await worker.process_due_jobs() == 1

    assert len(channel.edits) == 1
    assert len(channel.sent) == 2
    assert channel.sent[1][1].text == "Fallback reply"


async def test_cancelled_mid_flight_discards_reply_and_skips_memory() -> None:
    clock, memory, store, channel, _, orch, worker = _wire(
        [TransientBrainError("gemini:503"), "ghost reply"]
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))
    orig_generate = orch._turns._brain.generate

    async def _cancel_during_generate(
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        await store.clear_user_jobs(OWNER_ID)
        return await orig_generate(user_id, messages, system_prompt, tools)

    orch._turns._brain.generate = _cancel_during_generate  # type: ignore[method-assign]
    clock.advance(10)
    assert await worker.process_due_jobs() == 1

    assert channel.edits == []
    assert len(channel.sent) == 1
    assert (await memory.get_context(OWNER_ID)).recent_messages == ()


async def test_worker_run_loop_cancels_cleanly() -> None:
    cfg = RetryQueueConfig(poll_interval_seconds=0.05)
    _, _, _, _, _, _, worker = _wire([], config=cfg)

    task = asyncio.create_task(worker.run())
    await asyncio.sleep(0.02)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert task.cancelled()
