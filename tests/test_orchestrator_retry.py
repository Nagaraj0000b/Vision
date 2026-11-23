from datetime import timedelta

from src.adapters.storage.in_memory_retry_store import InMemoryRetryQueueStore
from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import CLEAR_REPLY, ERROR_REPLY, UNAUTHORIZED_REPLY, AgentOrchestrator
from src.core.retry_policy import (
    QUEUED_STATUS_TEXT,
    RETRY_BUSY_TEXT,
    RETRY_CANCELLED_TEXT,
    RETRY_TEMP_UNAVAILABLE_TEXT,
    new_retry_job,
)
from src.domain.config import RetryQueueConfig
from src.domain.errors import PermanentBrainError, TransientBrainError
from src.domain.messages import IncomingMessage
from src.domain.retry import RetryJob
from tests.fakes import SlowBrain
from tests.retry_fakes import FakeChannel, FakeClock, FlakyBrain

OWNER_ID = "100001"
OTHER_USER_ID = "200002"


async def test_transient_error_sends_status_enqueues_and_skips_memory() -> None:
    clock = FakeClock()
    memory = InMemoryStore()
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    brain = FlakyBrain([TransientBrainError("gemini:503", status_code=503)])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=memory,
        retry_store=retry_store,
        channel=channel,
        retry_config=RetryQueueConfig(),
        clock=clock,
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))

    assert reply is None
    assert len(channel.sent) == 1
    status_id, sent_msg = channel.sent[0]
    assert status_id is not None
    assert sent_msg.text == QUEUED_STATUS_TEXT
    assert await retry_store.count_pending(OWNER_ID) == 1
    ctx = await memory.get_context(OWNER_ID)
    assert ctx.recent_messages == ()

    due_early = await retry_store.claim_due_jobs(clock() + timedelta(seconds=9))
    assert due_early == ()
    due_on_time = await retry_store.claim_due_jobs(clock() + timedelta(seconds=10))
    assert len(due_on_time) == 1
    assert due_on_time[0].status_message_id == status_id
    assert due_on_time[0].user_text == "hi"


async def test_permanent_error_fails_fast_and_never_enqueues() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    brain = FlakyBrain([PermanentBrainError("gemini:401", status_code=401)])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))

    assert reply is not None
    assert reply.text == ERROR_REPLY
    assert channel.sent == []
    assert await retry_store.count_pending(OWNER_ID) == 0


async def test_timeout_is_classified_as_transient_and_enqueued() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=SlowBrain(delay_seconds=0.2),
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
        timeout_seconds=0.02,
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="slow"))

    assert reply is None
    assert await retry_store.count_pending(OWNER_ID) == 1
    assert channel.sent[0][1].text == QUEUED_STATUS_TEXT


async def test_max_pending_per_user_cap_enforced() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    cfg = RetryQueueConfig(max_pending_per_user=2)
    brain = FlakyBrain([TransientBrainError("gemini:503")] * 3)
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
        retry_config=cfg,
    )

    assert await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m1")) is None
    assert await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m2")) is None
    third = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m3"))

    assert third is not None
    assert third.text == RETRY_BUSY_TEXT
    assert await retry_store.count_pending(OWNER_ID) == 2


async def test_retry_disabled_returns_safe_message_without_enqueue() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    brain = FlakyBrain([TransientBrainError("gemini:503")])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
        retry_config=RetryQueueConfig(enabled=False),
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))

    assert reply is not None
    assert reply.text == RETRY_TEMP_UNAVAILABLE_TEXT
    assert await retry_store.count_pending(OWNER_ID) == 0


async def test_clear_cancels_only_requesting_users_jobs_and_edits_status() -> None:
    clock = FakeClock()
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    cfg = RetryQueueConfig()
    brain = FlakyBrain([TransientBrainError("gemini:503")])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
        retry_config=cfg,
        clock=clock,
    )

    await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="user A msg"))
    user_b_job = new_retry_job(
        user_id=OTHER_USER_ID,
        chat_id="602",
        user_text="user B msg",
        status_message_id="999",
        config=cfg,
        now=clock(),
        last_error="gemini:503",
    )
    await retry_store.enqueue(user_b_job)

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="/clear"))

    assert reply is not None
    assert reply.text == CLEAR_REPLY
    assert await retry_store.count_pending(OWNER_ID) == 0
    assert await retry_store.count_pending(OTHER_USER_ID) == 1
    assert len(channel.edits) == 1
    assert channel.edits[0] == ("501", channel.sent[0][0], RETRY_CANCELLED_TEXT)


async def test_unauthorized_user_never_enqueues_or_calls_brain() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    brain = FlakyBrain([TransientBrainError("gemini:503")])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
    )

    reply = await orch.handle(IncomingMessage(user_id=OTHER_USER_ID, chat_id="602", text="hi"))

    assert reply is not None
    assert reply.text == UNAUTHORIZED_REPLY
    assert brain.calls == []
    assert await retry_store.count_pending(OTHER_USER_ID) == 0


async def test_send_status_failure_still_enqueues_with_none_status_id() -> None:
    clock = FakeClock()
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel(send_succeeds=False)
    brain = FlakyBrain([TransientBrainError("gemini:503")])
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
        clock=clock,
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))

    assert reply is None
    assert await retry_store.count_pending(OWNER_ID) == 1
    claimed = await retry_store.claim_due_jobs(clock() + timedelta(seconds=10))
    assert len(claimed) == 1
    assert claimed[0].status_message_id is None


async def test_enqueue_failure_edits_status_message_to_error() -> None:
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    brain = FlakyBrain([TransientBrainError("gemini:503")])

    async def _broken_enqueue(job: RetryJob) -> None:
        _ = job
        raise RuntimeError("disk full")

    retry_store.enqueue = _broken_enqueue  # type: ignore[method-assign]
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        retry_store=retry_store,
        channel=channel,
    )

    reply = await orch.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hi"))

    assert reply is None
    assert len(channel.edits) == 1
    assert channel.edits[0] == ("501", channel.sent[0][0], ERROR_REPLY)
