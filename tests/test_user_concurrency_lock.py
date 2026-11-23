import asyncio
from collections.abc import Sequence

from src.adapters.storage.in_memory_retry_store import InMemoryRetryQueueStore
from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.message_debouncer import MessageDebouncer
from src.core.orchestrator import AgentOrchestrator
from src.core.retry_policy import new_retry_job
from src.core.retry_worker import RetryWorker
from src.domain.brain import BrainResponse
from src.domain.config import DebounceConfig, RetryQueueConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from src.domain.tools import ToolDefinition
from tests.retry_fakes import FakeChannel, FakeClock

USER_A = "100001"
USER_B = "200002"


class _MultiUserGuard(AuthGuard):
    def __init__(self, allowed_ids: set[str]) -> None:
        super().__init__(USER_A)
        self._allowed = frozenset(allowed_ids)

    def is_allowed(self, user_id: str) -> bool:
        return user_id in self._allowed


class _TrackingBrain:
    """Fake ``IChatBrain`` that tracks per-user overlap and supports gate events."""

    def __init__(self, delays: dict[str, float] | None = None) -> None:
        self._delays = delays or {}
        self.events: list[str] = []
        self.active_per_user: dict[str, int] = {}
        self.max_overlap_per_user: dict[str, int] = {}
        self.started_events: dict[str, asyncio.Event] = {}
        self.release_events: dict[str, asyncio.Event] = {}

    @property
    def provider(self) -> str:
        return "tracking"

    @property
    def model_id(self) -> str:
        return "tracking-v1"

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        _ = system_prompt
        text = messages[-1].content
        self.active_per_user[user_id] = self.active_per_user.get(user_id, 0) + 1
        self.max_overlap_per_user[user_id] = max(
            self.max_overlap_per_user.get(user_id, 0),
            self.active_per_user[user_id],
        )
        self.events.append(f"start:{user_id}:{text}")
        if text in self.started_events:
            self.started_events[text].set()
        try:
            if text in self.release_events:
                await self.release_events[text].wait()
            delay = self._delays.get(user_id, 0.0)
            if delay > 0:
                await asyncio.sleep(delay)
            self.events.append(f"end:{user_id}:{text}")
            return BrainResponse(
                text=f"ok:{text}",
                provider=self.provider,
                model_id=self.model_id,
            )
        finally:
            self.active_per_user[user_id] -= 1


async def test_per_user_lock_serializes_live_turns_and_retry_worker() -> None:
    clock = FakeClock()
    brain = _TrackingBrain()
    brain.started_events["live-1"] = asyncio.Event()
    brain.release_events["live-1"] = asyncio.Event()

    guard = _MultiUserGuard({USER_A})
    memory = InMemoryStore()
    retry_store = InMemoryRetryQueueStore()
    channel = FakeChannel()
    retry_cfg = RetryQueueConfig()

    orch = AgentOrchestrator(
        guard=guard,
        brain=brain,
        memory=memory,
        retry_store=retry_store,
        channel=channel,
        retry_config=retry_cfg,
        clock=clock,
    )
    debouncer = MessageDebouncer(
        guard=guard,
        handler=orch.handle,
        channel=channel,
        config=DebounceConfig(enabled=False),
    )
    worker = RetryWorker(
        store=retry_store,
        channel=channel,
        executor=orch.execute_queued_turn,
        config=retry_cfg,
        clock=clock,
        user_lock=debouncer.get_lock,
    )

    job = new_retry_job(
        user_id=USER_A,
        chat_id="501",
        user_text="retry-job",
        status_message_id="77",
        config=retry_cfg,
        now=clock(),
        last_error="gemini:503",
    )
    await retry_store.enqueue(job)
    clock.advance(10)

    live_task_1 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=USER_A, chat_id="501", text="live-1"))
    )
    await asyncio.wait_for(brain.started_events["live-1"].wait(), timeout=0.2)

    live_task_2 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=USER_A, chat_id="501", text="live-2"))
    )
    retry_task = asyncio.create_task(worker.process_due_jobs())
    await asyncio.sleep(0.02)

    assert brain.events == [f"start:{USER_A}:live-1"]
    brain.release_events["live-1"].set()

    r1, r2, processed = await asyncio.wait_for(
        asyncio.gather(live_task_1, live_task_2, retry_task),
        timeout=0.5,
    )
    assert r1 is not None and r1.text == "ok:live-1"
    assert r2 is not None and r2.text == "ok:live-2"
    assert processed == 1
    assert brain.max_overlap_per_user[USER_A] == 1
    assert channel.edits == [("501", "77", "ok:retry-job")]


async def test_user_b_executes_in_parallel_without_waiting_for_slow_user_a() -> None:
    brain = _TrackingBrain()
    brain.started_events["slow-a"] = asyncio.Event()
    brain.release_events["slow-a"] = asyncio.Event()

    guard = _MultiUserGuard({USER_A, USER_B})
    orch = AgentOrchestrator(guard=guard, brain=brain, memory=InMemoryStore())
    debouncer = MessageDebouncer(
        guard=guard,
        handler=orch.handle,
        config=DebounceConfig(debounce_seconds=0.02, max_wait_seconds=0.1),
    )

    task_a = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=USER_A, chat_id="501", text="slow-a"))
    )
    await asyncio.wait_for(brain.started_events["slow-a"].wait(), timeout=0.3)

    reply_b = await asyncio.wait_for(
        debouncer.handle(IncomingMessage(user_id=USER_B, chat_id="602", text="fast-b")),
        timeout=0.3,
    )
    assert reply_b is not None
    assert reply_b.text == "ok:fast-b"
    assert not task_a.done()

    brain.release_events["slow-a"].set()
    reply_a = await asyncio.wait_for(task_a, timeout=0.3)
    assert reply_a is not None
    assert reply_a.text == "ok:slow-a"
    assert brain.events.index(f"end:{USER_B}:fast-b") < brain.events.index(f"end:{USER_A}:slow-a")
