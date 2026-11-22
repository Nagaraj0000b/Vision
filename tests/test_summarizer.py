import asyncio
from datetime import UTC, datetime

from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import AgentOrchestrator
from src.core.summarizer import ConversationSummarizer
from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from tests.fakes import BrainCall, ScriptedBrain

OWNER_A = "100001"


async def test_auto_summarization_triggers_prunes_and_rolls_forward() -> None:
    store = InMemoryStore()
    cfg = MemoryConfig(
        backend="memory",
        max_recent_messages=6,
        summarize_after_messages=6,
        keep_recent_messages=2,
    )
    brain = ScriptedBrain()
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_A),
        brain=brain,
        memory=store,
        memory_config=cfg,
    )

    # 3 turns = 6 messages -> not yet > 6
    for i in range(1, 4):
        await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text=f"msg {i}"))
    assert len(brain.summary_calls) == 0

    # 4th turn = 8 messages > 6 -> summarizes oldest 6, keeps 2
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="msg 4"))
    assert len(brain.summary_calls) == 1
    ctx = await store.get_context(OWNER_A)
    assert ctx.summary == "Summary #1"
    assert [(m.role, m.content) for m in ctx.recent_messages] == [
        ("user", "msg 4"),
        ("assistant", "Reply #4: msg 4"),
    ]

    # Turn 5 receives Summary #1 in system_prompt
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="msg 5"))
    assert brain.chat_calls[-1].system_prompt is not None
    assert "Summary #1" in brain.chat_calls[-1].system_prompt

    # Turns 6 and 7 -> 2 + 2 + 2 + 2 = 8 > 6 -> 2nd rolling summary includes "Summary #1"
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="msg 6"))
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="msg 7"))
    assert len(brain.summary_calls) == 2
    assert "Summary #1" in brain.summary_calls[1].messages[0].content
    assert (await store.get_context(OWNER_A)).summary == "Summary #2"


async def test_summarization_failure_keeps_reply_and_retries_next_turn() -> None:
    store = InMemoryStore()
    cfg = MemoryConfig(
        backend="memory",
        max_recent_messages=4,
        summarize_after_messages=4,
        keep_recent_messages=2,
    )
    should_fail = [True]

    def summary_handler(_call: BrainCall) -> str:
        if should_fail[0]:
            raise RuntimeError("summarizer boom")
        return "Recovered summary"

    brain = ScriptedBrain(summary_handler=summary_handler)
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_A),
        brain=brain,
        memory=store,
        memory_config=cfg,
    )

    for i in range(1, 4):
        reply = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text=f"m{i}"))
        assert reply is not None
        assert reply.text == f"Reply #{i}: m{i}"

    # Summarizer failed on turn 3 -> nothing pruned, summary still None
    ctx = await store.get_context(OWNER_A)
    assert ctx.summary is None
    assert len(ctx.recent_messages) == 6

    # Next turn succeeds and prunes down to keep_recent_messages=2
    should_fail[0] = False
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="m4"))
    ctx_after = await store.get_context(OWNER_A)
    assert ctx_after.summary == "Recovered summary"
    assert len(ctx_after.recent_messages) == 2


async def test_concurrent_maybe_summarize_runs_only_once() -> None:
    store = InMemoryStore()
    now = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    await store.append_messages(
        OWNER_A,
        tuple(
            ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"m{i}", created_at=now)
            for i in range(8)
        ),
    )
    cfg = MemoryConfig(
        backend="memory",
        max_recent_messages=6,
        summarize_after_messages=6,
        keep_recent_messages=2,
    )
    brain = ScriptedBrain(summary_delay=0.05)
    summarizer = ConversationSummarizer(brain=brain, memory=store, config=cfg)

    r1, r2 = await asyncio.gather(
        summarizer.maybe_summarize(OWNER_A),
        summarizer.maybe_summarize(OWNER_A),
    )

    assert sorted([r1, r2]) == [False, True]
    assert len(brain.summary_calls) == 1
    ctx = await store.get_context(OWNER_A)
    assert len(ctx.recent_messages) == 2


async def test_summarizer_empty_oversized_and_timeout_edges() -> None:
    now = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    cfg = MemoryConfig(
        backend="memory",
        max_recent_messages=4,
        summarize_after_messages=4,
        keep_recent_messages=2,
    )
    msgs = tuple(
        ChatMessage(role="user" if i % 2 == 0 else "assistant", content=f"m{i}", created_at=now)
        for i in range(6)
    )

    # Empty summary -> returns False, nothing pruned
    store_empty = InMemoryStore()
    await store_empty.append_messages(OWNER_A, msgs)
    summarizer_empty = ConversationSummarizer(
        brain=ScriptedBrain(summary_handler=lambda _: "   "),
        memory=store_empty,
        config=cfg,
    )
    assert await summarizer_empty.maybe_summarize(OWNER_A) is False
    assert len((await store_empty.get_context(OWNER_A)).recent_messages) == 6

    # Oversized summary -> truncated to 4000 chars
    store_long = InMemoryStore()
    await store_long.append_messages(OWNER_A, msgs)
    summarizer_long = ConversationSummarizer(
        brain=ScriptedBrain(summary_handler=lambda _: "x" * 5000),
        memory=store_long,
        config=cfg,
    )
    assert await summarizer_long.maybe_summarize(OWNER_A) is True
    ctx_long = await store_long.get_context(OWNER_A)
    assert ctx_long.summary is not None
    assert len(ctx_long.summary) == 4000

    # Timeout -> returns False, nothing pruned
    store_timeout = InMemoryStore()
    await store_timeout.append_messages(OWNER_A, msgs)
    summarizer_timeout = ConversationSummarizer(
        brain=ScriptedBrain(summary_delay=0.2),
        memory=store_timeout,
        config=cfg,
        timeout_seconds=0.02,
    )
    assert await summarizer_timeout.maybe_summarize(OWNER_A) is False
    assert len((await store_timeout.get_context(OWNER_A)).recent_messages) == 6
