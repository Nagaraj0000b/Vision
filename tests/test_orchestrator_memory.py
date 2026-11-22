import asyncio
from datetime import UTC, datetime
from pathlib import Path

from src.adapters.storage.in_memory_store import InMemoryStore
from src.adapters.storage.sqlite_memory_store import SQLiteMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import (
    CLEAR_REPLY,
    ERROR_REPLY,
    TIMEOUT_REPLY,
    UNAUTHORIZED_REPLY,
    AgentOrchestrator,
)
from src.core.summarizer import ConversationSummarizer
from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from tests.fakes import (
    BrainCall,
    ExplodingBrain,
    FakeBrain,
    ScriptedBrain,
    SlowBrain,
    SpyMemoryStore,
)

OWNER_A = "100001"
OWNER_B = "200002"
STRANGER = "999999"


async def test_multi_turn_continuity_turn_2_sees_turn_1() -> None:
    store = InMemoryStore()
    brain = ScriptedBrain()
    orch = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain, memory=store)

    r1 = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="My name is Alex"))
    r2 = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="What is my name?"))

    assert r1 is not None and r2 is not None
    assert len(brain.chat_calls) == 2
    assert [(m.role, m.content) for m in brain.chat_calls[1].messages] == [
        ("user", "My name is Alex"),
        ("assistant", "Reply #1: My name is Alex"),
        ("user", "What is my name?"),
    ]


async def test_window_respects_max_recent_and_trims_leading_assistant() -> None:
    store = InMemoryStore()
    now = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)
    await store.append_messages(
        OWNER_A,
        (
            ChatMessage(role="user", content="u1", created_at=now),
            ChatMessage(role="assistant", content="a1", created_at=now),
            ChatMessage(role="user", content="u2", created_at=now),
            ChatMessage(role="assistant", content="a2", created_at=now),
        ),
    )
    cfg = MemoryConfig(
        backend="memory",
        max_recent_messages=3,
        summarize_after_messages=3,
        keep_recent_messages=1,
    )
    brain = ScriptedBrain()
    orch = AgentOrchestrator(
        guard=AuthGuard(OWNER_A),
        brain=brain,
        memory=store,
        memory_config=cfg,
    )

    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="u3"))

    # Last 3 stored messages are [a1, u2, a2]; leading assistant a1 must be trimmed.
    assert [(m.role, m.content) for m in brain.chat_calls[0].messages] == [
        ("user", "u2"),
        ("assistant", "a2"),
        ("user", "u3"),
    ]


async def test_summary_injected_into_system_prompt_only_when_present() -> None:
    store = InMemoryStore()
    brain = ScriptedBrain()
    orch = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain, memory=store)

    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="first"))
    assert brain.chat_calls[0].system_prompt is None

    await store.save_summary_and_prune(OWNER_A, "User builds drones.", prune_count=0)
    await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="second"))
    prompt = brain.chat_calls[1].system_prompt
    assert prompt is not None
    assert "User builds drones." in prompt


async def test_brain_failures_save_nothing() -> None:
    for brain, expected in (
        (ExplodingBrain(), ERROR_REPLY),
        (SlowBrain(delay_seconds=0.2), TIMEOUT_REPLY),
        (FakeBrain(reply="   "), ERROR_REPLY),
    ):
        store = InMemoryStore()
        orch = AgentOrchestrator(
            guard=AuthGuard(OWNER_A),
            brain=brain,
            memory=store,
            timeout_seconds=0.02,
        )
        reply = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="hello"))
        assert reply is not None
        assert reply.text == expected
        ctx = await store.get_context(OWNER_A)
        assert ctx.recent_messages == ()
        assert ctx.summary is None


async def test_memory_read_and_write_error_handling() -> None:
    brain = FakeBrain(reply="all good")
    spy_read = SpyMemoryStore(InMemoryStore(), fail_get=True)
    orch_read = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain, memory=spy_read)
    r_read = await orch_read.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="hi"))
    assert r_read is not None and r_read.text == ERROR_REPLY
    assert brain.calls == []

    spy_write = SpyMemoryStore(InMemoryStore(), fail_append=True)
    orch_write = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain, memory=spy_write)
    r_write = await orch_write.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="hi"))
    assert r_write is not None and r_write.text == "all good"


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


async def test_multi_tenant_isolation_and_clear_via_orchestrators(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(db_path=str(tmp_path / "shared.db"))
    await store.initialize()
    try:
        brain_a = ScriptedBrain()
        brain_b = ScriptedBrain()
        orch_a = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain_a, memory=store)
        orch_b = AgentOrchestrator(guard=AuthGuard(OWNER_B), brain=brain_b, memory=store)

        await orch_a.handle(IncomingMessage(user_id=OWNER_A, chat_id="ca", text="Alpha secret"))
        await orch_b.handle(IncomingMessage(user_id=OWNER_B, chat_id="cb", text="Beta secret"))
        await orch_b.handle(IncomingMessage(user_id=OWNER_B, chat_id="cb", text="Beta follow-up"))

        all_b_texts = [m.content for call in brain_b.chat_calls for m in call.messages]
        assert all("Alpha" not in text for text in all_b_texts)

        clear_reply = await orch_a.handle(
            IncomingMessage(user_id=OWNER_A, chat_id="ca", text="/clear")
        )
        assert clear_reply is not None
        assert clear_reply.text == CLEAR_REPLY
        assert len(brain_a.chat_calls) == 1  # /clear spent 0 brain calls

        assert (await store.get_context(OWNER_A)).recent_messages == ()
        assert len((await store.get_context(OWNER_B)).recent_messages) == 4

        # /clear on already empty user succeeds cleanly
        second_clear = await orch_a.handle(
            IncomingMessage(user_id=OWNER_A, chat_id="ca", text="/clear@VisionBot")
        )
        assert second_clear is not None and second_clear.text == CLEAR_REPLY
    finally:
        await store.close()


async def test_unauthorized_user_causes_zero_store_and_brain_calls() -> None:
    spy = SpyMemoryStore(InMemoryStore())
    brain = FakeBrain()
    orch = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain, memory=spy)

    reply = await orch.handle(IncomingMessage(user_id=STRANGER, chat_id="cs", text="steal history"))

    assert reply is not None and reply.text == UNAUTHORIZED_REPLY
    assert brain.calls == []
    assert spy.events == []


async def test_sqlite_orchestrator_continuity_across_bot_restart(tmp_path: Path) -> None:
    db_path = str(tmp_path / "bot.db")

    store1 = SQLiteMemoryStore(db_path=db_path)
    await store1.initialize()
    brain1 = ScriptedBrain()
    orch1 = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain1, memory=store1)
    await orch1.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="Remember code 42"))
    await store1.close()

    store2 = SQLiteMemoryStore(db_path=db_path)
    await store2.initialize()
    try:
        brain2 = ScriptedBrain()
        orch2 = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=brain2, memory=store2)
        await orch2.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="What is the code?"))

        assert [(m.role, m.content) for m in brain2.chat_calls[0].messages] == [
            ("user", "Remember code 42"),
            ("assistant", "Reply #1: Remember code 42"),
            ("user", "What is the code?"),
        ]
    finally:
        await store2.close()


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


async def test_clear_command_handles_storage_error_safely() -> None:
    spy = SpyMemoryStore(InMemoryStore(), fail_clear=True)
    orch = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=FakeBrain(), memory=spy)

    reply = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="/clear"))

    assert reply is not None
    assert reply.text == ERROR_REPLY
