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
from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from tests.fakes import (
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


async def test_clear_command_handles_storage_error_safely() -> None:
    spy = SpyMemoryStore(InMemoryStore(), fail_clear=True)
    orch = AgentOrchestrator(guard=AuthGuard(OWNER_A), brain=FakeBrain(), memory=spy)

    reply = await orch.handle(IncomingMessage(user_id=OWNER_A, chat_id="c1", text="/clear"))

    assert reply is not None
    assert reply.text == ERROR_REPLY
