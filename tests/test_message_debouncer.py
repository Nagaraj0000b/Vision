import asyncio
import warnings

import pytest
from pydantic import ValidationError

from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.message_debouncer import MessageDebouncer
from src.core.orchestrator import CLEAR_REPLY, UNAUTHORIZED_REPLY, AgentOrchestrator
from src.domain.config import DebounceConfig
from src.domain.messages import IncomingMessage
from tests.fakes import ScriptedBrain
from tests.retry_fakes import FakeChannel

OWNER_ID = "100001"
USER_B_ID = "200002"
STRANGER_ID = "999999"


class _MultiUserGuard(AuthGuard):
    def __init__(self, allowed_ids: set[str]) -> None:
        super().__init__(OWNER_ID)
        self._allowed = frozenset(allowed_ids)

    def is_allowed(self, user_id: str) -> bool:
        return user_id in self._allowed


def _wire(
    *,
    config: DebounceConfig | None = None,
    allowed_ids: set[str] | None = None,
    fail_typing: bool = False,
) -> tuple[ScriptedBrain, FakeChannel, MessageDebouncer]:
    guard: AuthGuard = (
        _MultiUserGuard(allowed_ids) if allowed_ids is not None else AuthGuard(OWNER_ID)
    )
    brain = ScriptedBrain()
    channel = FakeChannel(fail_typing=fail_typing)
    orch = AgentOrchestrator(
        guard=guard,
        brain=brain,
        memory=InMemoryStore(),
        channel=channel,
    )
    debouncer = MessageDebouncer(
        guard=guard,
        handler=orch.handle,
        channel=channel,
        config=config
        if config is not None
        else DebounceConfig(debounce_seconds=0.05, max_wait_seconds=0.2, max_buffered_messages=10),
    )
    return brain, channel, debouncer


def test_debounce_config_validation() -> None:
    default_cfg = DebounceConfig()
    assert default_cfg.enabled is True
    assert default_cfg.debounce_seconds == 1.5
    assert default_cfg.max_wait_seconds == 6.0
    assert default_cfg.max_buffered_messages == 10

    with pytest.raises(ValidationError):
        DebounceConfig(debounce_seconds=0.0)
    with pytest.raises(ValidationError):
        DebounceConfig(debounce_seconds=2.0, max_wait_seconds=1.0)
    with pytest.raises(ValidationError):
        DebounceConfig(max_buffered_messages=0)


async def test_burst_of_three_messages_coalesces_into_single_brain_call_and_reply() -> None:
    brain, channel, debouncer = _wire(fail_typing=True)

    t1 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="hey"))
    )
    await asyncio.sleep(0.01)
    t2 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="are you free"))
    )
    await asyncio.sleep(0.01)
    t3 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="need help"))
    )

    r1, r2, r3 = await asyncio.gather(t1, t2, t3)
    assert r1 is None
    assert r2 is None
    assert r3 is not None
    assert r3.text == "Reply #1: hey\nare you free\nneed help"
    assert len(brain.chat_calls) == 1
    assert brain.chat_calls[0].messages[-1].content == "hey\nare you free\nneed help"
    assert channel.typing_chats == ["501", "501", "501"]


async def test_max_buffered_messages_cap_triggers_immediate_flush() -> None:
    cfg = DebounceConfig(debounce_seconds=2.0, max_wait_seconds=5.0, max_buffered_messages=3)
    brain, _, debouncer = _wire(config=cfg)

    t1 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m1"))
    )
    await asyncio.sleep(0.005)
    t2 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m2"))
    )
    await asyncio.sleep(0.005)
    t3 = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="m3"))
    )

    r1, r2, r3 = await asyncio.wait_for(asyncio.gather(t1, t2, t3), timeout=0.3)
    assert r1 is None
    assert r2 is None
    assert r3 is not None
    assert r3.text == "Reply #1: m1\nm2\nm3"
    assert len(brain.chat_calls) == 1


async def test_max_wait_seconds_cap_flushes_under_continuous_messages() -> None:
    cfg = DebounceConfig(debounce_seconds=0.06, max_wait_seconds=0.09, max_buffered_messages=10)
    brain, _, debouncer = _wire(config=cfg)

    tasks: list[asyncio.Task[object]] = []
    for idx in range(1, 5):
        tasks.append(
            asyncio.create_task(
                debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text=f"msg{idx}"))
            )
        )
        await asyncio.sleep(0.03)

    results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=0.4)
    replies = [r for r in results if r is not None]
    assert len(replies) >= 1
    assert len(brain.chat_calls) >= 1
    combined = "\n".join(call.messages[-1].content for call in brain.chat_calls)
    assert combined == "msg1\nmsg2\nmsg3\nmsg4"


async def test_slash_commands_bypass_debounce_and_clear_drops_only_caller_buffer() -> None:
    cfg = DebounceConfig(debounce_seconds=0.08, max_wait_seconds=0.5, max_buffered_messages=10)
    brain, _, debouncer = _wire(config=cfg, allowed_ids={OWNER_ID, USER_B_ID})

    ping_reply = await asyncio.wait_for(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="/ping")),
        timeout=0.05,
    )
    assert ping_reply is not None
    assert ping_reply.text == "pong 🏓"

    user_a_task = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="draft A"))
    )
    user_b_task = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=USER_B_ID, chat_id="602", text="draft B"))
    )
    await asyncio.sleep(0.01)

    clear_reply = await debouncer.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="501", text="/clear")
    )
    assert clear_reply is not None
    assert clear_reply.text == CLEAR_REPLY

    res_a, res_b = await asyncio.gather(user_a_task, user_b_task)
    assert res_a is None
    assert res_b is not None
    assert res_b.text == "Reply #1: draft B"
    assert len(brain.chat_calls) == 1
    assert brain.chat_calls[0].user_id == USER_B_ID


async def test_unauthorized_stranger_allocates_nothing_and_spends_zero_brain_calls() -> None:
    brain, channel, debouncer = _wire()

    reply = await debouncer.handle(
        IncomingMessage(user_id=STRANGER_ID, chat_id="999", text="let me in")
    )

    assert reply is not None
    assert reply.text == UNAUTHORIZED_REPLY
    assert brain.chat_calls == []
    assert channel.typing_chats == []
    assert debouncer._buffers == {}
    assert debouncer._locks == {}


async def test_debounce_disabled_passes_through_directly() -> None:
    cfg = DebounceConfig(enabled=False, debounce_seconds=5.0, max_wait_seconds=10.0)
    brain, channel, debouncer = _wire(config=cfg)

    r1 = await asyncio.wait_for(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="first")),
        timeout=0.1,
    )
    r2 = await asyncio.wait_for(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="second")),
        timeout=0.1,
    )
    assert r1 is not None and r1.text == "Reply #1: first"
    assert r2 is not None and r2.text == "Reply #2: second"
    assert len(brain.chat_calls) == 2
    assert channel.typing_chats == ["501", "501"]


async def test_close_cancels_pending_timers_cleanly_with_zero_warnings() -> None:
    cfg = DebounceConfig(debounce_seconds=5.0, max_wait_seconds=10.0)
    brain, _, debouncer = _wire(config=cfg)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pending = asyncio.create_task(
            debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="unsent"))
        )
        await asyncio.sleep(0.01)
        assert OWNER_ID in debouncer._buffers
        await debouncer.close()
        result = await asyncio.wait_for(pending, timeout=0.1)

    assert result is None
    assert debouncer._buffers == {}
    assert brain.chat_calls == []
    assert caught == []


async def test_whitespace_ignored_and_clear_with_bot_mention_discards_buffer() -> None:
    cfg = DebounceConfig(debounce_seconds=0.1, max_wait_seconds=0.5)
    brain, channel, debouncer = _wire(config=cfg)

    assert (
        await debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="   ")) is None
    )
    assert debouncer._buffers == {}
    assert channel.typing_chats == []

    pending = asyncio.create_task(
        debouncer.handle(IncomingMessage(user_id=OWNER_ID, chat_id="501", text="partial"))
    )
    await asyncio.sleep(0.01)
    reply = await debouncer.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="501", text="/clear@VisionBot")
    )
    assert reply is not None and reply.text == CLEAR_REPLY
    assert await pending is None
    assert brain.chat_calls == []
