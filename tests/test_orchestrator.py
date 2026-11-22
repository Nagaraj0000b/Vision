import logging

import pytest

from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import (
    ERROR_REPLY,
    HELP_REPLY,
    TIMEOUT_REPLY,
    UNAUTHORIZED_REPLY,
    AgentOrchestrator,
)
from src.domain.messages import IncomingMessage
from tests.fakes import ExplodingBrain, FakeBrain, SlowBrain

OWNER_ID = "100001"
STRANGER_ID = "999999"


async def test_owner_text_routes_to_brain_and_replies() -> None:
    brain = FakeBrain(reply="Hi owner!")
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="hello there")
    )

    assert reply is not None
    assert reply.text == "Hi owner!"
    assert reply.chat_id == "chat-1"
    assert reply.user_id == OWNER_ID
    assert len(brain.calls) == 1
    assert brain.calls[0].user_id == OWNER_ID
    assert [m.content for m in brain.calls[0].messages] == ["hello there"]
    assert brain.calls[0].system_prompt is None


@pytest.mark.parametrize("text", ["hello", "/ping", "/model", "/clear"])
async def test_unauthorized_user_blocked_with_zero_brain_calls(
    text: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    brain = FakeBrain()
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    with caplog.at_level(logging.WARNING):
        reply = await orchestrator.handle(
            IncomingMessage(user_id=STRANGER_ID, chat_id="chat-2", text=text)
        )

    assert reply is not None
    assert reply.text == UNAUTHORIZED_REPLY
    assert reply.chat_id == "chat-2"
    assert brain.calls == []
    assert any(
        record.levelno == logging.WARNING and STRANGER_ID in record.getMessage()
        for record in caplog.records
    )


async def test_ping_replies_pong_without_brain() -> None:
    brain = FakeBrain()
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="/ping")
    )

    assert reply is not None
    assert reply.text == "pong 🏓"
    assert brain.calls == []


async def test_model_reports_active_provider_and_model_without_brain() -> None:
    brain = FakeBrain(provider="gemini", model_id="gemini-3.5-flash-lite")
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="/model")
    )

    assert reply is not None
    assert reply.text == "🧠 gemini · gemini-3.5-flash-lite"
    assert brain.calls == []


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("/start", HELP_REPLY),
        ("/unknown", HELP_REPLY),
        ("/ping@VisionBot", "pong 🏓"),
        ("/MODEL@VisionBot", "🧠 fake · fake-v1"),
    ],
)
async def test_unknown_command_returns_help_without_brain(
    command: str,
    expected: str,
) -> None:
    brain = FakeBrain()
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text=command)
    )

    assert reply is not None
    assert reply.text == expected
    assert brain.calls == []


async def test_brain_exception_returns_safe_message_no_traceback() -> None:
    secret_error = "upstream failed with AIzaFakeSecretKey1234567890abcdefghijk"
    brain = ExplodingBrain(error_message=secret_error)
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="tell me a joke")
    )

    assert reply is not None
    assert reply.text == ERROR_REPLY
    assert "Traceback" not in reply.text
    assert "upstream failed" not in reply.text
    assert "AIza" not in reply.text


async def test_brain_timeout_returns_safe_message() -> None:
    brain = SlowBrain(delay_seconds=0.2)
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
        timeout_seconds=0.02,
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="slow task")
    )

    assert reply is not None
    assert reply.text == TIMEOUT_REPLY


async def test_whitespace_only_message_returns_none_without_brain() -> None:
    brain = FakeBrain()
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="   \n\t  ")
    )

    assert reply is None
    assert brain.calls == []


async def test_brain_whitespace_reply_returns_safe_error() -> None:
    brain = FakeBrain(reply="   ")
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(OWNER_ID),
        brain=brain,
        memory=InMemoryStore(),
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id=OWNER_ID, chat_id="chat-1", text="hello")
    )

    assert reply is not None
    assert reply.text == ERROR_REPLY
