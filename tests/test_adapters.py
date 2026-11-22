from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from aiogram.types import Chat, Message, User
from google.genai import types

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.adapters.channels.telegram_adapter import (
    BOT_COMMANDS,
    TELEGRAM_MAX_MESSAGE_LENGTH,
    split_for_telegram,
    to_incoming,
)
from src.domain.memory import ChatMessage

_T0 = datetime(2026, 11, 22, 12, 0, tzinfo=UTC)


class _StubModels:
    def __init__(self, response_text: str | None) -> None:
        self._response_text = response_text
        self.calls: list[tuple[str, list[types.Content], types.GenerateContentConfig | None]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig | None = None,
    ) -> SimpleNamespace:
        self.calls.append((model, contents, config))
        return SimpleNamespace(text=self._response_text)


class _StubGenAIClient:
    def __init__(self, response_text: str | None) -> None:
        self.models = _StubModels(response_text)
        self.aio = SimpleNamespace(models=self.models)


async def test_mock_brain_adapter_echoes_and_exposes_metadata() -> None:
    adapter = MockBrainAdapter(model_id="mock-echo")
    msgs = (
        ChatMessage(role="user", content="first", created_at=_T0),
        ChatMessage(role="assistant", content="ack", created_at=_T0),
        ChatMessage(role="user", content="hello", created_at=_T0),
    )

    response = await adapter.generate(user_id="100001", messages=msgs)
    assert response.provider == "mock"
    assert response.model_id == "mock-echo"
    assert response.text == "🤖 [mock-echo] You said: hello (history: 3 msgs, summary: no)"

    with_summary = await adapter.generate(
        user_id="100001",
        messages=msgs,
        system_prompt="earlier context",
    )
    assert with_summary.text == "🤖 [mock-echo] You said: hello (history: 3 msgs, summary: yes)"

    with pytest.raises(ValueError, match="messages"):
        await adapter.generate(user_id="100001", messages=())


async def test_gemini_brain_adapter_maps_roles_system_instruction_and_errors() -> None:
    stub_client = _StubGenAIClient(response_text="  Gemini reply  ")
    adapter = GeminiBrainAdapter(client=stub_client, model_id="gemini-3.5-flash-lite")
    msgs = (
        ChatMessage(role="user", content="hi", created_at=_T0),
        ChatMessage(role="assistant", content="hello", created_at=_T0),
        ChatMessage(role="user", content="how are you?", created_at=_T0),
    )

    response = await adapter.generate(
        user_id="100001",
        messages=msgs,
        system_prompt="Earlier summary text",
    )

    assert response.provider == "gemini"
    assert response.model_id == "gemini-3.5-flash-lite"
    assert response.text == "Gemini reply"
    assert len(stub_client.models.calls) == 1
    model, contents, config = stub_client.models.calls[0]
    assert model == "gemini-3.5-flash-lite"
    assert [c.role for c in contents] == ["user", "model", "user"]
    assert [c.parts[0].text for c in contents if c.parts] == ["hi", "hello", "how are you?"]
    assert config is not None
    assert config.system_instruction == "Earlier summary text"

    await adapter.generate(user_id="100001", messages=(msgs[0],))
    assert stub_client.models.calls[1][2] is None

    empty_adapter = GeminiBrainAdapter(
        client=_StubGenAIClient(response_text="   "),
        model_id="gemini-3.5-flash-lite",
    )
    with pytest.raises(ValueError, match="empty response"):
        await empty_adapter.generate(user_id="100001", messages=(msgs[0],))

    with pytest.raises(ValueError, match="messages"):
        await adapter.generate(user_id="100001", messages=())


def test_to_incoming_maps_text_message_and_ignores_non_text() -> None:
    text_msg = Message(
        message_id=1,
        date=datetime.now(UTC),
        chat=Chat(id=555, type="private"),
        from_user=User(id=100001, is_bot=False, first_name="Owner"),
        text="hello bot",
    )

    incoming = to_incoming(text_msg)
    assert incoming is not None
    assert incoming.user_id == "100001"
    assert incoming.chat_id == "555"
    assert incoming.text == "hello bot"

    non_text_msg = Message(
        message_id=2,
        date=datetime.now(UTC),
        chat=Chat(id=555, type="private"),
        from_user=User(id=100001, is_bot=False, first_name="Owner"),
    )
    assert to_incoming(non_text_msg) is None

    whitespace_msg = Message(
        message_id=3,
        date=datetime.now(UTC),
        chat=Chat(id=555, type="private"),
        from_user=User(id=100001, is_bot=False, first_name="Owner"),
        text="   ",
    )
    assert to_incoming(whitespace_msg) is None

    channel_post = Message(
        message_id=4,
        date=datetime.now(UTC),
        chat=Chat(id=555, type="channel"),
        text="post without from_user",
    )
    assert to_incoming(channel_post) is None


def test_brain_adapters_reject_empty_model_or_api_key() -> None:
    with pytest.raises(ValueError, match="model_id"):
        MockBrainAdapter(model_id="   ")

    with pytest.raises(ValueError, match="model_id"):
        GeminiBrainAdapter(client=_StubGenAIClient("ok"), model_id="  ")

    with pytest.raises(ValueError, match="api_key"):
        GeminiBrainAdapter.from_api_key(api_key="  ", model_id="gemini-3.5-flash-lite")


def test_split_for_telegram_handles_boundaries() -> None:
    assert split_for_telegram("") == []

    exact = "a" * TELEGRAM_MAX_MESSAGE_LENGTH
    assert split_for_telegram(exact) == [exact]

    over_by_one = "a" * (TELEGRAM_MAX_MESSAGE_LENGTH + 1)
    chunks = split_for_telegram(over_by_one)
    assert len(chunks) == 2
    assert len(chunks[0]) == TELEGRAM_MAX_MESSAGE_LENGTH
    assert len(chunks[1]) == 1

    with pytest.raises(ValueError, match="positive"):
        split_for_telegram("hi", limit=0)


def test_telegram_bot_commands_menu_includes_memory_and_clear() -> None:
    names = {cmd.command for cmd in BOT_COMMANDS}
    assert {"ping", "model", "memory", "forget", "clear", "help"} <= names
