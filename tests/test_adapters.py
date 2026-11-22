from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from aiogram.types import Chat, Message, User

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.adapters.channels.telegram_adapter import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    split_for_telegram,
    to_incoming,
)


class _StubModels:
    def __init__(self, response_text: str | None) -> None:
        self._response_text = response_text
        self.calls: list[tuple[str, str]] = []

    async def generate_content(self, *, model: str, contents: str) -> SimpleNamespace:
        self.calls.append((model, contents))
        return SimpleNamespace(text=self._response_text)


class _StubGenAIClient:
    def __init__(self, response_text: str | None) -> None:
        self.models = _StubModels(response_text)
        self.aio = SimpleNamespace(models=self.models)


async def test_mock_brain_adapter_echoes_and_exposes_metadata() -> None:
    adapter = MockBrainAdapter(model_id="mock-echo")

    response = await adapter.generate(user_id="100001", prompt="hello")

    assert response.provider == "mock"
    assert response.model_id == "mock-echo"
    assert response.text == "🤖 [mock-echo] You said: hello"


async def test_gemini_brain_adapter_maps_response_and_rejects_empty_text() -> None:
    stub_client = _StubGenAIClient(response_text="  Gemini reply  ")
    adapter = GeminiBrainAdapter(client=stub_client, model_id="gemini-3.5-flash-lite")

    response = await adapter.generate(user_id="100001", prompt="hi")

    assert response.provider == "gemini"
    assert response.model_id == "gemini-3.5-flash-lite"
    assert response.text == "Gemini reply"
    assert stub_client.models.calls == [("gemini-3.5-flash-lite", "hi")]

    empty_adapter = GeminiBrainAdapter(
        client=_StubGenAIClient(response_text="   "),
        model_id="gemini-3.5-flash-lite",
    )
    with pytest.raises(ValueError, match="empty response"):
        await empty_adapter.generate(user_id="100001", prompt="hi")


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
