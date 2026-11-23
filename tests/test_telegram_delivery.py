from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiogram import Bot
from aiogram.enums import ChatAction

from src.adapters.channels.telegram_adapter import (
    TELEGRAM_MAX_MESSAGE_LENGTH,
    TelegramChannelAdapter,
)
from src.domain.messages import OutgoingMessage


async def test_telegram_send_message_returns_first_message_id_and_chunks() -> None:
    bot = Bot(token="123456:fake-test-token")
    send_mock = AsyncMock(
        side_effect=[SimpleNamespace(message_id=501), SimpleNamespace(message_id=502)]
    )
    bot.send_message = send_mock  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        long_text = "a" * (TELEGRAM_MAX_MESSAGE_LENGTH + 10)
        msg_id = await adapter.send_message(
            OutgoingMessage(user_id="100001", chat_id="999", text=long_text)
        )
        assert msg_id == "501"
        assert send_mock.await_count == 2
        assert send_mock.await_args_list[0].kwargs["chat_id"] == 999
        assert len(send_mock.await_args_list[0].kwargs["text"]) == TELEGRAM_MAX_MESSAGE_LENGTH
        assert len(send_mock.await_args_list[1].kwargs["text"]) == 10
    finally:
        await bot.session.close()


async def test_telegram_send_message_returns_none_on_error() -> None:
    bot = Bot(token="123456:fake-test-token")
    bot.send_message = AsyncMock(side_effect=RuntimeError("network down"))  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        result = await adapter.send_message(
            OutgoingMessage(user_id="100001", chat_id="999", text="hello")
        )
        assert result is None
    finally:
        await bot.session.close()


async def test_telegram_edit_message_handles_overflow_and_failures() -> None:
    bot = Bot(token="123456:fake-test-token")
    edit_mock = AsyncMock()
    send_mock = AsyncMock(return_value=SimpleNamespace(message_id=600))
    bot.edit_message_text = edit_mock  # type: ignore[method-assign]
    bot.send_message = send_mock  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        long_text = "b" * (TELEGRAM_MAX_MESSAGE_LENGTH + 5)
        ok = await adapter.edit_message("999", "501", long_text)
        assert ok is True
        assert edit_mock.await_count == 1
        assert edit_mock.await_args is not None
        assert edit_mock.await_args.kwargs["chat_id"] == 999
        assert edit_mock.await_args.kwargs["message_id"] == 501
        assert send_mock.await_count == 1
        assert send_mock.await_args is not None
        assert send_mock.await_args.kwargs["text"] == "bbbbb"

        bot.edit_message_text = AsyncMock(side_effect=RuntimeError("message not modified"))  # type: ignore[method-assign]
        failed = await adapter.edit_message("999", "501", "same")
        assert failed is False
    finally:
        await bot.session.close()


async def test_telegram_send_typing_sends_chat_action_and_swallows_errors() -> None:
    bot = Bot(token="123456:fake-test-token")
    action_mock = AsyncMock()
    bot.send_chat_action = action_mock  # type: ignore[method-assign]
    adapter = TelegramChannelAdapter(token="unused", bot=bot)
    try:
        await adapter.send_typing("999")
        assert action_mock.await_count == 1
        assert action_mock.await_args is not None
        assert action_mock.await_args.kwargs["chat_id"] == 999
        assert action_mock.await_args.kwargs["action"] == ChatAction.TYPING

        bot.send_chat_action = AsyncMock(side_effect=RuntimeError("telegram unreachable"))  # type: ignore[method-assign]
        await adapter.send_typing("999")
    finally:
        await bot.session.close()
