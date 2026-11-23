import logging

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatAction, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import BotCommand, Message

from src.adapters.channels.telegram_formatter import format_for_telegram
from src.adapters.channels.telegram_html_splitter import (
    TELEGRAM_MAX_MESSAGE_LENGTH as TELEGRAM_MAX_MESSAGE_LENGTH,
)
from src.domain.messages import IncomingMessage, OutgoingMessage
from src.interfaces.channel import MessageHandler

logger = logging.getLogger(__name__)

BOT_COMMANDS: tuple[BotCommand, ...] = (
    BotCommand(command="ping", description="Check bot health"),
    BotCommand(command="model", description="Show active brain and model"),
    BotCommand(command="prefs", description="View or update your personal preferences"),
    BotCommand(command="memory", description="List your saved long-term memories"),
    BotCommand(command="forget", description="Delete a saved memory (/forget <id|all>)"),
    BotCommand(command="clear", description="Clear short-term conversation history"),
    BotCommand(command="help", description="Show available commands"),
)


def to_incoming(message: Message) -> IncomingMessage | None:
    """Convert an aiogram ``Message`` into an ``IncomingMessage``, or ``None`` if non-text."""
    if message.from_user is None or message.text is None:
        return None
    if not message.text.strip():
        return None
    return IncomingMessage(
        user_id=str(message.from_user.id),
        chat_id=str(message.chat.id),
        text=message.text,
    )


def split_for_telegram(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> list[str]:
    """Split plain ``text`` into chunks of at most ``limit`` characters for Telegram delivery."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not text:
        return []
    return [text[i : i + limit] for i in range(0, len(text), limit)]


class TelegramChannelAdapter:
    """Thin ``aiogram`` v3 long-polling adapter implementing ``IMessagingChannel``."""

    def __init__(self, token: str, bot: Bot | None = None) -> None:
        """Initialize the Telegram bot and dispatcher using ``token`` (or injected ``bot``)."""
        self._bot = bot if bot is not None else Bot(token=token)
        self._dispatcher = Dispatcher()

    async def run(self, handler: MessageHandler) -> None:
        """Start long polling and dispatch incoming text messages to ``handler``."""
        router = Router()

        @router.message(F.text)
        async def _on_text_message(message: Message) -> None:
            incoming = to_incoming(message)
            if incoming is None:
                return
            outgoing = await handler(incoming)
            if outgoing is None:
                return
            try:
                await self._answer_formatted(message, outgoing.text)
            except Exception:
                logger.exception("Failed to send Telegram reply to chat_id=%s", outgoing.chat_id)

        self._dispatcher.include_router(router)
        try:
            try:
                await self._bot.set_my_commands(list(BOT_COMMANDS))
            except Exception:
                logger.warning("Failed to register Telegram bot commands menu", exc_info=True)
            await self._dispatcher.start_polling(self._bot)
        finally:
            await self._bot.session.close()

    async def stop(self) -> None:
        """Stop polling and close the underlying bot HTTP session."""
        await self._dispatcher.stop_polling()
        await self._bot.session.close()

    async def send_message(self, message: OutgoingMessage) -> str | None:
        """Proactively send HTML-formatted ``message`` to Telegram with plain-text fallback."""
        html_chunks = format_for_telegram(message.text)
        if not html_chunks:
            return None
        try:
            chat_id = int(message.chat_id)
            return await self._send_chunks(chat_id, html_chunks, message.text)
        except Exception:
            logger.exception(
                "Failed to send proactive Telegram message to chat_id=%s",
                message.chat_id,
            )
            return None

    async def edit_message(self, chat_id: str, message_id: str, text: str) -> bool:
        """Edit an existing Telegram message with HTML formatting; overflow chunks are sent."""
        html_chunks = format_for_telegram(text)
        if not html_chunks:
            return False
        try:
            target_chat_id = int(chat_id)
            target_msg_id = int(message_id)
            try:
                await self._bot.edit_message_text(
                    chat_id=target_chat_id,
                    message_id=target_msg_id,
                    text=html_chunks[0],
                    parse_mode=ParseMode.HTML,
                )
                for extra in html_chunks[1:]:
                    await self._send_single_html_or_plain(target_chat_id, extra)
            except TelegramBadRequest:
                logger.warning(
                    "Telegram HTML edit rejected for chat_id=%s; falling back to plain text",
                    chat_id,
                )
                plain_chunks = split_for_telegram(text)
                await self._bot.edit_message_text(
                    chat_id=target_chat_id,
                    message_id=target_msg_id,
                    text=plain_chunks[0],
                )
                for extra in plain_chunks[1:]:
                    await self._bot.send_message(chat_id=target_chat_id, text=extra)
            return True
        except Exception:
            logger.warning(
                "Failed to edit Telegram message_id=%s in chat_id=%s",
                message_id,
                chat_id,
                exc_info=True,
            )
            return False

    async def send_typing(self, chat_id: str) -> None:
        """Send a best-effort Telegram ``typing...`` indicator, swallowing errors."""
        try:
            await self._bot.send_chat_action(
                chat_id=int(chat_id),
                action=ChatAction.TYPING,
            )
        except Exception:
            logger.warning(
                "Failed to send Telegram typing indicator to chat_id=%s",
                chat_id,
                exc_info=True,
            )

    async def _answer_formatted(self, message: Message, raw_text: str) -> None:
        html_chunks = format_for_telegram(raw_text)
        if not html_chunks:
            return
        try:
            for chunk in html_chunks:
                await message.answer(chunk, parse_mode=ParseMode.HTML)
        except TelegramBadRequest:
            logger.warning("Telegram HTML answer rejected; falling back to plain text")
            for chunk in split_for_telegram(raw_text):
                await message.answer(chunk)

    async def _send_chunks(
        self,
        chat_id: int,
        html_chunks: list[str],
        raw_text: str,
    ) -> str | None:
        first_id: str | None = None
        try:
            for chunk in html_chunks:
                sent = await self._bot.send_message(
                    chat_id=chat_id,
                    text=chunk,
                    parse_mode=ParseMode.HTML,
                )
                if first_id is None:
                    first_id = str(sent.message_id)
            return first_id
        except TelegramBadRequest:
            logger.warning(
                "Telegram HTML send rejected for chat_id=%s; falling back to plain text",
                chat_id,
            )
            first_id = None
            for chunk in split_for_telegram(raw_text):
                sent = await self._bot.send_message(chat_id=chat_id, text=chunk)
                if first_id is None:
                    first_id = str(sent.message_id)
            return first_id

    async def _send_single_html_or_plain(self, chat_id: int, html_chunk: str) -> None:
        try:
            await self._bot.send_message(
                chat_id=chat_id,
                text=html_chunk,
                parse_mode=ParseMode.HTML,
            )
        except TelegramBadRequest:
            await self._bot.send_message(chat_id=chat_id, text=html_chunk)
