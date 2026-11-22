import logging

from aiogram import Bot, Dispatcher, F, Router
from aiogram.types import Message

from src.domain.messages import IncomingMessage
from src.interfaces.channel import MessageHandler

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096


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
    """Split ``text`` into chunks of at most ``limit`` characters for Telegram delivery."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    if not text:
        return []
    return [text[i : i + limit] for i in range(0, len(text), limit)]


class TelegramChannelAdapter:
    """Thin ``aiogram`` v3 long-polling adapter implementing ``IMessagingChannel``."""

    def __init__(self, token: str) -> None:
        """Initialize the Telegram bot and dispatcher using ``token``."""
        self._bot = Bot(token=token)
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
                for chunk in split_for_telegram(outgoing.text):
                    await message.answer(chunk)
            except Exception:
                logger.exception("Failed to send Telegram reply to chat_id=%s", outgoing.chat_id)

        self._dispatcher.include_router(router)
        try:
            await self._dispatcher.start_polling(self._bot)
        finally:
            await self._bot.session.close()

    async def stop(self) -> None:
        """Stop polling and close the underlying bot HTTP session."""
        await self._dispatcher.stop_polling()
        await self._bot.session.close()
