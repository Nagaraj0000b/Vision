from collections.abc import Awaitable, Callable
from typing import Protocol

from src.domain.messages import IncomingMessage, OutgoingMessage

MessageHandler = Callable[[IncomingMessage], Awaitable[OutgoingMessage | None]]


class IMessagingChannel(Protocol):
    """Contract for inbound/outbound messaging transport adapters."""

    async def run(self, handler: MessageHandler) -> None:
        """Start receiving messages and dispatch each to ``handler`` until stopped."""
        ...

    async def stop(self) -> None:
        """Gracefully stop the channel transport and release resources."""
        ...

    async def send_message(self, message: OutgoingMessage) -> str | None:
        """Proactively send ``message`` and return its platform message ID, or ``None`` on error."""
        ...

    async def edit_message(self, chat_id: str, message_id: str, text: str) -> bool:
        """Edit an existing message in ``chat_id``, returning ``False`` gracefully on error."""
        ...

    async def send_typing(self, chat_id: str) -> None:
        """Send a best-effort 'typing...' indicator to ``chat_id``, swallowing errors."""
        ...
