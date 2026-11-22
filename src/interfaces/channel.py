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
