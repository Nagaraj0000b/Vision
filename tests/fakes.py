import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage, ConversationContext
from src.domain.tools import ToolDefinition
from src.interfaces.memory import IMemoryStore


@dataclass(frozen=True)
class BrainCall:
    user_id: str
    messages: tuple[ChatMessage, ...]
    system_prompt: str | None


class FakeBrain:
    def __init__(
        self,
        reply: str = "hello from fake brain",
        provider: str = "fake",
        model_id: str = "fake-v1",
    ) -> None:
        self._reply = reply
        self._provider = provider
        self._model_id = model_id
        self.calls: list[BrainCall] = []

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        self.calls.append(BrainCall(user_id, tuple(messages), system_prompt))
        return BrainResponse(
            text=self._reply,
            provider=self._provider,
            model_id=self._model_id,
        )


class ExplodingBrain:
    def __init__(
        self,
        error_message: str = "boom AIzaFakeSecretKey1234567890abcdefghijk",
    ) -> None:
        self._error_message = error_message
        self.calls: list[BrainCall] = []

    @property
    def provider(self) -> str:
        return "exploding"

    @property
    def model_id(self) -> str:
        return "boom-v1"

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        self.calls.append(BrainCall(user_id, tuple(messages), system_prompt))
        raise RuntimeError(self._error_message)


class SlowBrain:
    def __init__(self, delay_seconds: float = 0.2) -> None:
        self._delay_seconds = delay_seconds
        self.calls: list[BrainCall] = []

    @property
    def provider(self) -> str:
        return "slow"

    @property
    def model_id(self) -> str:
        return "slow-v1"

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        self.calls.append(BrainCall(user_id, tuple(messages), system_prompt))
        await asyncio.sleep(self._delay_seconds)
        return BrainResponse(
            text="late reply",
            provider=self.provider,
            model_id=self.model_id,
        )


class ScriptedBrain:
    def __init__(
        self,
        chat_handler: Callable[[BrainCall], str] | None = None,
        summary_handler: Callable[[BrainCall], str] | None = None,
        summary_delay: float = 0.0,
    ) -> None:
        self._chat_handler = chat_handler
        self._summary_handler = summary_handler
        self._summary_delay = summary_delay
        self.chat_calls: list[BrainCall] = []
        self.summary_calls: list[BrainCall] = []

    @property
    def provider(self) -> str:
        return "scripted"

    @property
    def model_id(self) -> str:
        return "scripted-v1"

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        call = BrainCall(user_id, tuple(messages), system_prompt)
        is_summary = system_prompt is not None and "rolling summary" in system_prompt
        if is_summary:
            self.summary_calls.append(call)
            if self._summary_delay > 0:
                await asyncio.sleep(self._summary_delay)
            text = (
                self._summary_handler(call)
                if self._summary_handler is not None
                else f"Summary #{len(self.summary_calls)}"
            )
        else:
            self.chat_calls.append(call)
            text = (
                self._chat_handler(call)
                if self._chat_handler is not None
                else f"Reply #{len(self.chat_calls)}: {messages[-1].content}"
            )
        return BrainResponse(text=text, provider=self.provider, model_id=self.model_id)


class SpyMemoryStore:
    def __init__(
        self,
        inner: IMemoryStore,
        *,
        fail_get: bool = False,
        fail_append: bool = False,
        fail_clear: bool = False,
    ) -> None:
        self._inner = inner
        self.fail_get = fail_get
        self.fail_append = fail_append
        self.fail_clear = fail_clear
        self.events: list[str] = []

    async def initialize(self) -> None:
        self.events.append("initialize")
        await self._inner.initialize()

    async def append_messages(self, user_id: str, messages: Sequence[ChatMessage]) -> None:
        self.events.append(f"append:{user_id}:{len(messages)}")
        if self.fail_append:
            raise RuntimeError("disk full")
        await self._inner.append_messages(user_id, messages)

    async def get_context(
        self,
        user_id: str,
        limit: int | None = None,
    ) -> ConversationContext:
        self.events.append(f"get:{user_id}:{limit}")
        if self.fail_get:
            raise RuntimeError("db unavailable")
        return await self._inner.get_context(user_id, limit=limit)

    async def save_summary_and_prune(
        self,
        user_id: str,
        summary: str,
        prune_count: int,
    ) -> None:
        self.events.append(f"prune:{user_id}:{prune_count}")
        await self._inner.save_summary_and_prune(user_id, summary, prune_count)

    async def clear_history(self, user_id: str) -> None:
        self.events.append(f"clear:{user_id}")
        if self.fail_clear:
            raise RuntimeError("clear failed")
        await self._inner.clear_history(user_id)

    async def close(self) -> None:
        self.events.append("close")
        await self._inner.close()
