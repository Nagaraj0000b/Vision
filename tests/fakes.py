import asyncio

from src.domain.brain import BrainResponse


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
        self.calls: list[tuple[str, str]] = []

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_id(self) -> str:
        return self._model_id

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        self.calls.append((user_id, prompt))
        return BrainResponse(
            text=self._reply,
            provider=self._provider,
            model_id=self._model_id,
        )


class ExplodingBrain:
    def __init__(self, error_message: str = "boom AIzaFakeSecretKey1234567890abcdefghijk") -> None:
        self._error_message = error_message
        self.calls: list[tuple[str, str]] = []

    @property
    def provider(self) -> str:
        return "exploding"

    @property
    def model_id(self) -> str:
        return "boom-v1"

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        self.calls.append((user_id, prompt))
        raise RuntimeError(self._error_message)


class SlowBrain:
    def __init__(self, delay_seconds: float = 0.2) -> None:
        self._delay_seconds = delay_seconds
        self.calls: list[tuple[str, str]] = []

    @property
    def provider(self) -> str:
        return "slow"

    @property
    def model_id(self) -> str:
        return "slow-v1"

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        self.calls.append((user_id, prompt))
        await asyncio.sleep(self._delay_seconds)
        return BrainResponse(
            text="late reply",
            provider=self.provider,
            model_id=self.model_id,
        )
