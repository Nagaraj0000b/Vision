from typing import Protocol, Self

from google import genai

from src.domain.brain import BrainResponse


class _GenerateContentResult(Protocol):
    @property
    def text(self) -> str | None: ...


class _AsyncModels(Protocol):
    async def generate_content(
        self,
        *,
        model: str,
        contents: str,
    ) -> _GenerateContentResult: ...


class _AsyncClient(Protocol):
    @property
    def models(self) -> _AsyncModels: ...


class GenAIClient(Protocol):
    """Minimal structural protocol for ``google.genai.Client``."""

    @property
    def aio(self) -> _AsyncClient:
        """Return the async client namespace."""
        ...


class GeminiBrainAdapter:
    """Async ``IChatBrain`` adapter backed by the official ``google-genai`` SDK."""

    def __init__(self, client: GenAIClient, model_id: str) -> None:
        """Initialize the adapter with an injected GenAI client and model ID."""
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        self._client = client
        self._model_id = model_id

    @classmethod
    def from_api_key(cls, api_key: str, model_id: str) -> Self:
        """Construct a ``GeminiBrainAdapter`` from a raw Gemini API key."""
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        client: GenAIClient = genai.Client(api_key=api_key)
        return cls(client=client, model_id=model_id)

    @property
    def provider(self) -> str:
        """Return ``'gemini'``."""
        return "gemini"

    @property
    def model_id(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._model_id

    async def generate(self, user_id: str, prompt: str) -> BrainResponse:
        """Generate a text response asynchronously using ``client.aio.models.generate_content``."""
        _ = user_id
        result = await self._client.aio.models.generate_content(
            model=self._model_id,
            contents=prompt,
        )
        text = (result.text or "").strip()
        if not text:
            raise ValueError("Gemini returned an empty response")
        return BrainResponse(
            text=text,
            provider=self.provider,
            model_id=self._model_id,
        )
