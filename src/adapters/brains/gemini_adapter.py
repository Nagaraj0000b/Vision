from collections.abc import Sequence
from typing import Protocol, Self

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from src.domain.brain import BrainResponse
from src.domain.errors import BrainError, PermanentBrainError, TransientBrainError
from src.domain.memory import ChatMessage, ChatRole

_GEMINI_ROLE_MAP: dict[ChatRole, str] = {
    "user": "user",
    "assistant": "model",
}

_TRANSIENT_CLIENT_CODES = frozenset({408, 429})

_NETWORK_ERROR_TYPES: tuple[type[BaseException], ...]
try:
    import httpx2

    _NETWORK_ERROR_TYPES = (TimeoutError, ConnectionError, OSError, httpx2.TransportError)
except ImportError:
    _NETWORK_ERROR_TYPES = (TimeoutError, ConnectionError, OSError)


def translate_genai_error(exc: Exception) -> BrainError:
    """Map a ``google-genai`` or transport exception into a safe domain ``BrainError``."""
    if isinstance(exc, BrainError):
        return exc

    if isinstance(exc, genai_errors.ServerError):
        code = exc.code if isinstance(exc.code, int) else 500
        return TransientBrainError(f"gemini:{code}", status_code=code)

    if isinstance(exc, genai_errors.ClientError):
        code = exc.code if isinstance(exc.code, int) else 400
        if code in _TRANSIENT_CLIENT_CODES:
            return TransientBrainError(f"gemini:{code}", status_code=code)
        return PermanentBrainError(f"gemini:{code}", status_code=code)

    if isinstance(exc, genai_errors.APIError):
        code = exc.code if isinstance(exc.code, int) else None
        if code is not None and (code >= 500 or code in _TRANSIENT_CLIENT_CODES):
            return TransientBrainError(f"gemini:{code}", status_code=code)
        label = f"gemini:{code}" if code is not None else "gemini:api_error"
        return PermanentBrainError(label, status_code=code)

    if isinstance(exc, _NETWORK_ERROR_TYPES):
        return TransientBrainError(f"gemini:network:{type(exc).__name__}")

    return PermanentBrainError(f"gemini:error:{type(exc).__name__}")


class _GenerateContentResult(Protocol):
    @property
    def text(self) -> str | None: ...


class _AsyncModels(Protocol):
    async def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig | None = None,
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

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
    ) -> BrainResponse:
        """Generate a multi-turn response via ``client.aio.models.generate_content``."""
        _ = user_id
        if not messages:
            raise ValueError("messages must not be empty")

        contents = [
            types.Content(
                role=_GEMINI_ROLE_MAP[msg.role],
                parts=[types.Part.from_text(text=msg.content)],
            )
            for msg in messages
        ]
        config = (
            types.GenerateContentConfig(system_instruction=system_prompt)
            if system_prompt
            else None
        )
        try:
            result = await self._client.aio.models.generate_content(
                model=self._model_id,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise translate_genai_error(exc) from exc

        text = (result.text or "").strip()
        if not text:
            raise ValueError("Gemini returned an empty response")
        return BrainResponse(
            text=text,
            provider=self.provider,
            model_id=self._model_id,
        )
