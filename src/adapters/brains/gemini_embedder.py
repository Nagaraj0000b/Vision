import math
from collections.abc import Sequence
from typing import Protocol, Self

from google import genai
from google.genai import types

_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
_TASK_QUERY = "RETRIEVAL_QUERY"


class _ContentEmbedding(Protocol):
    @property
    def values(self) -> Sequence[float] | None: ...


class _EmbedContentResponse(Protocol):
    @property
    def embeddings(self) -> Sequence[_ContentEmbedding] | None: ...


class _AsyncEmbedModels(Protocol):
    async def embed_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.EmbedContentConfig | None = None,
    ) -> _EmbedContentResponse: ...


class _AsyncEmbedClient(Protocol):
    @property
    def models(self) -> _AsyncEmbedModels: ...


class GenAIEmbedClient(Protocol):
    """Minimal structural protocol for ``google.genai.Client`` embeddings."""

    @property
    def aio(self) -> _AsyncEmbedClient:
        """Return the async client namespace."""
        ...


def _l2_normalize(values: Sequence[float]) -> tuple[float, ...]:
    """Return a unit-length L2-normalized tuple of floats."""
    norm = math.sqrt(sum(v * v for v in values))
    if norm <= 0.0:
        raise ValueError("Cannot L2-normalize a zero-magnitude embedding vector")
    return tuple(float(v) / norm for v in values)


class GeminiEmbedder:
    """Async ``IEmbedder`` adapter backed by ``google-genai`` ``embed_content``."""

    def __init__(
        self,
        client: GenAIEmbedClient,
        model_id: str = "gemini-embedding-2",
        dimensions: int = 768,
    ) -> None:
        """Initialize the embedder with an injected GenAI client, model, and dims."""
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._client = client
        self._model_id = model_id
        self._dimensions = dimensions

    @classmethod
    def from_api_key(
        cls,
        api_key: str,
        model_id: str = "gemini-embedding-2",
        dimensions: int = 768,
    ) -> Self:
        """Construct a ``GeminiEmbedder`` from a raw Gemini API key."""
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        client: GenAIEmbedClient = genai.Client(api_key=api_key)
        return cls(client=client, model_id=model_id, dimensions=dimensions)

    @property
    def provider(self) -> str:
        """Return ``'gemini'``."""
        return "gemini"

    @property
    def dimensions(self) -> int:
        """Return the configured output embedding dimensionality."""
        return self._dimensions

    async def embed_document(self, text: str) -> tuple[float, ...]:
        """Embed a single document/fact string with ``RETRIEVAL_DOCUMENT``."""
        return await self._embed_single(text, task_type=_TASK_DOCUMENT)

    async def embed_query(self, text: str) -> tuple[float, ...]:
        """Embed a single search query string with ``RETRIEVAL_QUERY``."""
        return await self._embed_single(text, task_type=_TASK_QUERY)

    async def _embed_single(self, text: str, *, task_type: str) -> tuple[float, ...]:
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("text to embed must not be empty")

        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self._dimensions,
        )
        response = await self._client.aio.models.embed_content(
            model=self._model_id,
            contents=cleaned,
            config=config,
        )
        embeddings = response.embeddings
        if not embeddings or embeddings[0].values is None:
            raise ValueError("Gemini embed_content returned no embedding values")

        values = embeddings[0].values
        if len(values) != self._dimensions:
            raise ValueError(
                f"Expected {self._dimensions}-dim embedding, got {len(values)}"
            )
        return _l2_normalize(values)
