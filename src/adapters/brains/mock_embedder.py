import hashlib
import math
import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class MockEmbedder:
    """Deterministic offline ``IEmbedder`` producing L2-normalized hashed vectors."""

    def __init__(self, dimensions: int = 768) -> None:
        """Initialize the mock embedder with fixed output dimensionality."""
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions

    @property
    def provider(self) -> str:
        """Return ``'mock'``."""
        return "mock"

    @property
    def dimensions(self) -> int:
        """Return the configured vector dimensionality."""
        return self._dimensions

    async def embed_document(self, text: str) -> tuple[float, ...]:
        """Deterministically embed ``text`` as a document vector."""
        return self._hash_embed(text)

    async def embed_query(self, text: str) -> tuple[float, ...]:
        """Deterministically embed ``text`` as a query vector."""
        return self._hash_embed(text)

    def _hash_embed(self, text: str) -> tuple[float, ...]:
        cleaned = text.strip().lower()
        if not cleaned:
            raise ValueError("text to embed must not be empty")

        tokens = _TOKEN_RE.findall(cleaned)
        features = list(tokens)
        for token in tokens:
            if len(token) >= 4:
                for idx in range(len(token) - 2):
                    features.append(token[idx : idx + 3])
        if not features:
            features = [cleaned]

        vec = [0.0] * self._dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 0.0:
            vec[0] = 1.0
            return tuple(vec)
        return tuple(v / norm for v in vec)
