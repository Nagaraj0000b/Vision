import math
from dataclasses import dataclass
from typing import Any

import pytest

from src.adapters.brains.gemini_decision_adapter import GeminiDecisionAdapter
from src.adapters.brains.gemini_embedder import GeminiEmbedder
from src.adapters.brains.mock_decision_adapter import MockDecisionAdapter
from src.adapters.brains.mock_embedder import MockEmbedder
from src.adapters.storage.in_memory_fact_store import InMemoryFactStore
from src.domain.memory import DecisionVerdict


@dataclass
class _FakeEmbedding:
    values: list[float] | None


@dataclass
class _FakeEmbedResponse:
    embeddings: list[_FakeEmbedding] | None


class _FakeAsyncEmbedModels:
    def __init__(self, values: list[float] | None) -> None:
        self._values = values
        self.calls: list[dict[str, Any]] = []

    async def embed_content(
        self,
        *,
        model: str,
        contents: str,
        config: Any = None,
    ) -> _FakeEmbedResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._values is None:
            return _FakeEmbedResponse(embeddings=[])
        return _FakeEmbedResponse(embeddings=[_FakeEmbedding(values=self._values)])


class _FakeEmbedClient:
    def __init__(self, values: list[float] | None) -> None:
        self.models = _FakeAsyncEmbedModels(values)

    @property
    def aio(self) -> "_FakeEmbedClient":
        return self


@dataclass
class _FakeNoulAnswer:
    type: str
    noul: float
    confidence: float


@dataclass
class _FakeDecisionResponse:
    answers: dict[str, Any] | None


class _FakeAsyncDecisions:
    def __init__(self, response: _FakeDecisionResponse) -> None:
        self._response = response
        self.calls: list[dict[str, Any]] = []

    async def create(
        self,
        *,
        input: Any,
        model: str,
        questions: Any,
    ) -> _FakeDecisionResponse:
        self.calls.append({"input": input, "model": model, "questions": questions})
        return self._response


class _FakeDecisionClient:
    def __init__(self, response: _FakeDecisionResponse) -> None:
        self.decisions = _FakeAsyncDecisions(response)

    @property
    def aio(self) -> "_FakeDecisionClient":
        return self


async def test_gemini_embedder_sets_task_type_dims_and_l2_normalizes() -> None:
    raw = [3.0, 4.0] + [0.0] * 6
    client = _FakeEmbedClient(values=raw)
    embedder = GeminiEmbedder(client=client, model_id="gemini-embedding-2", dimensions=8)

    doc_vec = await embedder.embed_document("  User drinks espresso  ")
    query_vec = await embedder.embed_query("coffee preference")

    assert len(doc_vec) == 8
    assert math.isclose(doc_vec[0], 0.6, rel_tol=1e-6)
    assert math.isclose(doc_vec[1], 0.8, rel_tol=1e-6)
    assert math.isclose(sum(v * v for v in query_vec), 1.0, rel_tol=1e-6)

    assert client.models.calls[0]["model"] == "gemini-embedding-2"
    assert client.models.calls[0]["contents"] == "User drinks espresso"
    assert client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert client.models.calls[0]["config"].output_dimensionality == 8
    assert client.models.calls[1]["config"].task_type == "RETRIEVAL_QUERY"


async def test_gemini_embedder_rejects_empty_or_mismatched_embeddings() -> None:
    empty_embedder = GeminiEmbedder(client=_FakeEmbedClient(values=None), dimensions=8)
    with pytest.raises(ValueError, match="no embedding"):
        await empty_embedder.embed_document("hello")

    wrong_dim = GeminiEmbedder(client=_FakeEmbedClient(values=[1.0, 2.0]), dimensions=8)
    with pytest.raises(ValueError, match="Expected 8-dim"):
        await wrong_dim.embed_query("hello")


async def test_mock_embedder_is_deterministic_and_unit_normalized() -> None:
    embedder = MockEmbedder(dimensions=32)
    v1 = await embedder.embed_document("I love Python and SQLite")
    v2 = await embedder.embed_query("I love Python and SQLite")
    assert v1 == v2
    assert len(v1) == 32
    assert math.isclose(sum(x * x for x in v1), 1.0, rel_tol=1e-6)


async def test_gemini_decision_adapter_parses_noul_verdict() -> None:
    resp = _FakeDecisionResponse(
        answers={"q1": _FakeNoulAnswer(type="noul", noul=0.88, confidence=0.88)}
    )
    client = _FakeDecisionClient(response=resp)
    adapter = GeminiDecisionAdapter(client=client, model_id="gemini-decision-1")

    verdict = await adapter.decide_yes_no("I live in Austin", "Is this a lasting fact?")
    assert verdict == DecisionVerdict(answer=True, confidence=0.88)
    assert client.decisions.calls[0]["model"] == "gemini-decision-1"
    assert client.decisions.calls[0]["questions"]["q1"]["type"] == "noul"


async def test_gemini_decision_adapter_handles_false_verdict_and_missing_answer() -> None:
    false_client = _FakeDecisionClient(
        _FakeDecisionResponse(
            answers={"q1": _FakeNoulAnswer(type="noul", noul=0.12, confidence=0.88)}
        )
    )
    verdict = await GeminiDecisionAdapter(client=false_client).decide_yes_no("ok thanks", "Save?")
    assert verdict == DecisionVerdict(answer=False, confidence=0.88)

    empty_client = _FakeDecisionClient(_FakeDecisionResponse(answers=None))
    with pytest.raises(ValueError, match="no answer"):
        await GeminiDecisionAdapter(client=empty_client).decide_yes_no("ok", "Save?")


async def test_mock_decision_adapter_and_in_memory_fact_store() -> None:
    decision = MockDecisionAdapter()
    assert (await decision.decide_yes_no("I prefer dark mode", "Save?")).answer is True
    assert (await decision.decide_yes_no("ok thanks", "Save?")).answer is False

    store = InMemoryFactStore(embedding_dims=8)
    embedder = MockEmbedder(dimensions=8)
    vec = await embedder.embed_document("Prefers dark mode")
    fact = await store.add_fact("u1", "Prefers dark mode", "preference", vec)
    hits = await store.hybrid_search("u1", "dark mode", vec, top_k=3)
    assert len(hits) == 1
    assert hits[0].fact.id == fact.id
    assert hits[0].source == "hybrid"
    assert await store.delete_fact("u2", fact.id) is False
    assert await store.delete_fact("u1", fact.id) is True


def test_gemini_decision_adapter_from_api_key_sets_v1beta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []
    fake_client = _FakeDecisionClient(_FakeDecisionResponse(answers=None))

    def _fake_genai_client(*, api_key: str, http_options: dict[str, str]) -> _FakeDecisionClient:
        captured.append({"api_key": api_key, "http_options": http_options})
        return fake_client

    monkeypatch.setattr(
        "src.adapters.brains.gemini_decision_adapter.genai.Client",
        _fake_genai_client,
    )
    adapter = GeminiDecisionAdapter.from_api_key(
        api_key="fake-gemini-key",
        model_id="gemini-decision-1",
    )
    assert adapter._client is fake_client
    assert captured == [
        {
            "api_key": "fake-gemini-key",
            "http_options": {"api_version": "v1beta"},
        }
    ]
