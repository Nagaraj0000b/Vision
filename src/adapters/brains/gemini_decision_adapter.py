from collections.abc import Mapping
from typing import Any, Protocol, Self

from google import genai

from src.domain.memory import DecisionVerdict

_QUESTION_KEY = "q1"


class _DecisionAnswer(Protocol):
    @property
    def type(self) -> str: ...

    @property
    def noul(self) -> float: ...

    @property
    def confidence(self) -> float: ...


class _DecisionResponse(Protocol):
    @property
    def answers(self) -> Mapping[str, Any] | None: ...


class _AsyncDecisions(Protocol):
    async def create(
        self,
        *,
        input: Any,
        model: str,
        questions: Mapping[str, Any],
    ) -> _DecisionResponse: ...


class _AsyncDecisionClient(Protocol):
    @property
    def decisions(self) -> _AsyncDecisions: ...


class GenAIDecisionClient(Protocol):
    """Minimal structural protocol for ``google.genai.Client`` Decisions API."""

    @property
    def aio(self) -> _AsyncDecisionClient:
        """Return the async client namespace."""
        ...


class GeminiDecisionAdapter:
    """Async ``IDecisionEngine`` backed by ``google-genai`` ``v1beta`` Decisions API."""

    def __init__(
        self,
        client: GenAIDecisionClient,
        model_id: str = "gemini-decision-1",
    ) -> None:
        """Initialize the decision adapter with an injected GenAI client and model."""
        if not model_id.strip():
            raise ValueError("model_id must not be empty")
        self._client = client
        self._model_id = model_id

    @classmethod
    def from_api_key(
        cls,
        api_key: str,
        model_id: str = "gemini-decision-1",
    ) -> Self:
        """Construct a ``GeminiDecisionAdapter`` from a raw Gemini API key."""
        if not api_key.strip():
            raise ValueError("api_key must not be empty")
        client: GenAIDecisionClient = genai.Client(
            api_key=api_key,
            http_options={"api_version": "v1beta"},
        )
        return cls(client=client, model_id=model_id)

    @property
    def provider(self) -> str:
        """Return ``'gemini'``."""
        return "gemini"

    async def decide_yes_no(self, context: str, question: str) -> DecisionVerdict:
        """Evaluate a binary ``noul`` decision question against ``context``."""
        cleaned_context = context.strip()
        cleaned_question = question.strip()
        if not cleaned_context:
            raise ValueError("context must not be empty")
        if not cleaned_question:
            raise ValueError("question must not be empty")

        response = await self._client.aio.decisions.create(
            model=self._model_id,
            input=cleaned_context,
            questions={
                _QUESTION_KEY: {
                    "type": "noul",
                    "instructions": cleaned_question,
                }
            },
        )
        answers = response.answers
        if not answers or _QUESTION_KEY not in answers:
            raise ValueError("Gemini Decisions API returned no answer for question")

        answer = answers[_QUESTION_KEY]
        if getattr(answer, "type", None) != "noul":
            raise ValueError(f"Unexpected decision answer type: {getattr(answer, 'type', None)!r}")

        noul_prob = float(answer.noul)
        confidence = max(0.0, min(1.0, float(answer.confidence)))
        return DecisionVerdict(answer=noul_prob >= 0.5, confidence=confidence)
