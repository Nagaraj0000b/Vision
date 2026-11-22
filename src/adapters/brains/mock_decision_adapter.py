import re

from src.domain.memory import DecisionVerdict

_PERSONAL_FACT_PATTERNS = (
    re.compile(r"\bi\s+(am|live|work|prefer|like|love|hate|use|want|plan)\b", re.IGNORECASE),
    re.compile(r"\bmy\s+(name|job|role|goal|favorite|timezone|city|dog|cat)\b", re.IGNORECASE),
    re.compile(r"\bremember\s+that\b", re.IGNORECASE),
)


class MockDecisionAdapter:
    """Deterministic offline ``IDecisionEngine`` for testing and local runs."""

    def __init__(self, fixed_verdict: DecisionVerdict | None = None) -> None:
        """Initialize with an optional fixed verdict or built-in heuristic."""
        self._fixed_verdict = fixed_verdict

    @property
    def provider(self) -> str:
        """Return ``'mock'``."""
        return "mock"

    async def decide_yes_no(self, context: str, question: str) -> DecisionVerdict:
        """Return ``fixed_verdict`` or a deterministic heuristic decision."""
        _ = question
        if not context.strip():
            raise ValueError("context must not be empty")
        if self._fixed_verdict is not None:
            return self._fixed_verdict
        if any(pattern.search(context) for pattern in _PERSONAL_FACT_PATTERNS):
            return DecisionVerdict(answer=True, confidence=0.92)
        return DecisionVerdict(answer=False, confidence=0.9)
