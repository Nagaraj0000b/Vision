import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from src.domain.config import LongTermMemoryConfig
from src.domain.memory import ChatMessage, MemoryFact
from src.interfaces.brain import IChatBrain
from src.interfaces.memory import IDecisionEngine, IEmbedder, IFactStore

logger = logging.getLogger(__name__)

MEMORY_GATEKEEPER_QUESTION = (
    "Does this user message state a lasting personal fact, preference, "
    "routine, or goal worth remembering long-term?"
)
FACT_EXTRACTION_SYSTEM_PROMPT = (
    "Extract 1 to 3 concise, atomic, lasting personal facts from the user's message. "
    "Format each fact on its own line as: category | fact text\n"
    "Allowed categories: preference, profile, routine, goal, project, general.\n"
    "Do not include temporary chatter, questions, or secrets. "
    "If no lasting personal fact is present, respond with exactly: NONE"
)
_MAX_EXTRACTED_FACTS = 3
_VALID_CATEGORIES = frozenset({"preference", "profile", "routine", "goal", "project", "general"})


def _parse_extracted_facts(raw_text: str) -> list[tuple[str, str]]:
    """Parse ``category | fact`` lines returned by the extraction brain."""
    facts: list[tuple[str, str]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip().lstrip("-•*").strip()
        if not line or line.upper() == "NONE":
            continue
        if "|" in line:
            raw_cat, raw_content = line.split("|", maxsplit=1)
            category = raw_cat.strip().lower()
            if category not in _VALID_CATEGORIES:
                category = "general"
            content = raw_content.strip()
        else:
            category = "general"
            content = line
        if content:
            facts.append((category, content))
        if len(facts) >= _MAX_EXTRACTED_FACTS:
            break
    return facts


class FactMemoryService:
    """Orchestrates long-term personal fact recall, gating, extraction, and commands."""

    def __init__(
        self,
        brain: IChatBrain,
        fact_store: IFactStore,
        embedder: IEmbedder,
        decision_engine: IDecisionEngine,
        config: LongTermMemoryConfig | None = None,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the service with injected SOLID ports and configuration."""
        self._brain = brain
        self._fact_store = fact_store
        self._embedder = embedder
        self._decision_engine = decision_engine
        self._config = config if config is not None else LongTermMemoryConfig()
        self._timeout_seconds = timeout_seconds
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)

    async def recall_facts(self, user_id: str, user_text: str) -> tuple[MemoryFact, ...]:
        """Recall top-K relevant personal facts for ``user_id``; fail open on error."""
        if not self._config.enabled:
            return ()
        try:
            query_vec = await asyncio.wait_for(
                self._embedder.embed_query(user_text),
                timeout=self._timeout_seconds,
            )
            results = await self._fact_store.hybrid_search(
                user_id=user_id,
                query_text=user_text,
                query_embedding=query_vec,
                top_k=self._config.top_k,
            )
            return tuple(item.fact for item in results)
        except Exception:
            logger.warning("Long-term fact recall failed for user_id=%s", user_id, exc_info=True)
            return ()

    @staticmethod
    def build_system_prompt(
        summary: str | None,
        facts: Sequence[MemoryFact],
    ) -> str | None:
        """Merge rolling conversation summary and recalled long-term personal facts."""
        sections: list[str] = []
        if facts:
            fact_lines = [f"- [{fact.category}] {fact.content}" for fact in facts]
            sections.append("Known long-term facts about this user:\n" + "\n".join(fact_lines))
        if summary:
            sections.append(f"Summary of the earlier conversation with this user:\n{summary}")
        return "\n\n".join(sections) if sections else None

    async def maybe_extract_and_save(
        self,
        user_id: str,
        user_text: str,
    ) -> tuple[MemoryFact, ...]:
        """Gate, extract, deduplicate, embed, and store lasting personal facts."""
        if not self._config.enabled:
            return ()
        try:
            verdict = await asyncio.wait_for(
                self._decision_engine.decide_yes_no(
                    context=user_text,
                    question=MEMORY_GATEKEEPER_QUESTION,
                ),
                timeout=self._timeout_seconds,
            )
            if not verdict.answer or verdict.confidence < self._config.decision_threshold:
                return ()

            prompt_msg = ChatMessage(role="user", content=user_text, created_at=self._clock())
            extraction = await asyncio.wait_for(
                self._brain.generate(
                    user_id=user_id,
                    messages=(prompt_msg,),
                    system_prompt=FACT_EXTRACTION_SYSTEM_PROMPT,
                ),
                timeout=self._timeout_seconds,
            )
            candidates = _parse_extracted_facts(extraction.text)
            if not candidates:
                return ()

            existing = await self._fact_store.list_facts(user_id=user_id, limit=200)
            existing_norm = {fact.content.strip().lower() for fact in existing}

            saved: list[MemoryFact] = []
            for category, content in candidates:
                normalized = content.strip().lower()
                if normalized in existing_norm:
                    continue
                embedding = await asyncio.wait_for(
                    self._embedder.embed_document(content),
                    timeout=self._timeout_seconds,
                )
                closest = await self._fact_store.find_closest_distance(
                    user_id=user_id,
                    embedding=embedding,
                )
                if closest is not None and closest < self._config.dedup_distance_threshold:
                    continue
                stored = await self._fact_store.add_fact(
                    user_id=user_id,
                    content=content,
                    category=category,
                    embedding=embedding,
                )
                existing_norm.add(normalized)
                saved.append(stored)
            return tuple(saved)
        except Exception:
            logger.warning("Long-term fact save failed for user_id=%s", user_id, exc_info=True)
            return ()

    async def format_memory_list(self, user_id: str) -> str:
        """Render ``user_id``'s saved long-term facts for the ``/memory`` command."""
        facts = await self._fact_store.list_facts(user_id=user_id, limit=50)
        if not facts:
            return "🧠 No long-term memories saved yet."
        lines = ["🧠 Your saved long-term memories:"]
        for fact in facts:
            lines.append(f"• #{fact.id} [{fact.category}] {fact.content}")
        lines.append("\nUse /forget <id> or /forget all to remove memories.")
        return "\n".join(lines)

    async def handle_forget(self, user_id: str, arg: str) -> str:
        """Handle ``/forget <id>`` and ``/forget all`` strictly for ``user_id``."""
        target = arg.strip().lstrip("#")
        if not target:
            return "ℹ️ Usage: /forget <id> or /forget all"
        if target.lower() == "all":
            removed = await self._fact_store.clear_facts(user_id=user_id)
            if removed == 0:
                return "🧠 You have no saved long-term memories to forget."
            return f"🧹 Forgot all {removed} long-term memories."
        deleted = await self._fact_store.delete_fact(user_id=user_id, fact_id=target)
        if not deleted:
            return f"❓ Memory #{target} was not found."
        return f"🗑️ Forgot memory #{target}."
