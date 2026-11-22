import asyncio
import logging
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from src.domain.config import MemoryConfig
from src.domain.memory import ChatMessage
from src.interfaces.brain import IChatBrain
from src.interfaces.memory import IMemoryStore

logger = logging.getLogger(__name__)

MAX_SUMMARY_CHARS = 4000
SUMMARIZER_SYSTEM_PROMPT = (
    "You maintain a concise rolling summary of a chat conversation. "
    "Merge the previous summary (if any) with the new messages, preserving key facts, "
    "decisions, user preferences, and open threads. Do not invent information. "
    "Respond with only the updated summary text."
)


class ConversationSummarizer:
    """Maintains a per-user rolling conversation summary and prunes older turns."""

    def __init__(
        self,
        brain: IChatBrain,
        memory: IMemoryStore,
        config: MemoryConfig,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the summarizer with brain, memory store, and thresholds."""
        self._brain = brain
        self._memory = memory
        self._config = config
        self._timeout_seconds = timeout_seconds
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._locks: dict[str, asyncio.Lock] = {}

    async def maybe_summarize(self, user_id: str) -> bool:
        """Summarize and prune oldest messages if ``user_id`` exceeds the threshold.

        Args:
            user_id: Authenticated user identifier.

        Returns:
            ``True`` if summarization and pruning succeeded, ``False`` otherwise.
        """
        lock = self._locks.setdefault(user_id, asyncio.Lock())
        async with lock:
            try:
                context = await self._memory.get_context(user_id=user_id, limit=None)
                total = len(context.recent_messages)
                if total <= self._config.summarize_after_messages:
                    return False

                prune_count = total - self._config.keep_recent_messages
                if prune_count <= 0:
                    return False

                to_summarize = context.recent_messages[:prune_count]
                prompt_text = self._build_prompt(context.summary, to_summarize)
                prompt_msg = ChatMessage(
                    role="user",
                    content=prompt_text,
                    created_at=self._clock(),
                )
                response = await asyncio.wait_for(
                    self._brain.generate(
                        user_id=user_id,
                        messages=(prompt_msg,),
                        system_prompt=SUMMARIZER_SYSTEM_PROMPT,
                    ),
                    timeout=self._timeout_seconds,
                )
                summary = response.text.strip()[:MAX_SUMMARY_CHARS]
                if not summary:
                    logger.warning("Summarizer returned empty summary for user_id=%s", user_id)
                    return False

                await self._memory.save_summary_and_prune(
                    user_id=user_id,
                    summary=summary,
                    prune_count=prune_count,
                )
                return True
            except TimeoutError:
                logger.warning("Summarization timed out for user_id=%s", user_id)
                return False
            except Exception:
                logger.warning("Summarization failed for user_id=%s", user_id, exc_info=True)
                return False

    @staticmethod
    def _build_prompt(
        previous_summary: str | None,
        messages: Sequence[ChatMessage],
    ) -> str:
        lines: list[str] = []
        if previous_summary:
            lines.append("Previous summary:")
            lines.append(previous_summary)
            lines.append("")
        lines.append("Conversation messages to fold into the summary:")
        for msg in messages:
            speaker = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{speaker}: {msg.content}")
        return "\n".join(lines)
