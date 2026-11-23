import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from src.core.agent_loop import AgentLoop
from src.core.fact_memory import FactMemoryService
from src.core.prompt_composer import PromptComposer
from src.core.summarizer import ConversationSummarizer
from src.domain.config import MemoryConfig
from src.domain.errors import BrainError, PermanentBrainError, TransientBrainError
from src.domain.memory import ChatMessage
from src.interfaces.brain import IChatBrain
from src.interfaces.memory import IMemoryStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedTurn:
    """In-flight conversation turn ready to be committed to memory."""

    user_text: str
    reply_text: str
    user_msg: ChatMessage
    assistant_msg: ChatMessage


class ConversationTurnRunner:
    """Executes the memory-recall -> brain/tool-loop -> memory-commit lifecycle."""

    def __init__(
        self,
        brain: IChatBrain,
        memory: IMemoryStore,
        memory_config: MemoryConfig,
        fact_memory: FactMemoryService | None = None,
        agent_loop: AgentLoop | None = None,
        prompt_composer: PromptComposer | None = None,
        timeout_seconds: float = 30.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the turn runner with brain, memory stores, and optional tool loop."""
        self._brain = brain
        self._memory = memory
        self._memory_config = memory_config
        self._fact_memory = fact_memory
        self._agent_loop = agent_loop
        self._prompt_composer = prompt_composer
        self._timeout_seconds = timeout_seconds
        self._clock = clock if clock is not None else lambda: datetime.now(UTC)
        self._summarizer = ConversationSummarizer(
            brain=brain,
            memory=memory,
            config=memory_config,
            timeout_seconds=timeout_seconds,
            clock=self._clock,
        )

    async def prepare(self, user_id: str, text: str) -> PreparedTurn:
        """Recall context, invoke the brain with timeout, and return a ``PreparedTurn``.

        Raises:
            TransientBrainError: On timeout or retryable upstream brain failures.
            PermanentBrainError: On non-retryable brain errors or empty replies.
        """
        context = await self._memory.get_context(
            user_id=user_id,
            limit=self._memory_config.max_recent_messages,
        )
        history = list(context.recent_messages)
        while history and history[0].role == "assistant":
            history.pop(0)

        user_msg = ChatMessage(role="user", content=text, created_at=self._clock())
        turn_messages = (*history, user_msg)
        recalled_facts = (
            await self._fact_memory.recall_facts(user_id, text)
            if self._fact_memory is not None
            else ()
        )
        system_prompt = (
            await self._prompt_composer.compose_for_turn(
                user_id=user_id,
                summary=context.summary,
                facts=recalled_facts,
                now=self._clock(),
            )
            if self._prompt_composer is not None
            else FactMemoryService.build_system_prompt(context.summary, recalled_facts)
        )

        try:
            if self._agent_loop is not None:
                response = await self._agent_loop.run(
                    user_id=user_id,
                    messages=turn_messages,
                    system_prompt=system_prompt,
                )
            else:
                response = await asyncio.wait_for(
                    self._brain.generate(
                        user_id=user_id,
                        messages=turn_messages,
                        system_prompt=system_prompt,
                    ),
                    timeout=self._timeout_seconds,
                )
        except TimeoutError as exc:
            raise TransientBrainError("brain:timeout") from exc
        except BrainError:
            raise

        reply_text = response.text.strip()
        if not reply_text:
            raise PermanentBrainError("brain:empty")

        assistant_msg = ChatMessage(
            role="assistant",
            content=reply_text,
            created_at=self._clock(),
        )
        return PreparedTurn(
            user_text=text,
            reply_text=reply_text,
            user_msg=user_msg,
            assistant_msg=assistant_msg,
        )

    async def commit(self, user_id: str, turn: PreparedTurn) -> None:
        """Persist a prepared turn and run rolling summarization / fact extraction."""
        try:
            await self._memory.append_messages(user_id, (turn.user_msg, turn.assistant_msg))
        except Exception:
            logger.exception("Memory write error for user_id=%s", user_id)
            return

        await self._summarizer.maybe_summarize(user_id)
        if self._fact_memory is not None:
            await self._fact_memory.maybe_extract_and_save(user_id, turn.user_text)
