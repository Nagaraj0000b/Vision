from collections.abc import Sequence

from src.adapters.brains.mock_decision_adapter import MockDecisionAdapter
from src.adapters.brains.mock_embedder import MockEmbedder
from src.adapters.storage.in_memory_fact_store import InMemoryFactStore
from src.adapters.storage.in_memory_store import InMemoryStore
from src.core.auth_guard import AuthGuard
from src.core.fact_memory import FACT_EXTRACTION_SYSTEM_PROMPT, FactMemoryService
from src.core.orchestrator import AgentOrchestrator
from src.domain.brain import BrainResponse
from src.domain.config import LongTermMemoryConfig
from src.domain.memory import ChatMessage, DecisionVerdict
from src.domain.messages import IncomingMessage
from src.domain.tools import ToolDefinition


class _RecordingBrain:
    def __init__(self, extracted_text: str = "preference | Prefers dark mode") -> None:
        self._extracted_text = extracted_text
        self.chat_system_prompts: list[str | None] = []
        self.extraction_calls = 0

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model_id(self) -> str:
        return "fake-1"

    async def generate(
        self,
        user_id: str,
        messages: Sequence[ChatMessage],
        system_prompt: str | None = None,
        tools: Sequence[ToolDefinition] = (),
    ) -> BrainResponse:
        _ = (user_id, messages)
        if system_prompt == FACT_EXTRACTION_SYSTEM_PROMPT:
            self.extraction_calls += 1
            return BrainResponse(text=self._extracted_text, provider="fake", model_id="fake-1")
        self.chat_system_prompts.append(system_prompt)
        return BrainResponse(text="Got it!", provider="fake", model_id="fake-1")


class _ExplodingEmbedder:
    @property
    def provider(self) -> str:
        return "broken"

    @property
    def dimensions(self) -> int:
        return 16

    async def embed_document(self, text: str) -> tuple[float, ...]:
        raise RuntimeError(f"embedder down for {text}")

    async def embed_query(self, text: str) -> tuple[float, ...]:
        raise RuntimeError(f"embedder down for {text}")


class _ExplodingDecisionEngine:
    @property
    def provider(self) -> str:
        return "broken"

    async def decide_yes_no(self, context: str, question: str) -> DecisionVerdict:
        raise RuntimeError(f"decision down for {context} / {question}")


async def test_gatekeeper_skips_trivial_chatter_and_saves_lasting_facts() -> None:
    brain = _RecordingBrain(extracted_text="preference | Prefers Rust for CLI tools")
    store = InMemoryFactStore(embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)
    cfg = LongTermMemoryConfig(embedding_dims=16, decision_threshold=0.6)

    # Gatekeeper returns False -> zero extraction calls and zero stored facts
    skip_service = FactMemoryService(
        brain=brain,
        fact_store=store,
        embedder=embedder,
        decision_engine=MockDecisionAdapter(DecisionVerdict(answer=False, confidence=0.95)),
        config=cfg,
    )
    assert await skip_service.maybe_extract_and_save("100001", "ok thanks") == ()
    assert brain.extraction_calls == 0
    assert await store.list_facts("100001") == ()

    # Gatekeeper returns True with high confidence -> extracts, embeds, and saves
    save_service = FactMemoryService(
        brain=brain,
        fact_store=store,
        embedder=embedder,
        decision_engine=MockDecisionAdapter(DecisionVerdict(answer=True, confidence=0.9)),
        config=cfg,
    )
    saved = await save_service.maybe_extract_and_save("100001", "I prefer Rust for CLI tools")
    assert len(saved) == 1
    assert saved[0].category == "preference"
    assert saved[0].content == "Prefers Rust for CLI tools"

    # Repeating same fact is deduplicated
    dup = await save_service.maybe_extract_and_save("100001", "I still prefer Rust for CLI tools")
    assert dup == ()
    assert len(await store.list_facts("100001")) == 1


async def test_orchestrator_recall_memory_and_forget_commands_with_isolation() -> None:
    brain = _RecordingBrain(extracted_text="profile | Lives in Bengaluru")
    short_term = InMemoryStore()
    fact_store = InMemoryFactStore(embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)
    cfg = LongTermMemoryConfig(embedding_dims=16)
    fact_service = FactMemoryService(
        brain=brain,
        fact_store=fact_store,
        embedder=embedder,
        decision_engine=MockDecisionAdapter(),
        config=cfg,
    )
    orch = AgentOrchestrator(
        guard=AuthGuard(owner_user_id="100001"),
        brain=brain,
        memory=short_term,
        fact_memory=fact_service,
    )

    # Seed a fact for another user to verify isolation on /memory and /forget
    other_vec = await embedder.embed_document("Other user private fact")
    other_fact = await fact_store.add_fact(
        "999999", "Other user private fact", "profile", other_vec
    )

    reply1 = await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text="I live in Bengaluru")
    )
    assert reply1 is not None and reply1.text == "Got it!"

    # Next turn recalls the saved fact into the system prompt
    await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text="What city do I live in?")
    )
    assert brain.chat_system_prompts[-1] is not None
    assert "Lives in Bengaluru" in brain.chat_system_prompts[-1]
    assert "Other user private fact" not in brain.chat_system_prompts[-1]

    # /clear clears short-term memory only; long-term facts remain intact
    clear_reply = await orch.handle(IncomingMessage(user_id="100001", chat_id="c1", text="/clear"))
    assert clear_reply is not None and "cleared" in clear_reply.text.lower()

    mem_reply = await orch.handle(IncomingMessage(user_id="100001", chat_id="c1", text="/memory"))
    assert mem_reply is not None
    assert "Lives in Bengaluru" in mem_reply.text
    assert "Other user private fact" not in mem_reply.text

    # Cannot forget another user's fact ID
    bad_forget = await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text=f"/forget {other_fact.id}")
    )
    assert bad_forget is not None and "not found" in bad_forget.text.lower()
    assert len(await fact_store.list_facts("999999")) == 1

    # Can forget own fact via /forget all
    forget_all = await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text="/forget all")
    )
    assert forget_all is not None and "Forgot all 1" in forget_all.text
    assert await fact_store.list_facts("100001") == ()
    assert len(await fact_store.list_facts("999999")) == 1


async def test_graceful_degradation_when_embedder_or_decision_engine_fails() -> None:
    brain = _RecordingBrain()
    fact_store = InMemoryFactStore(embedding_dims=16)
    service = FactMemoryService(
        brain=brain,
        fact_store=fact_store,
        embedder=_ExplodingEmbedder(),
        decision_engine=_ExplodingDecisionEngine(),
        config=LongTermMemoryConfig(embedding_dims=16),
    )
    orch = AgentOrchestrator(
        guard=AuthGuard(owner_user_id="100001"),
        brain=brain,
        memory=InMemoryStore(),
        fact_memory=service,
    )

    reply = await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text="I love espresso")
    )
    assert reply is not None
    assert reply.text == "Got it!"
    assert await fact_store.list_facts("100001") == ()


async def test_low_confidence_disabled_config_and_command_edge_cases() -> None:
    brain = _RecordingBrain(extracted_text="profile | Should not save")
    store = InMemoryFactStore(embedding_dims=16)
    embedder = MockEmbedder(dimensions=16)

    # Answer=True but confidence below threshold -> skipped
    low_conf_svc = FactMemoryService(
        brain=brain,
        fact_store=store,
        embedder=embedder,
        decision_engine=MockDecisionAdapter(DecisionVerdict(answer=True, confidence=0.45)),
        config=LongTermMemoryConfig(embedding_dims=16, decision_threshold=0.6),
    )
    assert await low_conf_svc.maybe_extract_and_save("100001", "I might visit Paris") == ()
    assert brain.extraction_calls == 0

    # Disabled config -> recall and save are no-ops
    disabled_svc = FactMemoryService(
        brain=brain,
        fact_store=store,
        embedder=embedder,
        decision_engine=MockDecisionAdapter(DecisionVerdict(answer=True, confidence=0.99)),
        config=LongTermMemoryConfig(enabled=False, embedding_dims=16),
    )
    assert await disabled_svc.recall_facts("100001", "Paris") == ()
    assert await disabled_svc.maybe_extract_and_save("100001", "I live in Paris") == ()

    # Empty /memory and /forget without arguments
    orch = AgentOrchestrator(
        guard=AuthGuard(owner_user_id="100001"),
        brain=brain,
        memory=InMemoryStore(),
        fact_memory=low_conf_svc,
    )
    empty_mem = await orch.handle(IncomingMessage(user_id="100001", chat_id="c1", text="/memory"))
    assert empty_mem is not None and "no long-term memories" in empty_mem.text.lower()

    usage_forget = await orch.handle(
        IncomingMessage(user_id="100001", chat_id="c1", text="/forget")
    )
    assert usage_forget is not None and "usage:" in usage_forget.text.lower()
