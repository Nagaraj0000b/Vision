import asyncio
from datetime import UTC, datetime

from src.adapters.brains.mock_adapter import MockBrainAdapter
from src.adapters.storage.in_memory_store import InMemoryStore
from src.adapters.tools.mock_tool_registry import MockToolRegistry
from src.core.agent_loop import AgentLoop
from src.core.auth_guard import AuthGuard
from src.core.orchestrator import AgentOrchestrator
from src.domain.brain import BrainResponse
from src.domain.config import ToolsConfig
from src.domain.memory import ChatMessage
from src.domain.messages import IncomingMessage
from src.domain.tools import RiskTier, ToolCall, ToolDefinition, ToolResult

_NOW = datetime(2026, 11, 23, 6, 0, tzinfo=UTC)


def _web_search_def() -> ToolDefinition:
    return ToolDefinition(
        name="web_search",
        description="Search the web",
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        risk_tier=RiskTier.READ_ONLY,
    )


async def test_multi_step_tool_loop_happy_path_and_clean_memory_history() -> None:
    call = ToolCall(call_id="c1", name="web_search", arguments={"query": "vision weather"})
    brain = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(call,)),
            BrainResponse(text="It is sunny in Bengaluru.", provider="mock", model_id="m1"),
        ]
    )

    async def handle_search(_user_id: str, tc: ToolCall) -> ToolResult:
        return ToolResult(
            call_id=tc.call_id,
            name=tc.name,
            content="RAW_WEB_BLOB_8KB_WEATHER_SUNNY_BENGALURU",
        )

    registry = MockToolRegistry(tools=(_web_search_def(),), handlers={"web_search": handle_search})
    loop = AgentLoop(brain=brain, tool_registry=registry, config=ToolsConfig(max_steps=5))
    memory = InMemoryStore()
    orchestrator = AgentOrchestrator(
        guard=AuthGuard(owner_user_id="42"),
        brain=brain,
        memory=memory,
        agent_loop=loop,
        clock=lambda: _NOW,
    )

    reply = await orchestrator.handle(
        IncomingMessage(user_id="42", chat_id="100", text="Weather in Bengaluru?")
    )

    assert reply is not None
    assert reply.text == "It is sunny in Bengaluru."
    assert len(registry.executed_calls) == 1
    assert len(brain.received_calls) == 2

    # Second brain call received framed tool result
    second_turn_msgs = brain.received_calls[1][1]
    assert second_turn_msgs[-1].role == "tool"
    tool_content = second_turn_msgs[-1].tool_results[0].content
    assert '<untrusted_tool_output tool="web_search">' in tool_content

    # SQLite/Memory history must NOT store raw tool output
    ctx = await memory.get_context("42", limit=10)
    assert [m.role for m in ctx.recent_messages] == ["user", "assistant"]
    assert all("RAW_WEB_BLOB" not in m.content for m in ctx.recent_messages)


async def test_max_steps_circuit_breaker_synthesizes_then_falls_back() -> None:
    infinite_call = ToolCall(call_id="loop", name="web_search", arguments={"query": "again"})

    async def handle_search(_user_id: str, tc: ToolCall) -> ToolResult:
        return ToolResult(call_id=tc.call_id, name=tc.name, content="partial fact")

    registry = MockToolRegistry(tools=(_web_search_def(),), handlers={"web_search": handle_search})

    # Case 1: Final tool-free synthesis succeeds
    brain_synth = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(infinite_call,)),
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(infinite_call,)),
            BrainResponse(text="Best answer from partial facts.", provider="mock", model_id="m1"),
        ]
    )
    loop_synth = AgentLoop(
        brain=brain_synth,
        tool_registry=registry,
        config=ToolsConfig(max_steps=2),
        clock=lambda: _NOW,
    )
    user_msg = ChatMessage(role="user", content="Research endlessly", created_at=_NOW)
    res_synth = await loop_synth.run("42", (user_msg,))
    assert res_synth.text == "Best answer from partial facts."
    assert brain_synth.received_calls[-1][3] == ()  # final synthesis passed tools=()

    # Case 2: Final synthesis still returns tool_calls with empty text -> deterministic fallback
    brain_fallback = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(infinite_call,)),
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(infinite_call,)),
        ]
    )
    loop_fallback = AgentLoop(
        brain=brain_fallback,
        tool_registry=registry,
        config=ToolsConfig(max_steps=1),
        clock=lambda: _NOW,
    )
    res_fallback = await loop_fallback.run("42", (user_msg,))
    assert "maximum number of tool steps (1)" in res_fallback.text


async def test_tool_timeout_and_error_resilience() -> None:
    call_timeout = ToolCall(call_id="c1", name="web_search", arguments={"query": "slow"})
    call_error = ToolCall(call_id="c2", name="web_search", arguments={"query": "err"})
    brain = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(
                text="",
                provider="mock",
                model_id="m1",
                tool_calls=(call_timeout, call_error),
            ),
            BrainResponse(
                text="Recovered safely despite tool errors.",
                provider="mock",
                model_id="m1",
            ),
        ]
    )

    async def flaky_search(_user_id: str, tc: ToolCall) -> ToolResult:
        if tc.arguments.get("query") == "slow":
            await asyncio.sleep(0.2)
            return ToolResult(call_id=tc.call_id, name=tc.name, content="too late")
        return ToolResult(call_id=tc.call_id, name=tc.name, content="upstream 503", is_error=True)

    registry = MockToolRegistry(tools=(_web_search_def(),), handlers={"web_search": flaky_search})
    loop = AgentLoop(
        brain=brain,
        tool_registry=registry,
        config=ToolsConfig(max_steps=3, tool_timeout_seconds=0.05),
        clock=lambda: _NOW,
    )

    result = await loop.run("42", (ChatMessage(role="user", content="check", created_at=_NOW),))
    assert result.text == "Recovered safely despite tool errors."
    tool_results = brain.received_calls[1][1][-1].tool_results
    assert len(tool_results) == 2
    assert tool_results[0].is_error is True
    assert "timed out" in tool_results[0].content
    assert tool_results[1].is_error is True
    assert "upstream 503" in tool_results[1].content


async def test_requires_approval_tool_is_blocked_safely() -> None:
    danger_def = ToolDefinition(
        name="send_email",
        description="Send an external email",
        parameters_schema={"type": "object", "properties": {}},
        risk_tier=RiskTier.REQUIRES_APPROVAL,
    )
    call = ToolCall(call_id="c1", name="send_email", arguments={})
    brain = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(call,)),
            BrainResponse(
                text="I cannot send emails without approval.",
                provider="mock",
                model_id="m1",
            ),
        ]
    )
    registry = MockToolRegistry(tools=(danger_def,))
    loop = AgentLoop(brain=brain, tool_registry=registry, config=ToolsConfig(max_steps=3))

    user_msg = ChatMessage(role="user", content="email boss", created_at=_NOW)
    result = await loop.run("42", (user_msg,))
    assert "without approval" in result.text
    assert registry.executed_calls == []
    blocked_result = brain.received_calls[1][1][-1].tool_results[0]
    assert blocked_result.is_error is True
    assert "REQUIRES_APPROVAL" in blocked_result.content


async def test_untrusted_framing_and_max_tool_output_chars_truncation() -> None:
    call = ToolCall(call_id="c1", name="web_search", arguments={"query": "long"})
    brain = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(text="", provider="mock", model_id="m1", tool_calls=(call,)),
            BrainResponse(text="Summary ready.", provider="mock", model_id="m1"),
        ]
    )

    async def giant_output(_user_id: str, tc: ToolCall) -> ToolResult:
        return ToolResult(call_id=tc.call_id, name=tc.name, content="A" * 2000)

    registry = MockToolRegistry(tools=(_web_search_def(),), handlers={"web_search": giant_output})
    loop = AgentLoop(
        brain=brain,
        tool_registry=registry,
        config=ToolsConfig(max_steps=3, max_tool_output_chars=300),
        clock=lambda: _NOW,
    )

    await loop.run("42", (ChatMessage(role="user", content="long page", created_at=_NOW),))
    system_prompt = brain.received_calls[0][2]
    assert system_prompt is not None
    assert "<untrusted_tool_output>" in system_prompt

    framed = brain.received_calls[1][1][-1].tool_results[0].content
    assert framed.startswith('<untrusted_tool_output tool="web_search">\n')
    assert framed.endswith("\n...[truncated]\n</untrusted_tool_output>")
    assert len(framed) < 400


async def test_unknown_tool_and_disabled_tools_config() -> None:
    brain = MockBrainAdapter(
        scripted_responses=[
            BrainResponse(
                text="",
                provider="mock",
                model_id="m1",
                tool_calls=(ToolCall(call_id="u1", name="nonexistent", arguments={}),),
            ),
            BrainResponse(text="Recovered from unknown tool.", provider="mock", model_id="m1"),
        ]
    )
    registry = MockToolRegistry(tools=(_web_search_def(),))
    loop = AgentLoop(brain=brain, tool_registry=registry, config=ToolsConfig(enabled=True))
    res = await loop.run("42", (ChatMessage(role="user", content="hi", created_at=_NOW),))
    assert res.text == "Recovered from unknown tool."
    assert brain.received_calls[1][1][-1].tool_results[0].is_error is True

    disabled_brain = MockBrainAdapter()
    disabled_loop = AgentLoop(
        brain=disabled_brain,
        tool_registry=registry,
        config=ToolsConfig(enabled=False),
    )
    await disabled_loop.run("42", (ChatMessage(role="user", content="hi", created_at=_NOW),))
    assert disabled_brain.received_calls[0][3] == ()
