import base64
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Self

from google.genai import types

from src.adapters.brains.gemini_adapter import GeminiBrainAdapter
from src.adapters.brains.gemini_tool_mapper import THOUGHT_SIGNATURE_KEY
from src.domain.memory import ChatMessage
from src.domain.tools import RiskTier, ToolCall, ToolDefinition, ToolResult

_NOW = datetime(2026, 11, 23, 6, 0, tzinfo=UTC)


class _RecordingModels:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: list[types.Content],
        config: types.GenerateContentConfig | None = None,
    ) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responses.pop(0)


class _RecordingClient:
    def __init__(self, responses: list[object]) -> None:
        self.models = _RecordingModels(responses)

    @property
    def aio(self) -> Self:
        return self


async def test_gemini_adapter_disables_afc_and_round_trips_thought_signature() -> None:
    raw_sig = b"\x01\x02thought-sig-bytes\xff"
    fn_call_part = types.Part(
        function_call=types.FunctionCall(
            id="call_abc",
            name="web_search",
            args={"query": "latest python"},
        ),
        thought_signature=raw_sig,
    )
    first_raw_response = SimpleNamespace(
        text=None,
        candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fn_call_part]))],
    )
    second_raw_response = SimpleNamespace(
        text="Python 3.12 is installed.",
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[types.Part.from_text(text="Python 3.12 is installed.")]
                )
            )
        ],
    )

    client = _RecordingClient([first_raw_response, second_raw_response])
    adapter = GeminiBrainAdapter(client=client, model_id="gemini-3.5-flash-lite")  # type: ignore[arg-type]
    tool_def = ToolDefinition(
        name="web_search",
        description="Search the web",
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
        risk_tier=RiskTier.READ_ONLY,
    )

    user_msg = ChatMessage(role="user", content="Check python", created_at=_NOW)
    resp1 = await adapter.generate("42", (user_msg,), system_prompt="Be concise", tools=(tool_def,))

    assert resp1.text == ""
    assert len(resp1.tool_calls) == 1
    tc = resp1.tool_calls[0]
    assert tc.call_id == "call_abc"
    assert tc.name == "web_search"
    assert tc.arguments == {"query": "latest python"}
    assert tc.provider_metadata == (
        (THOUGHT_SIGNATURE_KEY, base64.b64encode(raw_sig).decode("ascii")),
    )

    # Verify SDK AutomaticFunctionCallingConfig(disable=True) was enforced
    cfg1 = client.models.calls[0]["config"]
    assert isinstance(cfg1, types.GenerateContentConfig)
    assert cfg1.automatic_function_calling is not None
    assert cfg1.automatic_function_calling.disable is True
    assert cfg1.tools is not None and len(cfg1.tools) == 1

    # Turn 2: feed assistant ToolCall + tool ToolResult back into GeminiBrainAdapter
    assistant_msg = ChatMessage(
        role="assistant",
        content="",
        tool_calls=(ToolCall(**tc.model_dump()),),
        created_at=_NOW,
    )
    tool_msg = ChatMessage(
        role="tool",
        content="",
        tool_results=(
            ToolResult(call_id="call_abc", name="web_search", content="Python 3.12 release notes"),
        ),
        created_at=_NOW,
    )

    resp2 = await adapter.generate("42", (user_msg, assistant_msg, tool_msg), tools=(tool_def,))
    assert resp2.text == "Python 3.12 is installed."
    assert resp2.tool_calls == ()

    sent_contents = client.models.calls[1]["contents"]
    assert isinstance(sent_contents, list)
    model_content = sent_contents[1]
    assert model_content.role == "model"
    assert model_content.parts[0].thought_signature == raw_sig
    assert model_content.parts[0].function_call.name == "web_search"

    tool_content = sent_contents[2]
    assert tool_content.role == "user"
    assert tool_content.parts[0].function_response.name == "web_search"
    assert tool_content.parts[0].function_response.response == {
        "result": "Python 3.12 release notes",
        "is_error": False,
    }
