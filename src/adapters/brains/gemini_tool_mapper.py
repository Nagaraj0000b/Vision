import base64
from collections.abc import Sequence
from typing import Any

from google.genai import types

from src.domain.brain import BrainResponse
from src.domain.memory import ChatMessage, ChatRole
from src.domain.tools import ToolCall, ToolDefinition

THOUGHT_SIGNATURE_KEY = "thought_signature_b64"

_GEMINI_ROLE_MAP: dict[ChatRole, str] = {
    "user": "user",
    "assistant": "model",
    "tool": "user",
}


def _get_metadata_value(
    metadata: tuple[tuple[str, str], ...],
    key: str,
) -> str | None:
    for item_key, item_value in metadata:
        if item_key == key:
            return item_value
    return None


def to_genai_tools(tools: Sequence[ToolDefinition]) -> list[types.Tool]:
    """Convert domain ``ToolDefinition`` sequence into ``google.genai.types.Tool`` list."""
    declarations = [
        types.FunctionDeclaration(
            name=tool.name,
            description=tool.description,
            parameters_json_schema=dict(tool.parameters_schema),
        )
        for tool in tools
    ]
    return [types.Tool(function_declarations=declarations)] if declarations else []


def to_genai_contents(messages: Sequence[ChatMessage]) -> list[types.Content]:
    """Convert domain ``ChatMessage`` turns (including tool calls/results) to GenAI contents."""
    contents: list[types.Content] = []
    for msg in messages:
        parts: list[types.Part] = []

        if msg.role == "tool" and msg.tool_results:
            for result in msg.tool_results:
                parts.append(
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=result.call_id,
                            name=result.name,
                            response={"result": result.content, "is_error": result.is_error},
                        )
                    )
                )
        else:
            if msg.content:
                parts.append(types.Part.from_text(text=msg.content))
            for call in msg.tool_calls:
                sig_b64 = _get_metadata_value(call.provider_metadata, THOUGHT_SIGNATURE_KEY)
                sig_bytes = base64.b64decode(sig_b64) if sig_b64 else None
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            id=call.call_id,
                            name=call.name,
                            args=dict(call.arguments),
                        ),
                        thought_signature=sig_bytes,
                    )
                )

        if parts:
            contents.append(types.Content(role=_GEMINI_ROLE_MAP[msg.role], parts=parts))
    return contents


def parse_genai_response(
    result: Any,
    *,
    provider: str,
    model_id: str,
) -> BrainResponse:
    """Extract text and/or ``ToolCall`` items (with base64 ``thought_signature``) from Gemini."""
    tool_calls: list[ToolCall] = []
    text_chunks: list[str] = []

    candidates = getattr(result, "candidates", None) or ()
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or ()
        for index, part in enumerate(parts):
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None and getattr(fn_call, "name", None):
                call_id = str(getattr(fn_call, "id", None) or f"call_{index + 1}")
                raw_args = getattr(fn_call, "args", None)
                args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
                sig = getattr(part, "thought_signature", None)
                metadata: tuple[tuple[str, str], ...] = ()
                if isinstance(sig, (bytes, bytearray)) and sig:
                    encoded = base64.b64encode(bytes(sig)).decode("ascii")
                    metadata = ((THOUGHT_SIGNATURE_KEY, encoded),)
                tool_calls.append(
                    ToolCall(
                        call_id=call_id,
                        name=str(fn_call.name),
                        arguments=args,
                        provider_metadata=metadata,
                    )
                )
            else:
                part_text = getattr(part, "text", None)
                if isinstance(part_text, str) and part_text and not getattr(part, "thought", False):
                    text_chunks.append(part_text)

    if text_chunks:
        text = "".join(text_chunks).strip()
    else:
        raw_text = getattr(result, "text", None)
        text = raw_text.strip() if isinstance(raw_text, str) else ""

    if not text and not tool_calls:
        raise ValueError("Gemini returned an empty response")

    return BrainResponse(
        text=text,
        provider=provider,
        model_id=model_id,
        tool_calls=tuple(tool_calls),
    )
