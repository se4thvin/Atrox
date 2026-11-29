"""Conversion from neutral messages to the OpenAI Chat Completions wire format.

Pure functions: the same input always gives the same request, key for key, so the
server's prompt cache stays valid from one turn to the next
(``docs/ARCHITECTURE.md`` section 6). The client serialises the result with
``canonical_json``.

Decisions:

* Text content is sent as one string per message (all text parts joined).
* An assistant message always has ``content`` (``""`` when it only calls tools).
* A tool message carries only its text: the wire format has no error flag, so
  the engine must put the error wording into the content of a failed result.
* Reasoning is sent back as ``reasoning_content`` when the profile keeps it in
  history, and left out otherwise.
* Tool-call arguments are replayed exactly as the model wrote them. Servers render
  them through a chat template that needs a JSON object, so arguments that are not
  one are replaced by the canonical JSON of the repaired arguments, or by ``{}``
  when the call was never usable. Both replacements are functions of the stored
  message only, so they are the same on every turn.
"""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

from atrox.core.messages import AssistantMessage, Message, ToolCallPart, ToolMessage, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.providers.base import StreamSettings, ThinkingEffort
from atrox.providers.profiles import ModelProfile, ThinkingControl

__all__ = ["build_request", "to_wire_messages", "to_wire_tools"]

_REASONING_EFFORT: Final[Mapping[ThinkingEffort, str]] = MappingProxyType(
    {
        ThinkingEffort.OFF: "none",
        ThinkingEffort.LOW: "low",
        ThinkingEffort.MEDIUM: "medium",
        ThinkingEffort.HIGH: "high",
    }
)


def to_wire_messages(messages: Sequence[Message], *, keep_reasoning: bool) -> list[dict[str, Any]]:
    """Convert a history to Chat Completions ``messages``.

    Args:
        messages: The history, oldest first.
        keep_reasoning: Whether assistant reasoning is sent back to the model.
    """
    wire: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message, AssistantMessage):
            wire.append(_assistant(message, keep_reasoning=keep_reasoning))
        elif isinstance(message, ToolMessage):
            wire.append(
                {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.text}
            )
        else:
            wire.append({"role": message.role, "content": message.text})
    return wire


def _assistant(message: AssistantMessage, *, keep_reasoning: bool) -> dict[str, Any]:
    wire: dict[str, Any] = {"role": "assistant", "content": message.text}
    if keep_reasoning and message.reasoning:
        wire["reasoning_content"] = message.reasoning
    calls = message.tool_calls
    if calls:
        wire["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": _replay_arguments(call)},
            }
            for call in calls
        ]
    return wire


def _replay_arguments(call: ToolCallPart) -> str:
    try:
        if isinstance(json.loads(call.arguments), dict):
            return call.arguments
    except ValueError:
        pass
    return canonical_json(call.parsed) if call.parsed is not None else "{}"


def to_wire_tools(tools: Sequence[ToolSpec]) -> list[dict[str, Any]]:
    """Convert tool specs to Chat Completions ``tools``, keeping their order."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in tools
    ]


def build_request(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    model: str | None,
    profile: ModelProfile,
    settings: StreamSettings,
) -> dict[str, Any]:
    """Build the body of a streaming Chat Completions request.

    Values in ``settings`` override the profile's defaults; fields with no value
    anywhere are left out, so the server's own defaults apply.

    Args:
        messages: The history, oldest first.
        tools: The tools to offer, in their fixed order.
        model: Model id to request, or ``None`` for whatever the server has loaded.
        profile: The model profile.
        settings: Per-call settings.

    Returns:
        The request body as JSON-compatible data.
    """
    effort = settings.thinking if settings.thinking is not None else profile.default_thinking
    sampling = profile.sampling(effort)
    body: dict[str, Any] = {
        "messages": to_wire_messages(messages, keep_reasoning=profile.keep_reasoning_in_history),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    optional: dict[str, Any] = {
        "model": model,
        "temperature": _first(settings.temperature, sampling.temperature),
        "top_p": _first(settings.top_p, sampling.top_p),
        "top_k": _first(settings.top_k, sampling.top_k),
        "presence_penalty": sampling.presence_penalty,
        "max_tokens": settings.max_output_tokens,
        "stop": list(settings.stop) or None,
        "response_format": settings.response_format,
        "grammar": settings.grammar,
    }
    if tools:
        optional["tools"] = to_wire_tools(tools)
        optional["tool_choice"] = settings.tool_choice
    if effort is not None:
        for control in profile.thinking_controls:
            if control is ThinkingControl.REASONING_EFFORT:
                optional["reasoning_effort"] = _REASONING_EFFORT[effort]
            elif control is ThinkingControl.ENABLE_THINKING:
                optional["chat_template_kwargs"] = {
                    "enable_thinking": effort is not ThinkingEffort.OFF
                }
    body.update({key: value for key, value in optional.items() if value is not None})
    return body


def _first(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)
