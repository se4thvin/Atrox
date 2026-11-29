"""Conversion from neutral messages to the Anthropic Messages wire format.

Pure functions: the same input always gives the same request, so the server's
prompt cache and its check of replayed thinking blocks both see an unchanged
prefix from one turn to the next. The client serialises the result with
``canonical_json``.

How a history maps to the wire:

* **System prompt.** The system messages at the start of the history become the
  top-level ``system`` field, one text block each. A system message later in the
  history is sent as a text block of the user turn it stands in: that is valid
  on every model, and unlike a ``role: "system"`` entry its form does not depend
  on what follows it, so appending to the history never rewrites it.
* **Turns.** The API wants user and assistant turns to alternate, so neighbouring
  messages of the same wire role are merged into one turn. In particular the
  results of parallel tool calls (consecutive tool messages) become one user
  turn holding one ``tool_result`` block each. Within a user turn the
  ``tool_result`` blocks always come first and the text after them, each in
  arrival order, whatever order the messages had (a system or user message
  between two results): the API rejects a turn that answers tool calls with
  anything in front of or between the results. A history is only sent once
  every result is there, so this never reorders something already sent.
* **Tool results** carry ``is_error`` when the call failed.
* **Reasoning** is replayed as the block it came from: a part with a
  ``signature`` as a ``thinking`` block (text and signature unchanged), a part
  with ``redacted_data`` as a ``redacted_thinking`` block. A reasoning part with
  neither was not produced by this API (a local model earlier in the session)
  and is left out, as the API would reject it. Nothing is sent when the profile
  does not keep reasoning in history.
* **Tool calls** are sent with the arguments the tool ran with (``parsed``); the
  API takes an object, not text. A call that was never usable is sent with the
  object its text parses to, or ``{}``.
* **Empty text**, and text that is only whitespace, is left out (the API rejects
  such text blocks); a message left with no blocks is left out as a whole.

Prompt caching (optional) adds ``cache_control`` markers and changes nothing else:
on the last tool definition and the last system block (the frozen prefix), and on
the last block of the history that can carry one, so each call reads the cache
entry the previous call wrote and writes the next one.

Sampling settings (``temperature``, ``top_p``, ``top_k``) are never sent: the API
version this client speaks rejects them on every model. ``response_format`` and
``grammar`` belong to other servers and are ignored.
"""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

from atrox.core.messages import (
    AssistantMessage,
    Message,
    ReasoningPart,
    SystemMessage,
    TextPart,
    ToolCallPart,
    ToolMessage,
    ToolSpec,
)
from atrox.providers.base import StreamSettings, ThinkingEffort
from atrox.providers.profiles import ModelProfile, ThinkingControl, ThinkingOff

__all__ = [
    "CACHE_CONTROL",
    "MIN_THINKING_BUDGET",
    "build_request",
    "to_wire_messages",
    "to_wire_system",
    "to_wire_tools",
]

CACHE_CONTROL: Final[Mapping[str, str]] = MappingProxyType({"type": "ephemeral"})
"""The marker put on a block that ends a cacheable prefix (5-minute lifetime)."""
MIN_THINKING_BUDGET: Final[int] = 1024
"""Smallest ``budget_tokens`` the API accepts; below it thinking is not requested."""

_EFFORT: Final[Mapping[ThinkingEffort, str]] = MappingProxyType(
    {
        ThinkingEffort.OFF: "low",  # only used where thinking cannot be switched off
        ThinkingEffort.LOW: "low",
        ThinkingEffort.MEDIUM: "medium",
        ThinkingEffort.HIGH: "high",
    }
)
_BUDGET_SLOT: Final[Mapping[ThinkingEffort, int]] = MappingProxyType(
    {ThinkingEffort.LOW: 0, ThinkingEffort.MEDIUM: 1, ThinkingEffort.HIGH: 2}
)
_TOOL_CHOICE: Final[Mapping[str, str]] = MappingProxyType(
    {"auto": "auto", "none": "none", "required": "any"}
)
# Block types that may carry cache_control (thinking blocks may not).
_CACHEABLE: Final[frozenset[str]] = frozenset({"text", "tool_use", "tool_result"})


def to_wire_system(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Convert the system messages that open a history to ``system`` blocks."""
    blocks: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, SystemMessage):
            break
        if message.text.strip():
            blocks.append({"type": "text", "text": message.text})
    return blocks


def to_wire_messages(messages: Sequence[Message], *, keep_reasoning: bool) -> list[dict[str, Any]]:
    """Convert a history to Anthropic ``messages``.

    The system messages that open the history are skipped (see
    :func:`to_wire_system`).

    Args:
        messages: The history, oldest first.
        keep_reasoning: Whether signed reasoning is sent back to the model.
    """
    leading = 0
    while leading < len(messages) and isinstance(messages[leading], SystemMessage):
        leading += 1
    wire: list[dict[str, Any]] = []
    for message in messages[leading:]:
        if isinstance(message, AssistantMessage):
            role, blocks = "assistant", _assistant_blocks(message, keep_reasoning=keep_reasoning)
        elif isinstance(message, ToolMessage):
            role, blocks = "user", [_tool_result(message)]
        else:
            role, blocks = "user", _text_blocks(message.content)
        if not blocks:
            continue
        if wire and wire[-1]["role"] == role:
            _extend_turn(wire[-1]["content"], blocks)
        else:
            wire.append({"role": role, "content": blocks})
    return wire


def _extend_turn(turn: list[dict[str, Any]], blocks: list[dict[str, Any]]) -> None:
    """Add blocks to a turn, keeping its ``tool_result`` blocks in front of the rest."""
    results = sum(1 for block in turn if block["type"] == "tool_result")
    for block in blocks:
        if block["type"] == "tool_result":
            turn.insert(results, block)
            results += 1
        else:
            turn.append(block)


def _text_blocks(parts: Sequence[TextPart]) -> list[dict[str, Any]]:
    return [{"type": "text", "text": part.text} for part in parts if part.text.strip()]


def _tool_result(message: ToolMessage) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": message.tool_call_id,
        "content": message.text,
    }
    if message.is_error:
        block["is_error"] = True
    return block


def _assistant_blocks(message: AssistantMessage, *, keep_reasoning: bool) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for part in message.content:
        if isinstance(part, TextPart):
            if part.text.strip():
                blocks.append({"type": "text", "text": part.text})
        elif isinstance(part, ReasoningPart):
            if not keep_reasoning:
                continue
            if part.redacted_data is not None:
                blocks.append({"type": "redacted_thinking", "data": part.redacted_data})
            elif part.signature is not None:
                blocks.append(
                    {"type": "thinking", "thinking": part.text, "signature": part.signature}
                )
        else:
            blocks.append(
                {"type": "tool_use", "id": part.id, "name": part.name, "input": _tool_input(part)}
            )
    return blocks


def _tool_input(call: ToolCallPart) -> dict[str, Any]:
    if call.parsed is not None:
        return call.parsed
    try:
        value = json.loads(call.arguments)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def to_wire_tools(tools: Sequence[ToolSpec], *, eager_input: bool = False) -> list[dict[str, Any]]:
    """Convert tool specs to Anthropic ``tools``, keeping their order.

    Args:
        tools: The tools to offer.
        eager_input: Whether to ask for tool input to be streamed as it is
            generated (``eager_input_streaming``).
    """
    wire: list[dict[str, Any]] = []
    for spec in tools:
        tool: dict[str, Any] = {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.parameters,
        }
        if eager_input:
            tool["eager_input_streaming"] = True
        wire.append(tool)
    return wire


def _thinking_fields(
    profile: ModelProfile, effort: ThinkingEffort | None, max_tokens: int
) -> dict[str, Any]:
    """The ``thinking`` and ``output_config`` fields for an effort (maybe none)."""
    display = {"display": profile.thinking_display} if profile.thinking_display else {}
    if ThinkingControl.ADAPTIVE in profile.thinking_controls:
        if effort is ThinkingEffort.OFF and profile.thinking_off is not ThinkingOff.LOWEST_EFFORT:
            # Neither form takes another field (no display, no effort needed).
            return {"thinking": {"type": profile.thinking_off.value}}
        fields: dict[str, Any] = {"thinking": {"type": "adaptive", **display}}
        if effort is not None:
            fields["output_config"] = {"effort": _EFFORT[effort]}
        return fields
    if ThinkingControl.BUDGET in profile.thinking_controls and effort is not None:
        return _budget_thinking(profile, effort, max_tokens, display)
    return {}


def _budget_thinking(
    profile: ModelProfile, effort: ThinkingEffort, max_tokens: int, display: Mapping[str, str]
) -> dict[str, Any]:
    """Extended thinking with a token budget, which must stay below ``max_tokens``."""
    if effort is ThinkingEffort.OFF:
        return {"thinking": {"type": "disabled"}}
    budget = min(profile.thinking_budgets[_BUDGET_SLOT[effort]], max_tokens - 1)
    if budget < MIN_THINKING_BUDGET:
        return {}
    return {"thinking": {"type": "enabled", "budget_tokens": budget, **display}}


def _with_cache_control(block: Mapping[str, Any]) -> dict[str, Any]:
    return {**block, "cache_control": dict(CACHE_CONTROL)}


def _mark_last_message_block(messages: list[dict[str, Any]]) -> None:
    """Put a cache marker on the last block of the history that can carry one."""
    for message in reversed(messages):
        blocks: list[dict[str, Any]] = message["content"]
        for index in range(len(blocks) - 1, -1, -1):
            if blocks[index]["type"] in _CACHEABLE:
                blocks[index] = _with_cache_control(blocks[index])
                return


def build_request(  # noqa: PLR0913 - one keyword per independent input of a request
    messages: Sequence[Message],
    tools: Sequence[ToolSpec],
    *,
    model: str,
    profile: ModelProfile,
    settings: StreamSettings,
    prompt_caching: bool = False,
) -> dict[str, Any]:
    """Build the body of a streaming Anthropic Messages request.

    Args:
        messages: The history, oldest first.
        tools: The tools to offer, in their fixed order.
        model: Model id to request.
        profile: The model profile (thinking control, output limit).
        settings: Per-call settings. Sampling settings, ``response_format`` and
            ``grammar`` are not sent (see the module docstring).
        prompt_caching: Whether to add ``cache_control`` markers. They change
            nothing but the markers themselves.

    Returns:
        The request body as JSON-compatible data.
    """
    max_tokens = (
        settings.max_output_tokens
        if settings.max_output_tokens is not None
        else profile.output_reserve
    )
    effort = settings.thinking if settings.thinking is not None else profile.default_thinking
    wire_messages = to_wire_messages(messages, keep_reasoning=profile.keep_reasoning_in_history)
    system = to_wire_system(messages)
    wire_tools = to_wire_tools(tools, eager_input=profile.eager_tool_input)
    if prompt_caching:
        if wire_tools:
            wire_tools[-1] = _with_cache_control(wire_tools[-1])
        if system:
            system[-1] = _with_cache_control(system[-1])
        _mark_last_message_block(wire_messages)
    body: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": wire_messages,
        "stream": True,
    }
    if system:
        body["system"] = system
    thinking = _thinking_fields(profile, effort, max_tokens)
    if wire_tools:
        body["tools"] = wire_tools
        if settings.tool_choice is not None:
            choice = _TOOL_CHOICE[settings.tool_choice]
            # A forced call is an error on models that cannot be forced, and on
            # any model together with budgeted ("enabled") thinking.
            budgeted = thinking.get("thinking", {}).get("type") == "enabled"
            if choice == "any" and (budgeted or not profile.forced_tool_choice):
                choice = "auto"
            body["tool_choice"] = {"type": choice}
    if settings.stop:
        body["stop_sequences"] = list(settings.stop)
    body.update(thinking)
    return body
