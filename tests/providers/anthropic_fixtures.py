"""Builders for Anthropic Messages stream events, shared by the Anthropic tests.

The shapes follow the streaming reference of the API (``message_start``,
``content_block_start`` / ``_delta`` / ``_stop``, ``message_delta``,
``message_stop``, ``ping``, ``error``).
"""

import json
from collections.abc import Sequence
from typing import Any

from atrox.core import AssistantMessage, ReasoningPart, TextPart
from atrox.providers import (
    ReasoningComplete,
    ReasoningDelta,
    StreamItem,
    TextDelta,
    ToolCallComplete,
)

Event = dict[str, Any]
PING: Event = {"type": "ping"}
MESSAGE_STOP: Event = {"type": "message_stop"}


def message_start(**usage: Any) -> Event:
    message: Event = {
        "id": "msg_01",
        "type": "message",
        "role": "assistant",
        "content": [],
        "model": "claude-opus-5-5",
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 25, "output_tokens": 1},
    }
    return {"type": "message_start", "message": message}


def block_start(index: int, kind: str, **fields: Any) -> Event:
    return {"type": "content_block_start", "index": index, "content_block": {"type": kind} | fields}


def block_delta(index: int, kind: str, **fields: Any) -> Event:
    return {"type": "content_block_delta", "index": index, "delta": {"type": kind} | fields}


def block_stop(index: int) -> Event:
    return {"type": "content_block_stop", "index": index}


def message_delta(stop_reason: str | None, **usage: Any) -> Event:
    event: Event = {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
    }
    if usage:
        event["usage"] = usage
    return event


def error_event(kind: str, message: str) -> Event:
    return {"type": "error", "error": {"type": kind, "message": message}}


def text_block(index: int, *pieces: str) -> list[Event]:
    return [
        block_start(index, "text", text=""),
        *(block_delta(index, "text_delta", text=piece) for piece in pieces),
        block_stop(index),
    ]


def thinking_block(index: int, signature: str, *pieces: str) -> list[Event]:
    return [
        block_start(index, "thinking", thinking="", signature=""),
        *(block_delta(index, "thinking_delta", thinking=piece) for piece in pieces),
        block_delta(index, "signature_delta", signature=signature),
        block_stop(index),
    ]


def tool_block(index: int, call_id: str, name: str, *pieces: str) -> list[Event]:
    return [
        block_start(index, "tool_use", id=call_id, name=name, input={}),
        *(block_delta(index, "input_json_delta", partial_json=piece) for piece in pieces),
        block_stop(index),
    ]


def sse(events: Sequence[Event]) -> bytes:
    """Encode events the way the API does: a named event per JSON object."""
    return "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    ).encode()


def to_message(items: Sequence[StreamItem]) -> AssistantMessage:
    """Build the history message from stream items, as ``providers.base`` describes."""
    parts: list[Any] = []
    text: list[str] = []
    reasoning: list[str] = []

    def flush_text() -> None:
        if text:
            parts.append(TextPart(text="".join(text)))
            text.clear()

    for item in items:
        if isinstance(item, TextDelta):
            text.append(item.text)
        elif isinstance(item, ReasoningDelta):
            flush_text()
            reasoning.append(item.text)
        elif isinstance(item, ReasoningComplete):
            flush_text()
            reasoning.clear()
            parts.append(item.part)
        elif isinstance(item, ToolCallComplete):
            flush_text()
            parts.append(item.part)
    if reasoning:
        parts.append(ReasoningPart(text="".join(reasoning)))
    flush_text()
    return AssistantMessage(content=tuple(parts))
