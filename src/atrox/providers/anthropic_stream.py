"""Turns the events of an Anthropic Messages stream into stream items.

Pure and incremental: :class:`MessageAssembler` is fed the decoded JSON of each
server-sent event and returns the items it completes. One assembler serves one
response.

The stream is a sequence of content blocks, each opened by ``content_block_start``,
filled by ``content_block_delta`` events and closed by ``content_block_stop``:

* ``text`` -> :class:`TextDelta` per ``text_delta``;
* ``thinking`` -> :class:`ReasoningDelta` per ``thinking_delta`` that carries text,
  and at the end of the block one :class:`ReasoningComplete` holding the text and
  the signature (``signature_delta``) to store and send back unchanged;
* ``redacted_thinking`` (arrives whole) -> one :class:`ReasoningComplete` holding
  the opaque data;
* ``tool_use`` -> :class:`ToolCallDelta` per ``input_json_delta``, and one
  :class:`ToolCallComplete` with the parsed, validated call;
* any other block type (server tools, future types) is ignored, as are unknown
  events and unknown delta types: the API adds new ones without a version change.

Blocks are numbered by ``index`` and normally arrive one after another, but the
assembler keys everything by index, so interleaved deltas are put together
correctly too.

A finished tool call is held back until the next block starts or the message
ends, and is then emitted in its place among the blocks. Only at that point is it
known whether the response was cut off at the output limit *inside* that call, in
which case its arguments are rejected instead of being repaired: half a call must
not run.

Usage arrives in two places: ``message_start`` (input and cache counts) and
``message_delta`` (cumulative; output counts). The API's ``input_tokens`` leaves
out cached tokens; ``Usage.input_tokens`` includes them, so the three input counts
are added up.

A failure reported inside the stream (``event: error``) is raised as a typed
error; see :func:`error_from_event`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from atrox.core.errors import (
    ContextLengthExceeded,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from atrox.core.ids import ToolCallId
from atrox.core.messages import ReasoningPart, ToolSpec, Usage
from atrox.core.serialization import canonical_json
from atrox.providers.base import (
    Finish,
    FinishReason,
    ReasoningComplete,
    ReasoningDelta,
    StreamItem,
    TextDelta,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.errormap import is_context_length_message
from atrox.providers.toolcalls import parse_native_call

__all__ = ["STOP_REASONS", "MessageAssembler", "error_from_event", "is_context_length_error"]

STOP_REASONS: Final[Mapping[str, FinishReason]] = MappingProxyType(
    {
        "end_turn": FinishReason.STOP,
        "stop_sequence": FinishReason.STOP,
        "tool_use": FinishReason.TOOL_CALLS,
        "max_tokens": FinishReason.LENGTH,
        # The response filled the context window: truncated, like max_tokens.
        "model_context_window_exceeded": FinishReason.LENGTH,
        "refusal": FinishReason.CONTENT_FILTER,
        # pause_turn (a server-tool loop paused) and future values: OTHER.
    }
)
"""The API's ``stop_reason`` values and the finish reasons they map to."""

_RETRYABLE_TYPES: Final[frozenset[str]] = frozenset(
    {"overloaded_error", "api_error", "timeout_error"}
)
_MAX_MESSAGE_CHARS: Final[int] = 500
_ANTHROPIC_CONTEXT_WORDING: Final[tuple[str, ...]] = (
    "prompt is too long",
    "exceed context limit",
    "context window",
)


def is_context_length_error(error_type: str, message: str) -> bool:
    """Whether an API error says the request did not fit the context window."""
    if error_type == "request_too_large":
        return True
    if error_type != "invalid_request_error":
        return False
    lowered = message.lower()
    return is_context_length_message(message) or any(
        wording in lowered for wording in _ANTHROPIC_CONTEXT_WORDING
    )


def error_from_event(payload: Mapping[str, Any]) -> ProviderError:
    """Build the typed error for an ``error`` event sent inside a 200 stream.

    ``overloaded_error`` (the in-stream form of HTTP 529), ``api_error`` and
    ``timeout_error`` are ``ProviderUnavailable`` and ``rate_limit_error`` is
    ``RateLimited``: both are retried when nothing has been streamed yet. A
    prompt that is too long is ``ContextLengthExceeded``; anything else is a
    plain ``ProviderError``.
    """
    error = payload.get("error")
    detail = error if isinstance(error, Mapping) else payload
    error_type = str(detail.get("type") or "error")
    text = str(detail.get("message") or "")[:_MAX_MESSAGE_CHARS]
    message = f"model server reported an error: {error_type}" + (f": {text}" if text else "")
    if is_context_length_error(error_type, text):
        return ContextLengthExceeded(message)
    if error_type == "rate_limit_error":
        return RateLimited(message)
    if error_type in _RETRYABLE_TYPES:
        return ProviderUnavailable(message)
    return ProviderError(message)


@dataclass(slots=True)
class _Block:
    """One content block while it is being received."""

    kind: str
    call_index: int = -1
    call_id: str = ""
    name: str = ""
    text: list[str] = field(default_factory=list)
    signature: list[str] = field(default_factory=list)
    data: str | None = None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _str(value: object) -> str:
    return value if isinstance(value, str) else ""


def _int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


class MessageAssembler:
    """Builds the stream items of one Anthropic response from its events."""

    def __init__(self, tools: Sequence[ToolSpec]) -> None:
        """Create the assembler for a request that offered ``tools``."""
        self._tools: Final[Sequence[ToolSpec]] = tools
        self._open: Final[dict[int, _Block]] = {}
        self._held_call: _Block | None = None
        self._calls = 0
        self._usage: Final[dict[str, Any]] = {}
        self._stop_reason: str | None = None
        self._stopped = False

    def accept(self, event: Mapping[str, Any]) -> list[StreamItem]:
        """Take the next event; return the items it completes.

        Raises:
            ProviderError: The event is an ``error`` event (typed as described in
                :func:`error_from_event`).
        """
        kind = event.get("type")
        if kind == "content_block_delta":
            return self._delta(_int(event.get("index")), _mapping(event.get("delta")))
        if kind == "content_block_start":
            return self._start(_int(event.get("index")), _mapping(event.get("content_block")))
        if kind == "content_block_stop":
            return self._stop(_int(event.get("index")))
        if kind == "message_start":
            self._usage.update(_mapping(_mapping(event.get("message")).get("usage")))
        elif kind == "message_delta":
            reason = _mapping(event.get("delta")).get("stop_reason")
            if isinstance(reason, str):
                self._stop_reason = reason
            usage = _mapping(event.get("usage"))
            self._usage.update({key: value for key, value in usage.items() if value is not None})
        elif kind == "message_stop":
            self._stopped = True
        elif kind == "error":
            raise error_from_event(event)
        return []  # ping, and event types this client does not know

    def accept_message(self, message: Mapping[str, Any]) -> list[StreamItem]:
        """Take a whole, non-streamed ``Message`` (a server that ignored ``stream``).

        Raises:
            ProviderError: The document is an error object, not a message.
        """
        if message.get("type") == "error" or "content" not in message:
            raise error_from_event(message)
        items = self.accept({"type": "message_start", "message": message})
        content = message.get("content")
        for index, block in enumerate(content if isinstance(content, list) else []):
            items += self.accept(
                {"type": "content_block_start", "index": index, "content_block": block}
            )
            items += self.accept({"type": "content_block_stop", "index": index})
        delta = {"stop_reason": message.get("stop_reason")}
        items += self.accept({"type": "message_delta", "delta": delta})
        items += self.accept({"type": "message_stop"})
        return items

    def finish(self) -> list[StreamItem]:
        """Close the response and return its final items.

        Raises:
            ProviderUnavailable: The stream ended without a stop reason and
                without ``message_stop``: the connection was cut.
        """
        if self._stop_reason is None and not self._stopped:
            raise ProviderUnavailable("the response stream ended before the model finished")
        truncated = STOP_REASONS.get(self._stop_reason or "") is FinishReason.LENGTH
        # A tool call still open was cut off: complete it as such, in block order.
        unfinished = [block for _, block in sorted(self._open.items()) if block.kind == "tool_use"]
        self._open.clear()
        held, self._held_call = self._held_call, None
        items: list[StreamItem] = []
        if held is not None:
            items.append(self._complete(held, truncated=truncated and not unfinished))
        items.extend(self._complete(block, truncated=True) for block in unfinished)
        report = self._usage_report()
        if report is not None:
            items.append(report)
        items.append(Finish(self._finish_reason(), self._stop_reason))
        return items

    # --- blocks -----------------------------------------------------------------------

    def _start(self, index: int | None, block: Mapping[str, Any]) -> list[StreamItem]:
        if index is None:
            return []
        items = self._release_held_call()
        kind = _str(block.get("type"))
        state = _Block(kind)
        self._open[index] = state
        if kind == "text":
            text = _str(block.get("text"))
            if text:
                items.append(TextDelta(text))
        elif kind == "thinking":
            text = _str(block.get("thinking"))
            if text:
                state.text.append(text)
                items.append(ReasoningDelta(text))
            signature = _str(block.get("signature"))
            if signature:
                state.signature.append(signature)
        elif kind == "redacted_thinking":
            state.data = _str(block.get("data"))
        elif kind == "tool_use":
            state.call_index = self._calls
            self._calls += 1
            state.call_id = _str(block.get("id"))
            state.name = _str(block.get("name"))
            given = block.get("input")
            if isinstance(given, Mapping) and given:
                state.text.append(canonical_json(given))  # a block that arrived whole
            items.append(
                ToolCallDelta(
                    state.call_index,
                    id=state.call_id or None,
                    name=state.name or None,
                    arguments="".join(state.text),
                )
            )
        return items

    def _delta(self, index: int | None, delta: Mapping[str, Any]) -> list[StreamItem]:
        block = self._open.get(index) if index is not None else None
        if block is None:
            return []
        kind = delta.get("type")
        if kind == "text_delta" and block.kind == "text":
            text = _str(delta.get("text"))
            return [TextDelta(text)] if text else []
        if kind == "thinking_delta" and block.kind == "thinking":
            text = _str(delta.get("thinking"))
            if not text:
                return []  # the reasoning text is omitted; only the signature comes
            block.text.append(text)
            return [ReasoningDelta(text)]
        if kind == "signature_delta" and block.kind == "thinking":
            block.signature.append(_str(delta.get("signature")))
        elif kind == "input_json_delta" and block.kind == "tool_use":
            piece = _str(delta.get("partial_json"))
            if piece:
                block.text.append(piece)
                return [ToolCallDelta(block.call_index, arguments=piece)]
        return []

    def _stop(self, index: int | None) -> list[StreamItem]:
        block = self._open.pop(index, None) if index is not None else None
        if block is None:
            return []
        if block.kind == "thinking":
            text, signature = "".join(block.text), "".join(block.signature)
            if not text and not signature:
                return []
            return [ReasoningComplete(ReasoningPart(text=text, signature=signature or None))]
        if block.kind == "redacted_thinking":
            return [ReasoningComplete(ReasoningPart(text="", redacted_data=block.data or ""))]
        if block.kind == "tool_use":
            items = self._release_held_call()
            self._held_call = block
            return items
        return []

    def _release_held_call(self) -> list[StreamItem]:
        """Emit the finished call that was waiting: more output follows it."""
        held, self._held_call = self._held_call, None
        return [self._complete(held, truncated=False)] if held is not None else []

    def _complete(self, block: _Block, *, truncated: bool) -> ToolCallComplete:
        # No input deltas at all is how a call without arguments arrives.
        arguments = "".join(block.text) or "{}"
        call = parse_native_call(block.name, arguments, self._tools, truncated=truncated)
        return ToolCallComplete(index=block.call_index, id=ToolCallId(block.call_id), call=call)

    # --- closing items ----------------------------------------------------------------

    def _finish_reason(self) -> FinishReason:
        has_calls = self._calls > 0
        if self._stop_reason is None:
            return FinishReason.TOOL_CALLS if has_calls else FinishReason.OTHER
        reason = STOP_REASONS.get(self._stop_reason, FinishReason.OTHER)
        if reason is FinishReason.LENGTH or reason is FinishReason.CONTENT_FILTER:
            return reason
        if has_calls:
            return FinishReason.TOOL_CALLS
        # The server announced tool use but no call arrived: the turn just ends.
        return FinishReason.STOP if reason is FinishReason.TOOL_CALLS else reason

    def _usage_report(self) -> UsageReport | None:
        if not self._usage:
            return None
        uncached = _int(self._usage.get("input_tokens"))
        created = _int(self._usage.get("cache_creation_input_tokens"))
        read = _int(self._usage.get("cache_read_input_tokens"))
        details = _mapping(self._usage.get("output_tokens_details"))
        return UsageReport(
            Usage(
                input_tokens=(
                    None if uncached is None else uncached + (created or 0) + (read or 0)
                ),
                output_tokens=_int(self._usage.get("output_tokens")),
                cached_input_tokens=read,
                reasoning_tokens=_int(details.get("thinking_tokens")),
                cache_creation_input_tokens=created,
            )
        )
