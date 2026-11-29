"""Turns Chat Completions stream chunks into stream items.

:class:`ResponseAssembler` is fed the decoded JSON of each chunk of one response
and returns the items to yield. Content passes through two filters
(``contentfilter``): a leading ``<think>`` block becomes reasoning, and text that
may be a tool call written into the text is held back instead of being shown. The
assembler keeps what the end of the response needs: the held text, the native tool
calls being built (by ``index``), the finish reason and the usage.
:meth:`ResponseAssembler.finish` then parses and repairs the tool calls, releases
held text that was not a call, and closes the response.

No I/O happens here, so the whole stream logic is tested with plain dicts.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

from atrox.core.errors import ProviderUnavailable
from atrox.core.ids import ToolCallId
from atrox.core.messages import ToolSpec, Usage
from atrox.core.serialization import canonical_json
from atrox.providers.base import (
    Finish,
    FinishReason,
    ReasoningDelta,
    StreamItem,
    TextDelta,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.contentfilter import Holdback, ThinkSplitter
from atrox.providers.errormap import error_from_payload
from atrox.providers.toolcalls import (
    CallFormat,
    CallSource,
    ParsedToolCall,
    extract_leaked_calls,
    parse_native_call,
)

__all__ = ["ResponseAssembler"]

_FINISH_REASONS: Final[Mapping[str, FinishReason]] = MappingProxyType(
    {
        "stop": FinishReason.STOP,
        "eos": FinishReason.STOP,
        "end_turn": FinishReason.STOP,
        "tool_calls": FinishReason.TOOL_CALLS,
        "function_call": FinishReason.TOOL_CALLS,
        "length": FinishReason.LENGTH,
        "max_tokens": FinishReason.LENGTH,
        "content_filter": FinishReason.CONTENT_FILTER,
    }
)
# Reasoning is only searched for calls in formats with explicit tags: a JSON object
# in reasoning is usually the model drafting, not calling.
_REASONING_FORMATS: Final[frozenset[CallFormat]] = frozenset(
    {CallFormat.QWEN_XML, CallFormat.HERMES}
)


@dataclass(slots=True)
class _PartialCall:
    index: int
    id: str = ""
    name: str = ""
    arguments: list[str] = field(default_factory=list)


def _int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value) if value >= 0 else None


def _float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if value >= 0 else None


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


class ResponseAssembler:
    """Builds the items of one response from its stream chunks."""

    def __init__(
        self,
        tools: Sequence[ToolSpec],
        leaked_call_formats: Sequence[CallFormat],
        new_call_id: Callable[[], ToolCallId],
        *,
        content_may_start_in_think: bool = False,
    ) -> None:
        """Create the assembler for one response.

        Args:
            tools: The tools offered in the request (for validation and repair).
            leaked_call_formats: Formats to look for when no native call arrived.
            new_call_id: Makes an id for a call the server gave none.
            content_may_start_in_think: Whether the content may begin inside a
                think block opened by the prompt, closed by a lone ``</think>``.
        """
        self._tools: Final[tuple[ToolSpec, ...]] = tuple(tools)
        self._formats: Final[tuple[CallFormat, ...]] = tuple(leaked_call_formats)
        self._new_call_id: Final[Callable[[], ToolCallId]] = new_call_id
        self._reasoning_formats: Final[tuple[CallFormat, ...]] = tuple(
            fmt for fmt in self._formats if fmt in _REASONING_FORMATS
        )
        # Without tools nothing can be a call, so nothing is held back.
        self._think: Final[ThinkSplitter] = ThinkSplitter(
            may_be_unopened=content_may_start_in_think
        )
        self._text_hold: Final[Holdback] = Holdback(self._formats if self._tools else ())
        self._reasoning_hold = Holdback(self._reasoning_formats if self._tools else ())
        self._content: list[str] = []  # answer text shown so far
        self._calls: list[_PartialCall] = []  # in order of arrival
        self._open_calls: dict[int, _PartialCall] = {}  # wire index -> latest call
        self._reasoning_pieces = 0
        self._finish_raw: str | None = None
        self._usage: Mapping[str, Any] | None = None
        self._timings: Mapping[str, Any] | None = None

    def accept(self, chunk: Mapping[str, Any]) -> list[StreamItem]:
        """Take one decoded chunk and return the items it produces.

        Raises:
            ContextLengthExceeded: The chunk is an error saying the prompt did not
                fit.
            ProviderError: The chunk is any other error object.
        """
        if chunk.get("error"):
            raise error_from_payload(chunk)
        usage = chunk.get("usage")
        if isinstance(usage, Mapping):
            self._usage = usage
        timings = chunk.get("timings")
        if isinstance(timings, Mapping):
            self._timings = timings
        items: list[StreamItem] = []
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return items
        choice = _mapping(choices[0])
        delta = _mapping(choice.get("delta") or choice.get("message"))
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            self._think.reasoning_seen()
            self._reasoning_pieces += 1
            items.extend(self._show_reasoning(reasoning))
        content = delta.get("content")
        if isinstance(content, str) and content:
            items.extend(self._show_content(self._think.feed(content)))
        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            items.extend(self._accept_call(_mapping(piece)) for piece in tool_calls)
        finish = choice.get("finish_reason")
        if isinstance(finish, str) and finish:
            self._finish_raw = finish
        return items

    def _accept_call(self, piece: Mapping[str, Any]) -> ToolCallDelta:
        function = _mapping(piece.get("function"))
        call_id = piece.get("id") if isinstance(piece.get("id"), str) else None
        name = function.get("name") if isinstance(function.get("name"), str) else None
        fragment = function.get("arguments")
        if isinstance(fragment, Mapping):  # some servers send the object, not text
            fragment = canonical_json(fragment)
        if not isinstance(fragment, str):
            fragment = ""
        index = _int(piece.get("index"))
        if index is None:
            # No index: a piece that names a function starts a new call, any other
            # piece continues the latest one.
            latest = max(self._open_calls, default=-1)
            index = latest + 1 if name or latest < 0 else latest
        call = self._open_calls.get(index)
        if call is None or (call_id and call.id and call_id != call.id):
            # A new id on a used index is a new call: some servers send every call
            # with index 0, and merging them would run one call with the other's
            # name.
            call = _PartialCall(index)
            self._calls.append(call)
            self._open_calls[index] = call
        if call_id:
            call.id = call_id
        if name:
            call.name = name
        call.arguments.append(fragment)
        return ToolCallDelta(index=index, id=call_id or None, name=name or None, arguments=fragment)

    def _show_text(self, text: str) -> list[StreamItem]:
        shown = self._text_hold.feed(text)
        if not shown:
            return []
        self._content.append(shown)
        return [TextDelta(shown)]

    def _show_reasoning(self, text: str) -> list[StreamItem]:
        shown = self._reasoning_hold.feed(text)
        return [ReasoningDelta(shown)] if shown else []

    def _show_content(self, pieces: Sequence[tuple[bool, str]]) -> list[StreamItem]:
        """Route the output of the think splitter to its channel."""
        items: list[StreamItem] = []
        for is_reasoning, piece in pieces:
            if is_reasoning:
                items.extend(self._show_reasoning(piece))
                continue
            if piece.strip():
                # The answer has started: reasoning is only searched for calls when
                # there is no answer, so held reasoning is released now, before
                # the text, and no longer held.
                held = self._reasoning_hold.release()
                self._reasoning_hold = Holdback(())
                if held:
                    items.append(ReasoningDelta(held))
            items.extend(self._show_text(piece))
        return items

    @property
    def saw_reasoning_channel(self) -> bool:
        """Whether the server sent reasoning on its own channel in this response."""
        return self._reasoning_pieces > 0

    def finish(self, *, done: bool) -> list[StreamItem]:
        """Close the response and return its final items.

        Text that was held back as a possible tool call is resolved here: it
        becomes tool calls, or it is released as ordinary deltas.

        Args:
            done: Whether the server sent its end-of-stream marker.

        Raises:
            ProviderUnavailable: The stream ended without a finish reason and
                without the end marker: the connection was cut.
        """
        if self._finish_raw is None and not done:
            raise ProviderUnavailable("the response stream ended before the model finished")
        truncated = _FINISH_REASONS.get(self._finish_raw or "") is FinishReason.LENGTH
        items = self._show_content(self._think.flush())
        text = self._text_hold.release()
        reasoning = self._reasoning_hold.release()
        calls = self._native_calls(truncated=truncated)
        if not calls and self._tools and not truncated:
            # A cut-off response is never searched: half a call must not run.
            leaked = extract_leaked_calls(text, self._tools, formats=self._formats)
            if leaked.calls:
                text = leaked.cleaned_text
            elif not ("".join(self._content) + text).strip():
                leaked = extract_leaked_calls(
                    reasoning,
                    self._tools,
                    formats=self._reasoning_formats,
                    source=CallSource.REASONING,
                )
                if leaked.calls:
                    reasoning = leaked.cleaned_text
            calls = [self._complete(index, call, "") for index, call in enumerate(leaked.calls)]
        if reasoning:
            items.append(ReasoningDelta(reasoning))
        if text:
            items.append(TextDelta(text))
        items.extend(calls)
        report = self._usage_report()
        if report is not None:
            items.append(report)
        items.append(Finish(self._finish_reason(has_calls=bool(calls)), self._finish_raw))
        return items

    def _native_calls(self, *, truncated: bool) -> list[ToolCallComplete]:
        completed: list[ToolCallComplete] = []
        ordered = sorted(self._calls, key=lambda call: call.index)  # stable
        for position, partial in enumerate(ordered):
            parsed = parse_native_call(
                partial.name,
                "".join(partial.arguments),
                self._tools,
                truncated=truncated and partial is ordered[-1],
            )
            completed.append(self._complete(position, parsed, partial.id))
        return completed

    def _complete(self, index: int, call: ParsedToolCall, call_id: str) -> ToolCallComplete:
        return ToolCallComplete(
            index=index,
            id=ToolCallId(call_id) if call_id else self._new_call_id(),
            call=call,
        )

    def _finish_reason(self, *, has_calls: bool) -> FinishReason:
        if self._finish_raw is None:
            return FinishReason.TOOL_CALLS if has_calls else FinishReason.OTHER
        reason = _FINISH_REASONS.get(self._finish_raw, FinishReason.OTHER)
        if reason is FinishReason.LENGTH or reason is FinishReason.CONTENT_FILTER:
            return reason
        if has_calls:
            return FinishReason.TOOL_CALLS
        # The server announced tool calls but none arrived: the turn just ends.
        return FinishReason.STOP if reason is FinishReason.TOOL_CALLS else reason

    def _usage_report(self) -> UsageReport | None:
        if self._usage is None and self._timings is None:
            return None
        usage = self._usage or {}
        raw_timings = self._timings or {}
        timings = (
            Timings(
                prompt_tokens_evaluated=_int(raw_timings.get("prompt_n")),
                prompt_tokens_cached=_int(raw_timings.get("cache_n")),
                prompt_ms=_float(raw_timings.get("prompt_ms")),
                output_tokens=_int(raw_timings.get("predicted_n")),
                output_ms=_float(raw_timings.get("predicted_ms")),
                output_tokens_per_second=_float(raw_timings.get("predicted_per_second")),
            )
            if self._timings is not None
            else None
        )
        input_tokens = _int(usage.get("prompt_tokens"))
        output_tokens = _int(usage.get("completion_tokens"))
        cached = _int(_mapping(usage.get("prompt_tokens_details")).get("cached_tokens"))
        if timings is not None:
            if cached is None:
                cached = timings.prompt_tokens_cached
            if input_tokens is None and timings.prompt_tokens_evaluated is not None:
                input_tokens = timings.prompt_tokens_evaluated + (cached or 0)
            if output_tokens is None:
                output_tokens = timings.output_tokens
        return UsageReport(
            Usage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached,
                reasoning_tokens=_int(
                    _mapping(usage.get("completion_tokens_details")).get("reasoning_tokens")
                ),
            ),
            timings,
        )
