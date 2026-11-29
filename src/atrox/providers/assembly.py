"""Turns Chat Completions stream chunks into stream items.

:class:`ResponseAssembler` is fed the decoded JSON of each chunk of one response
and returns the items to yield. It keeps what the end of the response needs: the
text of both channels, the tool calls being built (by ``index``), the finish
reason and the usage. :meth:`ResponseAssembler.finish` then parses and repairs the
tool calls and closes the response.

No I/O happens here, so the whole stream logic is tested with plain dicts.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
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
    TextCorrection,
    TextDelta,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.errormap import error_from_payload
from atrox.providers.toolcalls import (
    CallFormat,
    CallSource,
    ParsedToolCall,
    extract_leaked_calls,
    parse_native_call,
)

__all__ = ["ResponseAssembler"]

_FINISH_REASONS: Final[dict[str, FinishReason]] = {
    "stop": FinishReason.STOP,
    "eos": FinishReason.STOP,
    "end_turn": FinishReason.STOP,
    "tool_calls": FinishReason.TOOL_CALLS,
    "function_call": FinishReason.TOOL_CALLS,
    "length": FinishReason.LENGTH,
    "max_tokens": FinishReason.LENGTH,
    "content_filter": FinishReason.CONTENT_FILTER,
}
# Reasoning is only searched for calls in formats with explicit tags: a JSON object
# in reasoning is usually the model drafting, not calling.
_REASONING_FORMATS: Final[frozenset[CallFormat]] = frozenset(
    {CallFormat.QWEN_XML, CallFormat.HERMES}
)


@dataclass(slots=True)
class _PartialCall:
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
    ) -> None:
        """Create the assembler for one response.

        Args:
            tools: The tools offered in the request (for validation and repair).
            leaked_call_formats: Formats to look for when no native call arrived.
            new_call_id: Makes an id for a call the server gave none.
        """
        self._tools: Final[tuple[ToolSpec, ...]] = tuple(tools)
        self._formats: Final[tuple[CallFormat, ...]] = tuple(leaked_call_formats)
        self._new_call_id: Final[Callable[[], ToolCallId]] = new_call_id
        self._content: list[str] = []
        self._reasoning: list[str] = []
        self._calls: dict[int, _PartialCall] = {}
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
            self._reasoning.append(reasoning)
            items.append(ReasoningDelta(reasoning))
        content = delta.get("content")
        if isinstance(content, str) and content:
            self._content.append(content)
            items.append(TextDelta(content))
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
            latest = max(self._calls, default=-1)
            index = latest + 1 if name or latest < 0 else latest
        call = self._calls.setdefault(index, _PartialCall())
        if call_id:
            call.id = call_id
        if name:
            call.name = name
        call.arguments.append(fragment)
        return ToolCallDelta(index=index, id=call_id or None, name=name or None, arguments=fragment)

    def finish(self, *, done: bool) -> list[StreamItem]:
        """Close the response and return its final items.

        Args:
            done: Whether the server sent its end-of-stream marker.

        Raises:
            ProviderUnavailable: The stream ended without a finish reason and
                without the end marker: the connection was cut.
        """
        if self._finish_raw is None and not done:
            raise ProviderUnavailable("the response stream ended before the model finished")
        truncated = _FINISH_REASONS.get(self._finish_raw or "") is FinishReason.LENGTH
        items: list[StreamItem] = []
        calls = self._native_calls(truncated=truncated)
        if not calls and self._tools and not truncated:
            calls = self._leaked_calls(items)
        items.extend(calls)
        report = self._usage_report()
        if report is not None:
            items.append(report)
        items.append(Finish(self._finish_reason(has_calls=bool(calls)), self._finish_raw))
        return items

    def _native_calls(self, *, truncated: bool) -> list[ToolCallComplete]:
        completed: list[ToolCallComplete] = []
        last = max(self._calls, default=-1)
        for position, index in enumerate(sorted(self._calls)):
            partial = self._calls[index]
            parsed = parse_native_call(
                partial.name,
                "".join(partial.arguments),
                self._tools,
                truncated=truncated and index == last,
            )
            completed.append(self._complete(position, parsed, partial.id))
        return completed

    def _leaked_calls(self, items: list[StreamItem]) -> list[ToolCallComplete]:
        content = "".join(self._content)
        leaked = extract_leaked_calls(content, self._tools, formats=self._formats)
        if leaked.calls:
            items.append(TextCorrection("content", leaked.cleaned_text))
        elif not content.strip():
            formats = [fmt for fmt in self._formats if fmt in _REASONING_FORMATS]
            leaked = extract_leaked_calls(
                "".join(self._reasoning),
                self._tools,
                formats=formats,
                source=CallSource.REASONING,
            )
            if leaked.calls:
                items.append(TextCorrection("reasoning", leaked.cleaned_text))
        return [self._complete(index, call, "") for index, call in enumerate(leaked.calls)]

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
