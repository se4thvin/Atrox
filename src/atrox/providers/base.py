"""The provider contract: what a model client accepts and what it streams back.

A :class:`Provider` turns neutral messages (``atrox.core.messages``) and tool specs
into one model response, delivered as a stream of :data:`StreamItem` values. The
items are plain data owned by this layer; the engine translates them into protocol
events and into an ``AssistantMessage``.

Order of items in one response:

1. any number of :class:`ReasoningDelta`, :class:`TextDelta` and
   :class:`ToolCallDelta`, as the model produces them;
2. after the model stopped: any text that was held back and turned out not to be
   a tool call (as ordinary deltas), then one :class:`ToolCallComplete` per tool
   call, in call order;
3. at most one :class:`UsageReport`;
4. exactly one :class:`Finish`, always last.

A provider whose wire format is made of ordered blocks (Anthropic Messages) emits
the items that become history parts *in block order*, between the deltas: a
:class:`ReasoningComplete` when a reasoning block ends and each
:class:`ToolCallComplete` where its call stands in the response. Such a response
must be replayed with its blocks in the same order, so a consumer builds the
``AssistantMessage`` in arrival order: text deltas between two part items form
one ``TextPart``, a :class:`ReasoningComplete` is a ``ReasoningPart`` that
replaces the reasoning deltas received since the previous part, and a
:class:`ToolCallComplete` is a ``ToolCallPart``. Reasoning deltas that are never
followed by a :class:`ReasoningComplete` (Chat Completions) form a part of their
own, without a signature.

Deltas are final: text that might be a tool call written into the answer is held
back by the provider until it is known to be a call or plain text, so nothing a
front end has shown is ever taken back. The concatenated deltas of a channel are
its text for history.

A failure of the *call* (server unreachable, context too long) is raised as a
``core.errors.ProviderError``. A failure of the *model* (a malformed tool call) is
never raised: it arrives as a ``ToolCallComplete`` with status ``INVALID`` and a
message to send back to the model.
"""

from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Literal, Protocol, TypeAlias, runtime_checkable

from atrox.core.ids import ToolCallId
from atrox.core.messages import Message, ReasoningPart, ToolCallPart, ToolSpec, Usage
from atrox.providers.toolcalls import CallStatus, ParsedToolCall

__all__ = [
    "Finish",
    "FinishReason",
    "Provider",
    "ReasoningComplete",
    "ReasoningDelta",
    "StreamItem",
    "StreamSettings",
    "TextDelta",
    "ThinkingEffort",
    "Timings",
    "ToolCallComplete",
    "ToolCallDelta",
    "UsageReport",
]


class ThinkingEffort(StrEnum):
    """How much the model should reason before answering."""

    OFF = "off"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class FinishReason(StrEnum):
    """Why the model stopped.

    ``STOP``: the model ended its answer; with no tool calls, the turn is done.
    ``TOOL_CALLS``: the response contains at least one tool call (valid or not).
    ``LENGTH``: the output limit was reached; text and calls may be incomplete.
    ``CONTENT_FILTER``: the server withheld output.
    ``OTHER``: a reason this client does not know; see ``Finish.raw``.
    """

    STOP = "stop"
    TOOL_CALLS = "tool_calls"
    LENGTH = "length"
    CONTENT_FILTER = "content_filter"
    OTHER = "other"


@dataclass(frozen=True, slots=True)
class StreamSettings:
    """Per-call settings. ``None`` means "use the model profile's default".

    Attributes:
        max_output_tokens: Output limit for this call (reasoning included).
        thinking: Reasoning effort.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        top_k: Top-k sampling cut-off.
        stop: Stop sequences.
        tool_choice: ``auto`` lets the model decide, ``none`` forbids tool calls,
            ``required`` forces one. ``None`` sends nothing (server default:
            ``auto``). A model that cannot be forced (see
            ``ModelProfile.forced_tool_choice``) gets ``auto`` for ``required``.
        response_format: Constrains the output; passed through unchanged as the
            request's ``response_format`` (e.g. ``{"type": "json_schema",
            "json_schema": {...}}``). Meant for constrained retries after
            repeated tool-call failures. Treat as read-only.
        grammar: A GBNF grammar; passed through unchanged as ``grammar``
            (llama-server; other servers ignore or reject it).
    """

    max_output_tokens: int | None = None
    thinking: ThinkingEffort | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    stop: tuple[str, ...] = ()
    tool_choice: Literal["auto", "none", "required"] | None = None
    response_format: Mapping[str, Any] | None = None
    grammar: str | None = None


@dataclass(frozen=True, slots=True)
class TextDelta:
    """A piece of the answer text."""

    text: str


@dataclass(frozen=True, slots=True)
class ReasoningDelta:
    """A piece of the model's reasoning ("thinking")."""

    text: str


@dataclass(frozen=True, slots=True)
class ReasoningComplete:
    """One finished reasoning block, as the history part to store for it.

    Only providers that sign their reasoning emit this (Anthropic thinking
    blocks): the part carries the signature, or the opaque data of a redacted
    block, which must be sent back unchanged and in the same position. Its
    ``text`` is what the preceding :class:`ReasoningDelta` items added up to (it
    is empty when the provider keeps the reasoning to itself).

    Attributes:
        part: The reasoning block as a history content part.
    """

    part: ReasoningPart


@dataclass(frozen=True, slots=True)
class ToolCallDelta:
    """A piece of a native tool call that is still being streamed.

    For display only; the usable call arrives as :class:`ToolCallComplete`.

    Attributes:
        index: Position of the call in the response.
        id: The call id, on the piece that carries it.
        name: The tool name, on the piece that carries it.
        arguments: The next fragment of the arguments text.
    """

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass(frozen=True, slots=True)
class ToolCallComplete:
    """One finished tool call, parsed, repaired and validated.

    Attributes:
        index: Position of the call in the response.
        id: The call id (from the server, or generated when it gave none or the
            call was recovered from text).
        call: Name, arguments, status, repairs and, for an invalid call, the
            feedback message for the model.
    """

    index: int
    id: ToolCallId
    call: ParsedToolCall

    @property
    def part(self) -> ToolCallPart:
        """The call as a history content part."""
        return ToolCallPart(
            id=self.id,
            name=self.call.name,
            arguments=self.call.arguments,
            parsed=self.call.parsed,
        )

    @property
    def repaired(self) -> bool:
        """Whether the call is usable only thanks to a repair."""
        return self.call.status is CallStatus.REPAIRED

    @property
    def valid(self) -> bool:
        """Whether the call can be run."""
        return self.call.status is not CallStatus.INVALID


@dataclass(frozen=True, slots=True)
class Timings:
    """Server-side timings, as llama.cpp reports them. ``None`` means "not reported".

    Attributes:
        prompt_tokens_evaluated: Prompt tokens actually processed (not from cache).
        prompt_tokens_cached: Prompt tokens reused from the server's cache.
        prompt_ms: Time spent processing the prompt.
        output_tokens: Tokens generated.
        output_ms: Time spent generating.
        output_tokens_per_second: Generation speed.
    """

    prompt_tokens_evaluated: int | None = None
    prompt_tokens_cached: int | None = None
    prompt_ms: float | None = None
    output_tokens: int | None = None
    output_ms: float | None = None
    output_tokens_per_second: float | None = None


@dataclass(frozen=True, slots=True)
class UsageReport:
    """Token counts for the call, and timings when the server reports them."""

    usage: Usage
    timings: Timings | None = None


@dataclass(frozen=True, slots=True)
class Finish:
    """The last item of every response.

    Attributes:
        reason: Why the model stopped, normalised.
        raw: The finish reason exactly as the server sent it, if it sent one.
    """

    reason: FinishReason
    raw: str | None = None


StreamItem: TypeAlias = (
    TextDelta
    | ReasoningDelta
    | ReasoningComplete
    | ToolCallDelta
    | ToolCallComplete
    | UsageReport
    | Finish
)
"""Anything a provider yields while streaming one response."""


@runtime_checkable
class Provider(Protocol):
    """A model client. Implementations: Chat Completions, Anthropic, the scripted fake."""

    def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        settings: StreamSettings,
    ) -> AsyncGenerator[StreamItem, None]:
        """Send the conversation and stream the model's response.

        The request is made when iteration starts. To stop early, cancel the
        consuming task or close the generator (``contextlib.aclosing``); the
        connection is then released. A consumer that may stop early without
        being cancelled must use ``aclosing``, otherwise the connection stays
        open until the generator is garbage-collected.

        Args:
            messages: The whole history, oldest first.
            tools: The tools the model may call, in their fixed order.
            settings: Per-call settings.

        Returns:
            The response items, in the order described in the module docstring.

        Raises:
            ContextLengthExceeded: The request does not fit the context window.
            RateLimited: The server kept asking to slow down.
            ProviderUnavailable: The server could not be reached, timed out or
                failed (after retries, where retrying was possible).
            ProviderError: Any other failed call (bad request, bad credentials).
        """
        ...

    def count_tokens(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> int:
        """Estimate the prompt size of a request, in tokens (best effort)."""
        ...

    async def close(self) -> None:
        """Release the provider's resources (connections). Safe to call twice."""
        ...
