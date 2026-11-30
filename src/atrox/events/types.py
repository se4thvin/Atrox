"""The event types of the ATROX protocol.

The engine never prints (``docs/ARCHITECTURE.md`` section 5): it publishes the typed
events below and front ends render them. ``docs/PROTOCOL.md`` documents every type
with an example line; a test keeps the two in step.

Two kinds of object:

* An **event** (a subclass of :class:`Event`) is what happened. It has a ``type`` tag
  and its own fields, and is all an emitter builds: ``TurnStarted(turn_id=...)``.
* An :class:`Envelope` is one event as it travelled on a session's bus: the event
  plus ``session_id``, ``seq``, ``ts`` and ``protocol_version``. Only the bus creates
  envelopes, so the sequence number and timestamp are assigned in one place and an
  event without them cannot be mistaken for one that has them.

On the wire the two are one flat JSON object (see :mod:`atrox.events.codec`), which
is why no event field may be named like an envelope field.

Design notes:

* **Frozen pydantic models**, like the message types in ``atrox.core``, which the
  events embed (``Usage``, ``ToolCallPart``, ``AssistantMessage``).
* **Durations are whole milliseconds** (``*_ms`` integers) and counts are integers,
  so an event never contains a float.
* **Scalars are strict.** A declared integer must be an integer and a declared
  boolean a boolean: ``"7"``, ``7.0`` and ``true``-for-1 are rejected, so a
  writer bug shows up at the first reader instead of being papered over.
* **Open vocabularies are strings.** Fields such as ``finish_reason`` or ``reason``
  list their known values in the docstring but accept any string, so a newer writer
  can add a value without breaking an older reader. ``Literal`` is used only where
  the set is closed by construction.
* **Stream deltas are redundant by design.** Everything a delta carries is repeated
  in a later lifecycle event (``model.response_complete`` has the whole response,
  ``tool.completed`` the result), so the bus may merge or drop deltas for a slow
  subscriber without losing information.
"""

from collections.abc import Mapping
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Annotated, Any, ClassVar, Final, Literal, TypeAlias, get_args

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    SerializeAsAny,
    StrictBool,
    StrictInt,
    Tag,
    field_validator,
    model_serializer,
)

from atrox.core import (
    AssistantMessage,
    GoalId,
    ReasoningPart,
    SessionId,
    TextPart,
    ToolCallId,
    ToolCallPart,
    TurnId,
    Usage,
)

__all__ = [
    "ENVELOPE_FIELDS",
    "EVENT_TYPES",
    "PROTOCOL_VERSION",
    "ApprovalRequested",
    "ApprovalResolved",
    "CompactionCompleted",
    "CompactionFailed",
    "CompactionProgress",
    "CompactionStarted",
    "ContentPart",
    "ContextBudgetUpdated",
    "ContextMaskApplied",
    "Envelope",
    "ErrorEvent",
    "Event",
    "GoalEnded",
    "GoalProgress",
    "GoalStarted",
    "GoalVerified",
    "InterruptRequested",
    "KnownEvent",
    "LoopGuardTriggered",
    "MemoryWritten",
    "ModelReasoningDelta",
    "ModelRequestStarted",
    "ModelResponseComplete",
    "ModelResponseDiscarded",
    "ModelTextDelta",
    "ModelTimings",
    "ModelToolCallComplete",
    "ModelToolCallDelta",
    "PolicyModeChanged",
    "SessionEnded",
    "SessionStarted",
    "SessionTainted",
    "StateChanged",
    "SteeringDelivered",
    "SteeringQueued",
    "SubagentEnded",
    "SubagentEvent",
    "SubagentStarted",
    "ToolCallApproved",
    "ToolCallAwaitingApproval",
    "ToolCallCompleted",
    "ToolCallDenied",
    "ToolCallRequested",
    "ToolCallStarted",
    "ToolOutputChunk",
    "TraceTruncated",
    "TurnEnded",
    "TurnStarted",
    "UnknownEvent",
    "UnknownPart",
    "WarningEvent",
]

PROTOCOL_VERSION: Final[int] = 1
"""Version of the event protocol this code writes. See ``docs/PROTOCOL.md``."""

ENVELOPE_FIELDS: Final[frozenset[str]] = frozenset({"session_id", "seq", "ts", "protocol_version"})
"""Wire keys that belong to the envelope; no event may have a field with these names."""


class _Model(BaseModel):
    """Base for the value types in this module: immutable, unknown fields rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Event(_Model):
    """Base class of every event.

    Attributes:
        type: The event's type tag, e.g. ``"turn.started"``.
    """

    STREAM_DELTA: ClassVar[bool] = False
    """Whether this is a stream delta: high-rate, and repeated by a later lifecycle
    event, so the bus may merge or drop it for a subscriber that has fallen behind."""

    type: str

    def stream_key(self) -> tuple[object, ...] | None:
        """Return the identity of the stream a delta belongs to; ``None`` otherwise.

        Two deltas with equal keys are pieces of the same text, in ``seq`` order.
        """
        return None

    def merged_with(self, later: "Event", *, max_chars: int) -> "Event | None":
        """Return this event and ``later`` as one event, or ``None`` if they do not merge.

        Only stream deltas merge, and only with the next delta of the same stream
        (same type, same turn, same request or tool call). The bus uses this to
        coalesce deltas for a slow subscriber.

        Args:
            later: The event published after this one.
            max_chars: Upper bound for the text of the merged event; a merge that
                would exceed it is refused.
        """
        return None


# --- session and turn ---------------------------------------------------------------


class SessionStarted(Event):
    """A session began; always the first event of a session.

    Attributes:
        type: ``"session.started"``.
        model: Name of the model the session talks to.
        profile: Name of the model profile in use, if any.
        workspace: Workspace directory as the agent sees it, if any.
        parent_session_id: The session this one descends from: the session it
            was forked from, or the session that started it as a subagent.
            ``None`` for a session of its own, also when it is resumed.
        parent_relation: How it descends: ``"fork"`` or ``"subagent"``; ``None``
            without a parent.
        resumed: Whether this run continues a stored session (same id, ``seq``
            continues) instead of starting a new one.
    """

    type: Literal["session.started"] = "session.started"
    model: str
    profile: str | None = None
    workspace: str | None = None
    parent_session_id: SessionId | None = None
    parent_relation: str | None = None
    resumed: StrictBool = False


class SessionEnded(Event):
    """A session ended; always the last event of a session.

    Attributes:
        type: ``"session.ended"``.
        reason: Why: ``"completed"``, ``"interrupted"``, ``"error"`` or ``"limit"``.
        detail: Optional human-readable detail.
    """

    type: Literal["session.ended"] = "session.ended"
    reason: str
    detail: str | None = None


class TurnStarted(Event):
    """A turn began: a user message arrived and the agent starts answering it.

    Attributes:
        type: ``"turn.started"``.
        turn_id: Id of the turn.
        continues: For a turn that carries on an earlier one without a new user
            message (after an outage of the model server, or ``atrox --resume``
            in the same run): the id of that turn. ``None`` for a turn that
            answers a new user message, and when the earlier turn is not known
            (a session resumed in a new process).
    """

    type: Literal["turn.started"] = "turn.started"
    turn_id: TurnId
    continues: TurnId | None = None


class TurnEnded(Event):
    """A turn ended.

    Attributes:
        type: ``"turn.ended"``.
        turn_id: Id of the turn.
        reason: Why: ``"completed"`` (the model replied without a tool call),
            ``"denial_limit"`` (too many tool calls were denied),
            ``"interrupted"``, ``"error"``, ``"step_limit"``, ``"token_limit"``,
            ``"time_limit"``, ``"loop_guard"``, ``"no_progress"`` (the model kept
            answering with nothing usable), ``"context_overflow"`` or
            ``"provider_unavailable"``.
        detail: Optional human-readable explanation of ``reason``.
        steps: Number of model requests made in the turn.
    """

    type: Literal["turn.ended"] = "turn.ended"
    turn_id: TurnId
    reason: str
    steps: StrictInt = Field(ge=0)
    detail: str | None = None


# --- model stream -------------------------------------------------------------------


class ModelRequestStarted(Event):
    """A request was sent to the model.

    Attributes:
        type: ``"model.request_started"``.
        turn_id: Id of the turn.
        step: Number of this request within the turn, starting at 1.
        attempt: 1 for the first try, higher for retries of the same step.
        model: Name of the model called.
        message_count: Number of messages sent.
        tool_count: Number of tool definitions sent.
        purpose: What the request is for: ``"turn"`` (a step of the agent loop) or
            ``"handoff"`` (the harness asks the model for the ``progress.md``
            update before a compaction or at session end; the answer is not part
            of the history, and ``step`` is the step the request follows).
    """

    type: Literal["model.request_started"] = "model.request_started"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    attempt: StrictInt = Field(default=1, ge=1)
    model: str
    message_count: StrictInt = Field(ge=0)
    tool_count: StrictInt = Field(ge=0)
    purpose: str = "turn"


class ModelTextDelta(Event):
    """A piece of answer text arrived from the model (stream delta).

    Attributes:
        type: ``"model.text_delta"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        text: The new text.
    """

    STREAM_DELTA: ClassVar[bool] = True

    type: Literal["model.text_delta"] = "model.text_delta"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    text: str

    def stream_key(self) -> tuple[object, ...] | None:
        """Return the identity of the stream this delta belongs to."""
        return (self.type, self.turn_id, self.step)

    def merged_with(self, later: Event, *, max_chars: int) -> Event | None:
        """Append the text of the next delta of the same request."""
        if (
            not isinstance(later, ModelTextDelta)
            or (later.turn_id, later.step) != (self.turn_id, self.step)
            or len(self.text) + len(later.text) > max_chars
        ):
            return None
        return self.model_copy(update={"text": self.text + later.text})


class ModelReasoningDelta(Event):
    """A piece of reasoning ("thinking") text arrived from the model (stream delta).

    Attributes:
        type: ``"model.reasoning_delta"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        text: The new reasoning text.
    """

    STREAM_DELTA: ClassVar[bool] = True

    type: Literal["model.reasoning_delta"] = "model.reasoning_delta"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    text: str

    def stream_key(self) -> tuple[object, ...] | None:
        """Return the identity of the stream this delta belongs to."""
        return (self.type, self.turn_id, self.step)

    def merged_with(self, later: Event, *, max_chars: int) -> Event | None:
        """Append the text of the next reasoning delta of the same request."""
        if (
            not isinstance(later, ModelReasoningDelta)
            or (later.turn_id, later.step) != (self.turn_id, self.step)
            or len(self.text) + len(later.text) > max_chars
        ):
            return None
        return self.model_copy(update={"text": self.text + later.text})


class ModelToolCallDelta(Event):
    """A piece of a tool call arrived from the model (stream delta).

    Attributes:
        type: ``"model.tool_call_delta"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        index: Position of the tool call within the response, starting at 0.
        tool_call_id: The call's id, once the model server has sent it.
        name: The tool's name, once the model server has sent it.
        arguments_delta: The new piece of the raw arguments text.
    """

    STREAM_DELTA: ClassVar[bool] = True

    type: Literal["model.tool_call_delta"] = "model.tool_call_delta"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    index: StrictInt = Field(ge=0)
    tool_call_id: ToolCallId | None = None
    name: str | None = None
    arguments_delta: str = ""

    def stream_key(self) -> tuple[object, ...] | None:
        """Return the identity of the stream this delta belongs to."""
        return (self.type, self.turn_id, self.step, self.index)

    def merged_with(self, later: Event, *, max_chars: int) -> Event | None:
        """Append the arguments of the next delta of the same tool call."""
        if (
            not isinstance(later, ModelToolCallDelta)
            or (later.turn_id, later.step, later.index) != (self.turn_id, self.step, self.index)
            or len(self.arguments_delta) + len(later.arguments_delta) > max_chars
        ):
            return None
        return self.model_copy(
            update={
                "tool_call_id": later.tool_call_id or self.tool_call_id,
                "name": later.name or self.name,
                "arguments_delta": self.arguments_delta + later.arguments_delta,
            }
        )


class ModelToolCallComplete(Event):
    """The model finished one tool call and the harness parsed it.

    Attributes:
        type: ``"model.tool_call_complete"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        index: Position of the tool call within the response, starting at 0.
        call: The call: id, name, raw arguments and the parsed arguments (``null``
            when they could not be parsed).
        parse_status: ``"ok"`` (parsed as sent), ``"repaired"`` (parsed after the
            repair layer fixed it) or ``"failed"`` (not parseable; the error is fed
            back to the model).
        source: Where the call was found: ``"native"`` (the ``tool_calls`` field),
            ``"content"`` or ``"reasoning"`` (leaked into text).
    """

    type: Literal["model.tool_call_complete"] = "model.tool_call_complete"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    index: StrictInt = Field(ge=0)
    call: ToolCallPart
    parse_status: Literal["ok", "repaired", "failed"] = "ok"
    source: str = "native"


class ModelTimings(_Model):
    """How long one model request took. ``None`` means "not measured / not reported".

    Attributes:
        total_ms: Time from sending the request to the end of the response.
        first_token_ms: Time from sending the request to the first streamed token.
        server_prompt_ms: Prompt-processing time reported by the model server.
        server_generation_ms: Generation time reported by the model server.
    """

    total_ms: StrictInt = Field(ge=0)
    first_token_ms: StrictInt | None = Field(default=None, ge=0)
    server_prompt_ms: StrictInt | None = Field(default=None, ge=0)
    server_generation_ms: StrictInt | None = Field(default=None, ge=0)


class UnknownPart(_Model):
    """A content part of a kind this version does not know.

    The decoder returns it instead of failing, so that a reader keeps working when a
    newer writer adds content-part kinds (images, for example). On the wire it is
    the original flat object: ``type`` next to the other fields.

    Attributes:
        type: The part's type tag as received.
        fields: Every other field of the part, as JSON data.
    """

    type: str
    fields: dict[str, Any] = Field(default_factory=dict)

    @model_serializer(mode="plain")
    def _flat(self) -> dict[str, Any]:
        return {**self.fields, "type": self.type}


def _part_tag(value: object) -> str:
    tag = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    return tag if tag in ("text", "reasoning", "tool_call") else "unknown"


ContentPart: TypeAlias = Annotated[
    Annotated[TextPart, Tag("text")]
    | Annotated[ReasoningPart, Tag("reasoning")]
    | Annotated[ToolCallPart, Tag("tool_call")]
    | Annotated[UnknownPart, Tag("unknown")],
    Discriminator(_part_tag),
]
"""One part of a model response: text, reasoning, a tool call, or an unknown kind."""


class ModelResponseComplete(Event):
    """A model request ended. Emitted for every ``model.request_started``.

    A request that failed, was cancelled or was aborted by the harness still gets
    this event, with ``finish_reason`` ``"error"``, ``"cancelled"``,
    ``"repetition"`` or ``"reasoning_budget"`` and whatever arrived so far.

    Attributes:
        type: ``"model.response_complete"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        finish_reason: ``"stop"``, ``"tool_calls"``, ``"length"``,
            ``"content_filter"``, ``"other"``, ``"error"``, ``"cancelled"``,
            ``"repetition"`` (the harness stopped a response that kept repeating
            the same text) or ``"reasoning_budget"`` (the harness stopped a
            response that reasoned for too long or in circles; it is not kept in
            the history and the request is normally sent again with less
            thinking).
        content: The complete response: its text, reasoning and tool-call parts in
            the order the model produced them.
        usage: Token counts, including tokens served from the prompt cache.
        timings: Durations of the request.
        purpose: What the request was for, as in ``model.request_started``.
    """

    type: Literal["model.response_complete"] = "model.response_complete"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    finish_reason: str
    content: tuple[ContentPart, ...] = ()
    usage: Usage
    timings: ModelTimings
    purpose: str = "turn"

    @property
    def message(self) -> AssistantMessage:
        """The response as an ``AssistantMessage`` (parts of unknown kinds left out)."""
        return AssistantMessage(
            content=tuple(part for part in self.content if not isinstance(part, UnknownPart))
        )


class ModelResponseDiscarded(Event):
    """The harness stopped a model response and dropped it.

    Follows the response's ``model.response_complete``. Nothing of the response
    (reasoning, text or tool calls) is in the history, so a front end that showed
    its deltas should mark them as dropped. Its tokens are still charged: the
    ``usage`` of that ``model.response_complete`` holds what the server reported or,
    when it reported nothing, an estimate.

    Attributes:
        type: ``"model.response_discarded"``.
        turn_id: Id of the turn.
        step: Request number within the turn.
        reason: Why: ``"reasoning_budget"`` (it reasoned for too long or in
            circles) or ``"repetition"`` (its text kept repeating itself).
        kind: For ``reasoning_budget``, which limit: ``"tokens"``, ``"seconds"``,
            ``"repetition"`` or ``"degenerate"``.
        retry_effort: The thinking effort the same request is sent again with;
            ``None`` if it is not sent again as it was.
    """

    type: Literal["model.response_discarded"] = "model.response_discarded"
    turn_id: TurnId
    step: StrictInt = Field(ge=1)
    reason: str
    kind: str | None = None
    retry_effort: str | None = None


# --- tool call lifecycle ------------------------------------------------------------


class ToolCallRequested(Event):
    """The engine accepted a tool call from the model and is about to check policy.

    Attributes:
        type: ``"tool.requested"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        name: Name of the tool, as the model called it.
        arguments: The parsed arguments, or ``null`` if they could not be parsed.
        routed_name: For a call made through a router (``call_tool``): the name of
            the tool it stands for. ``null`` for a direct call, and for a routed
            call that names no known tool.
    """

    type: Literal["tool.requested"] = "tool.requested"
    turn_id: TurnId
    tool_call_id: ToolCallId
    name: str
    arguments: dict[str, Any] | None = None
    routed_name: str | None = None


class ToolCallAwaitingApproval(Event):
    """A tool call is paused until a person decides.

    Attributes:
        type: ``"tool.awaiting_approval"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        approval_id: Id of the matching ``approval.requested`` event.
    """

    type: Literal["tool.awaiting_approval"] = "tool.awaiting_approval"
    turn_id: TurnId
    tool_call_id: ToolCallId
    approval_id: str


class ToolCallApproved(Event):
    """A tool call may run.

    Attributes:
        type: ``"tool.approved"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        by: Who allowed it: ``"policy"``, ``"user"`` or ``"guardrails_off"``.
        rule: Identifier of the policy rule that allowed it, if any.
    """

    type: Literal["tool.approved"] = "tool.approved"
    turn_id: TurnId
    tool_call_id: ToolCallId
    by: str
    rule: str | None = None


class ToolCallDenied(Event):
    """A tool call was refused; the model receives the reason as an error result.

    Attributes:
        type: ``"tool.denied"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        by: Who refused it: ``"policy"``, ``"user"`` or ``"timeout"`` (nobody
            answered the approval request).
        rule: Identifier of the policy rule that refused it, if any.
        reason: Human-readable reason.
    """

    type: Literal["tool.denied"] = "tool.denied"
    turn_id: TurnId
    tool_call_id: ToolCallId
    by: str
    rule: str | None = None
    reason: str


class ToolCallStarted(Event):
    """A tool started running.

    Attributes:
        type: ``"tool.started"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        name: Name of the tool, as the model called it.
        routed_name: For a call made through a router (``call_tool``): the name of
            the tool it stands for. ``null`` for a direct call, and for a routed
            call that names no known tool.
    """

    type: Literal["tool.started"] = "tool.started"
    turn_id: TurnId
    tool_call_id: ToolCallId
    name: str
    routed_name: str | None = None


class ToolOutputChunk(Event):
    """A piece of live output from a running tool (stream delta).

    This is the raw output as it is produced, for display. What the model sees is the
    capped ``content`` of ``tool.completed``.

    Attributes:
        type: ``"tool.output_chunk"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        stream: ``"stdout"`` or ``"stderr"``.
        text: The new output.
    """

    STREAM_DELTA: ClassVar[bool] = True

    type: Literal["tool.output_chunk"] = "tool.output_chunk"
    turn_id: TurnId
    tool_call_id: ToolCallId
    stream: Literal["stdout", "stderr"] = "stdout"
    text: str

    def stream_key(self) -> tuple[object, ...] | None:
        """Return the identity of the stream this delta belongs to."""
        return (self.type, self.turn_id, self.tool_call_id, self.stream)

    def merged_with(self, later: Event, *, max_chars: int) -> Event | None:
        """Append the text of the next chunk of the same call and stream."""
        if (
            not isinstance(later, ToolOutputChunk)
            or (later.tool_call_id, later.stream) != (self.tool_call_id, self.stream)
            or len(self.text) + len(later.text) > max_chars
        ):
            return None
        return self.model_copy(update={"text": self.text + later.text})


class ToolCallCompleted(Event):
    """A tool call finished and its result is about to be appended to history.

    Attributes:
        type: ``"tool.completed"``.
        turn_id: Id of the turn.
        tool_call_id: Id of the call.
        name: Name of the tool, as the model called it.
        is_error: Whether the call failed (the model sees the error text).
        content: The result as shown to the model, after the output cap.
        capped: Whether ``content`` was shortened by the output pipeline.
        raw_output_path: Where the full, uncapped output was saved, if it was.
        exit_code: Exit status, for tools that run a process.
        duration_ms: How long the tool ran.
        pinned: Whether the tool marked the result as lasting guidance (the
            instructions of a skill): it had the larger output cap and is never
            replaced by a stub.
        routed_name: For a call made through a router (``call_tool``): the name of
            the tool it stands for. ``null`` for a direct call, and for a routed
            call that names no known tool.
    """

    type: Literal["tool.completed"] = "tool.completed"
    turn_id: TurnId
    tool_call_id: ToolCallId
    name: str
    is_error: StrictBool
    content: str
    capped: StrictBool = False
    raw_output_path: str | None = None
    exit_code: StrictInt | None = None
    duration_ms: StrictInt = Field(ge=0)
    pinned: StrictBool = False
    routed_name: str | None = None


# --- state --------------------------------------------------------------------------


class StateChanged(Event):
    """A state machine moved to a new state.

    Attributes:
        type: ``"state.changed"``.
        machine: Name of the state machine, e.g. ``"agent_loop"``.
        old: The state it left.
        new: The state it entered.
        reason: Optional human-readable cause.
    """

    type: Literal["state.changed"] = "state.changed"
    machine: str
    old: str
    new: str
    reason: str | None = None


# --- context ------------------------------------------------------------------------


class ContextBudgetUpdated(Event):
    """The context budget was recomputed (normally once per model request).

    Attributes:
        type: ``"context.budget_updated"``.
        window_tokens: Size of the model's context window.
        prefix_tokens: Tokens used by the frozen prompt prefix.
        history_tokens: Tokens used by the conversation history.
        history_budget_tokens: Tokens the history may use.
    """

    type: Literal["context.budget_updated"] = "context.budget_updated"
    window_tokens: StrictInt = Field(ge=0)
    prefix_tokens: StrictInt = Field(ge=0)
    history_tokens: StrictInt = Field(ge=0)
    history_budget_tokens: StrictInt = Field(ge=0)


class ContextMaskApplied(Event):
    """Old tool results were replaced by one-line stubs (tier 1).

    Attributes:
        type: ``"context.mask_applied"``.
        masked_results: Number of tool results masked.
        tokens_before: History tokens before masking.
        tokens_after: History tokens after masking.
    """

    type: Literal["context.mask_applied"] = "context.mask_applied"
    masked_results: StrictInt = Field(ge=0)
    tokens_before: StrictInt = Field(ge=0)
    tokens_after: StrictInt = Field(ge=0)


class CompactionStarted(Event):
    """Compaction of the history began (tier 2).

    Attributes:
        type: ``"context.compaction_started"``.
        trigger: ``"threshold"``, ``"context_exceeded"`` or ``"manual"``.
        tokens_before: History tokens before compaction.
    """

    type: Literal["context.compaction_started"] = "context.compaction_started"
    trigger: str
    tokens_before: StrictInt = Field(ge=0)


class CompactionCompleted(Event):
    """Compaction finished and the history was rebuilt.

    Attributes:
        type: ``"context.compaction_completed"``.
        tokens_before: History tokens before compaction.
        tokens_after: History tokens after compaction.
        summary_tokens: Size of the handoff summary.
        duration_ms: How long compaction took.
    """

    type: Literal["context.compaction_completed"] = "context.compaction_completed"
    tokens_before: StrictInt = Field(ge=0)
    tokens_after: StrictInt = Field(ge=0)
    summary_tokens: StrictInt = Field(ge=0)
    duration_ms: StrictInt = Field(ge=0)


class CompactionProgress(Event):
    """A running compaction moved on (tier 2).

    Published between ``context.compaction_started`` and the event that ends
    the compaction, so a front end can show what the harness is doing while the
    model writes the handoff summary, which takes most of a minute on a local
    model: once per phase, and during ``summarising`` again every time the
    summary has grown by about a hundred tokens.

    Attributes:
        type: ``"context.compaction_progress"``.
        phase: ``"preparing"`` (the pre-compaction hook runs), ``"summarising"``
            (the model writes the summary) or ``"rebuilding"`` (the new history
            is put together).
        summary_tokens: Estimated tokens of the summary received so far.
        detail: Optional human-readable note, e.g. ``"reduced history"`` when
            the model is shown less than the whole history.
    """

    type: Literal["context.compaction_progress"] = "context.compaction_progress"
    phase: Literal["preparing", "summarising", "rebuilding"]
    summary_tokens: StrictInt = Field(default=0, ge=0)
    detail: str | None = None


class CompactionFailed(Event):
    """Compaction failed; the history is unchanged.

    Attributes:
        type: ``"context.compaction_failed"``.
        reason: Human-readable reason.
        consecutive_failures: Failed compactions in a row, this one included.
    """

    type: Literal["context.compaction_failed"] = "context.compaction_failed"
    reason: str
    consecutive_failures: StrictInt = Field(ge=1)


# --- approvals, memory, goals -------------------------------------------------------


class ApprovalRequested(Event):
    """The harness needs a person to decide something.

    Attributes:
        type: ``"approval.requested"``.
        approval_id: Id of the request; ``approval.resolved`` carries the same value.
        kind: What is asked: ``"tool_call"``, ``"memory_write"``,
            ``"plugin_install"`` and so on.
        summary: One line describing the action.
        payload: The exact action to be approved, as JSON data.
        tool_call_id: The tool call this is about, if any.
    """

    type: Literal["approval.requested"] = "approval.requested"
    approval_id: str
    kind: str
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict)
    tool_call_id: ToolCallId | None = None


class ApprovalResolved(Event):
    """An approval request was answered.

    Attributes:
        type: ``"approval.resolved"``.
        approval_id: Id of the request.
        decision: ``"approved"`` or ``"denied"``.
        by: Who decided: ``"user"``, ``"policy"``, ``"timeout"`` or
            ``"interrupt"`` (the turn was interrupted while waiting) or ``"error"``
            (the approval gate failed).
        reason: Optional human-readable reason.
    """

    type: Literal["approval.resolved"] = "approval.resolved"
    approval_id: str
    decision: Literal["approved", "denied"]
    by: str
    reason: str | None = None


class PolicyModeChanged(Event):
    """The permission mode or the guardrails master switch was set or changed.

    Published once with the starting state (``previous`` is ``null``; in a session
    it follows ``session.started`` and precedes the policy's first decision) and
    again on every change, so a front end can always show the current state; while
    ``guardrails`` is ``"off"`` it shows a persistent "GUARDRAILS OFF" indicator.

    Attributes:
        type: ``"policy.mode_changed"``.
        mode: The permission mode now in force: ``"default"``, ``"accept-edits"``
            or ``"plan"``.
        guardrails: ``"on"``, or ``"off"`` when the master switch lets every
            action through without asking.
        previous: The mode before the change; ``null`` for the first event.
        previous_guardrails: The guardrails state before the change; ``null`` for
            the first event.
        by: Who set it: ``"config"`` (start-up) or ``"user"``.
    """

    type: Literal["policy.mode_changed"] = "policy.mode_changed"
    mode: str
    guardrails: Literal["on", "off"]
    previous: str | None = None
    previous_guardrails: Literal["on", "off"] | None = None
    by: str


class SessionTainted(Event):
    """The session read content that someone else wrote (``atrox.safety.taint``).

    Published once per session, when it becomes tainted, or at the start of a
    session that is tainted already (``inherited`` for a resumed or forked
    session; a workspace marked untrusted is a source of its own). Taint is never
    cleared within a session. While it is ``gated``, every always-ask action needs
    a person's answer (no session approval, ``relax`` entry or allow rule stands in
    for it, and a run where nobody can be asked denies it) and memory writes go to
    the approval inbox. With guardrails off it is tracked but not ``gated``.

    Attributes:
        type: ``"session.tainted"``.
        source_kind: ``"tool"``, ``"mcp"``, ``"shell_network"``, ``"workspace"``,
            ``"memory_inbox"`` or ``"tampering"``.
        source: The tool (``mcp__github__get_issue``, ``bash``) or the workspace.
        detail: Why, in words.
        tool_call_id: The tool call whose result brought the content, if any.
        inherited: Whether the taint was carried over from the stored session.
        gated: Whether the guardrails act on it (``false`` with guardrails off).
    """

    type: Literal["session.tainted"] = "session.tainted"
    source_kind: str
    source: str
    detail: str
    tool_call_id: str | None = None
    inherited: bool = False
    gated: bool = True


class MemoryWritten(Event):
    """The harness wrote a memory file under ``.agent/``.

    Attributes:
        type: ``"memory.written"``.
        path: Path of the file, relative to the workspace.
        kind: ``"note"``, ``"index"``, ``"progress"``, ``"task"`` or ``"log"``.
        bytes_written: Size of the content written.
        quarantined: Whether the write went to the approval inbox because the
            session is tainted.
    """

    type: Literal["memory.written"] = "memory.written"
    path: str
    kind: str
    bytes_written: StrictInt = Field(ge=0)
    quarantined: StrictBool = False


class GoalStarted(Event):
    """A goal supervisor began (or resumed) running a goal.

    Published on the goal's own stream (``atrox goal watch``), whose envelope
    ``session_id`` is the goal id.

    Attributes:
        type: ``"goal.started"``.
        goal_id: Id of the goal.
        objective: The goal's objective.
        status: The state the goal was in when the supervisor took it up.
    """

    type: Literal["goal.started"] = "goal.started"
    goal_id: GoalId
    objective: str
    status: str | None = None


class GoalProgress(Event):
    """A goal changed status (one event per transition of its state machine).

    Attributes:
        type: ``"goal.progress"``.
        goal_id: Id of the goal.
        status: The new status: ``"draft"``, ``"active"``, ``"working"``,
            ``"sleeping"``, ``"waiting_on_job"``, ``"verifying"``, ``"paused"``,
            ``"blocked"``, ``"completed"``, ``"failed"`` or ``"cancelled"``.
        detail: Why, in a line.
        previous: The status before, if there was one.
        work_session_id: The work session concerned, if any.
        sessions: Work sessions started so far.
        tokens: Tokens spent so far.
    """

    type: Literal["goal.progress"] = "goal.progress"
    goal_id: GoalId
    status: str
    detail: str | None = None
    previous: str | None = None
    work_session_id: str | None = None
    sessions: StrictInt = Field(default=0, ge=0)
    tokens: StrictInt = Field(default=0, ge=0)


class GoalVerified(Event):
    """The supervisor ran the goal's pristine ``verify.sh``.

    Attributes:
        type: ``"goal.verified"``.
        goal_id: Id of the goal.
        passed: Exit status 0 within the time limit.
        exit_code: The exit status; ``null`` if it did not run to an exit.
        duration_ms: How long it ran.
        timed_out: Whether it was stopped at its time limit.
        output: The end of its output (at most 4000 characters).
        error: Why it could not run at all, if so.
        sha256: Hash of the script that ran (the approved one).
    """

    type: Literal["goal.verified"] = "goal.verified"
    goal_id: GoalId
    passed: StrictBool
    exit_code: StrictInt | None = None
    duration_ms: StrictInt = Field(default=0, ge=0)
    timed_out: StrictBool = False
    output: str = ""
    error: str | None = None
    sha256: str = ""


class GoalEnded(Event):
    """A goal supervisor stopped running a goal.

    Attributes:
        type: ``"goal.ended"``.
        goal_id: Id of the goal.
        outcome: The goal's status then: ``"completed"``, ``"blocked"``,
            ``"failed"``, ``"cancelled"`` or ``"paused"``; ``"stopped"`` if the
            supervisor was stopped while the goal could still run (resume it).
        detail: Optional human-readable detail.
    """

    type: Literal["goal.ended"] = "goal.ended"
    goal_id: GoalId
    outcome: str
    detail: str | None = None


# --- steering -----------------------------------------------------------------------


class InterruptRequested(Event):
    """Someone asked the agent to stop what it is doing (Esc in the TUI).

    The request is carried out at once: the running model request or tool call is
    cancelled, every open tool call gets a result, and the turn ends with reason
    ``"interrupted"``.

    Attributes:
        type: ``"interrupt.requested"``.
        turn_id: Id of the turn that is interrupted.
        during: What was running: ``"model"``, ``"tools"`` or ``"approval"``.
        reason: Optional human-readable cause.
    """

    type: Literal["interrupt.requested"] = "interrupt.requested"
    turn_id: TurnId
    during: str
    reason: str | None = None


class SteeringQueued(Event):
    """A message for the agent was accepted while it may be busy.

    Attributes:
        type: ``"steering.queued"``.
        mode: ``"inject"`` (deliver at the next safe point of the running turn) or
            ``"queue"`` (start a new turn with it after the current one).
        text: The message.
        pending: Messages of this mode waiting to be delivered, this one included.
    """

    type: Literal["steering.queued"] = "steering.queued"
    mode: Literal["inject", "queue"]
    text: str
    pending: StrictInt = Field(ge=1)


class SteeringDelivered(Event):
    """A steering message reached the conversation: it is now part of the history.

    Attributes:
        type: ``"steering.delivered"``.
        mode: ``"inject"`` or ``"queue"``, as in ``steering.queued``.
        turn_id: The turn the message became part of (for ``"queue"``: the turn
            it started).
        text: The message.
    """

    type: Literal["steering.delivered"] = "steering.delivered"
    mode: Literal["inject", "queue"]
    turn_id: TurnId
    text: str


# --- diagnostics --------------------------------------------------------------------


class LoopGuardTriggered(Event):
    """The loop guard saw the agent repeating itself.

    Attributes:
        type: ``"loop_guard.triggered"``.
        turn_id: Id of the turn.
        kind: What repeated: ``"identical_call"``, ``"identical_error"`` or
            ``"repeated_text"``.
        count: How many repetitions were seen.
        action: What the guard did: ``"nudge"`` (told the model to try something
            else) or ``"stop"`` (ended the turn).
    """

    type: Literal["loop_guard.triggered"] = "loop_guard.triggered"
    turn_id: TurnId
    kind: str
    count: StrictInt = Field(ge=1)
    action: str


class HookStarted(Event):
    """A lifecycle hook (a user-configured command) was started on the host.

    Attributes:
        type: ``"hook.started"``.
        hook_event: The hook event, in the Claude Code spelling (``"PreToolUse"``).
        hook_id: Where the hook is defined: ``<scope>:<event>[group][index]``.
        command: The command as configured (``${VAR}`` references unexpanded).
        tool_call_id: The tool call the hook is about, for the tool events.
    """

    type: Literal["hook.started"] = "hook.started"
    hook_event: str
    hook_id: str
    command: str
    tool_call_id: ToolCallId | None = None


class HookCompleted(Event):
    """A lifecycle hook finished, failed or was stopped.

    Attributes:
        type: ``"hook.completed"``.
        hook_event: As in ``hook.started``.
        hook_id: As in ``hook.started``.
        status: ``"success"`` (exit 0), ``"blocking"`` (exit 2), ``"error"`` (any
            other exit, output that could not be read, a command that could not be
            started) or ``"timeout"``.
        exit_code: The exit status; ``null`` if the hook did not exit on its own.
        duration_ms: Wall-clock time of the run.
        message: What went wrong, or the hook's standard error for exit 2; bounded.
        system_message: The ``systemMessage`` of the hook's JSON output, meant for
            the user; bounded.
        tool_call_id: As in ``hook.started``.
    """

    type: Literal["hook.completed"] = "hook.completed"
    hook_event: str
    hook_id: str
    status: str
    exit_code: StrictInt | None = None
    duration_ms: StrictInt = Field(ge=0)
    message: str | None = None
    system_message: str | None = None
    tool_call_id: ToolCallId | None = None


class HookBlocked(Event):
    """The hooks of one event decided something that changes what the harness does.

    Attributes:
        type: ``"hook.blocked"``.
        hook_event: As in ``hook.started``.
        decision: ``"deny"`` (a tool call is refused), ``"ask"`` (a tool call needs
            a person), ``"block"`` (a prompt, a compaction or the end of a turn is
            held back, or a tool result gets the hook's feedback), ``"update_input"``
            (a tool call's arguments were replaced) or ``"stop"``
            (``continue: false``: the turn ends).
        reason: The hooks' reason, as the model or the user is told; bounded.
        hook_ids: The hooks that decided it.
        tool_call_id: The tool call concerned, for the tool events.
    """

    type: Literal["hook.blocked"] = "hook.blocked"
    hook_event: str
    decision: str
    reason: str
    hook_ids: tuple[str, ...] = ()
    tool_call_id: ToolCallId | None = None


# --- subagents ----------------------------------------------------------------------


class SubagentStarted(Event):
    """A subagent began work for a tool call of this session (``explore``).

    The subagent is a session of its own (``child_session_id``) with a fresh
    context. Its events reach this session's stream as ``subagent.event``; its
    ``session.started`` names this session as ``parent_session_id``.

    Attributes:
        type: ``"subagent.started"``.
        tool_call_id: The call of this session the subagent works for.
        child_session_id: The subagent's session.
        agent: Which subagent: ``"explore"`` (open vocabulary).
        task: What it was asked to do; bounded.
    """

    type: Literal["subagent.started"] = "subagent.started"
    tool_call_id: ToolCallId | None = None
    child_session_id: SessionId
    agent: str
    task: str


class SubagentEvent(Event):
    """An event of a running subagent, passed on so front ends can show it nested.

    Stream deltas and ``state.changed`` events of the subagent are not passed on:
    its ``model.response_complete`` and ``tool.completed`` events carry the same
    content.

    Attributes:
        type: ``"subagent.event"``.
        tool_call_id: The call of this session the subagent works for.
        child_session_id: The subagent's session.
        envelope: The subagent's event as one wire object: its own ``type``,
            ``session_id`` (the subagent's), ``seq`` (the subagent's own
            numbering), ``ts`` and fields. Decode it with ``atrox.events.decode``.
    """

    type: Literal["subagent.event"] = "subagent.event"
    tool_call_id: ToolCallId | None = None
    child_session_id: SessionId
    envelope: dict[str, Any]


class SubagentEnded(Event):
    """A subagent finished; its report is about to become the tool call's result.

    Attributes:
        type: ``"subagent.ended"``.
        tool_call_id: The call of this session the subagent worked for.
        child_session_id: The subagent's session.
        agent: As in ``subagent.started``.
        reason: How its work ended: a ``turn.ended`` reason of the subagent
            (``completed``, ``step_limit``, ``token_limit``, ``time_limit`` ...) or
            ``interrupted`` when the call was cancelled.
        steps: Model requests it made.
        tool_calls: Tool calls it ran.
        input_tokens: Prompt tokens it used, summed over its requests.
        output_tokens: Output tokens it used, summed over its requests.
        report_tokens: Estimated size of the report handed back; 0 if none.
        truncated: Whether the harness cut the report to its size limit.
        duration_ms: How long it worked.
    """

    type: Literal["subagent.ended"] = "subagent.ended"
    tool_call_id: ToolCallId | None = None
    child_session_id: SessionId
    agent: str
    reason: str
    steps: StrictInt = Field(default=0, ge=0)
    tool_calls: StrictInt = Field(default=0, ge=0)
    input_tokens: StrictInt = Field(default=0, ge=0)
    output_tokens: StrictInt = Field(default=0, ge=0)
    report_tokens: StrictInt = Field(default=0, ge=0)
    truncated: StrictBool = False
    duration_ms: StrictInt = Field(default=0, ge=0)


class WarningEvent(Event):
    """Something unexpected happened that the harness handled.

    Attributes:
        type: ``"warning"``.
        code: Stable machine-readable code, e.g. ``"provider.retry"``.
        message: Human-readable message.
        details: Extra JSON data.
    """

    type: Literal["warning"] = "warning"
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorEvent(Event):
    """An operation failed.

    Attributes:
        type: ``"error"``.
        code: Stable machine-readable code, e.g. ``"provider.unavailable"``.
        message: Human-readable message.
        error_type: Name of the exception class, if an exception caused it.
        fatal: Whether the session cannot continue.
        details: Extra JSON data.
    """

    type: Literal["error"] = "error"
    code: str
    message: str
    error_type: str | None = None
    fatal: StrictBool = False
    details: dict[str, Any] = Field(default_factory=dict)


class TraceTruncated(Event):
    """A trace file reached its size cap; no further events were written to it.

    Written by the tracer as the last line of a trace file. It is never published on
    the bus. Its ``seq`` and ``ts`` are those of the first event left out.

    Attributes:
        type: ``"trace.truncated"``.
        limit_bytes: The size cap that was reached.
    """

    type: Literal["trace.truncated"] = "trace.truncated"
    limit_bytes: StrictInt = Field(ge=0)


class UnknownEvent(Event):
    """An event of a type this version does not know.

    The decoder returns it instead of failing, so that a reader keeps working when a
    newer writer adds event types. Encoding it writes the original fields back.

    Attributes:
        type: The type tag as received.
        fields: Every other non-envelope field of the line, as JSON data.
    """

    type: str
    fields: dict[str, Any] = Field(default_factory=dict)


KnownEvent: TypeAlias = Annotated[
    SessionStarted
    | SessionEnded
    | TurnStarted
    | TurnEnded
    | ModelRequestStarted
    | ModelTextDelta
    | ModelReasoningDelta
    | ModelToolCallDelta
    | ModelToolCallComplete
    | ModelResponseComplete
    | ModelResponseDiscarded
    | ToolCallRequested
    | ToolCallAwaitingApproval
    | ToolCallApproved
    | ToolCallDenied
    | ToolCallStarted
    | ToolOutputChunk
    | ToolCallCompleted
    | StateChanged
    | ContextBudgetUpdated
    | ContextMaskApplied
    | CompactionStarted
    | CompactionCompleted
    | CompactionFailed
    | CompactionProgress
    | ApprovalRequested
    | ApprovalResolved
    | PolicyModeChanged
    | SessionTainted
    | MemoryWritten
    | GoalStarted
    | GoalProgress
    | GoalVerified
    | GoalEnded
    | InterruptRequested
    | SteeringQueued
    | SteeringDelivered
    | LoopGuardTriggered
    | HookStarted
    | HookCompleted
    | HookBlocked
    | SubagentStarted
    | SubagentEvent
    | SubagentEnded
    | WarningEvent
    | ErrorEvent
    | TraceTruncated,
    Field(discriminator="type"),
]
"""Every event type of this protocol version; the ``type`` field tells them apart."""


def _registry() -> Mapping[str, type[Event]]:
    classes: tuple[type[Event], ...] = get_args(get_args(KnownEvent)[0])
    return MappingProxyType(
        {get_args(cls.model_fields["type"].annotation)[0]: cls for cls in classes}
    )


EVENT_TYPES: Final[Mapping[str, type[Event]]] = _registry()
"""Type tag to event class, for every member of :data:`KnownEvent` (read-only)."""


class Envelope(_Model):
    """One event as it travelled on a session's bus.

    Attributes:
        session_id: The session the event belongs to.
        seq: Sequence number, starting at 1 and increasing by one per event of the
            session. A subscriber that sees a gap knows it missed events.
        ts: When the event was published (UTC).
        protocol_version: Version of the protocol the event was written with.
        event: The event itself.
    """

    session_id: SessionId
    seq: StrictInt = Field(ge=1)
    ts: AwareDatetime
    protocol_version: StrictInt = Field(default=PROTOCOL_VERSION, ge=1)
    event: SerializeAsAny[Event]

    @field_validator("ts")
    @classmethod
    def _to_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC)

    @property
    def type(self) -> str:
        """The type tag of the event."""
        return self.event.type
