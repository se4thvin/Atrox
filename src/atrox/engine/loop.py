"""The agent loop: send the history, stream the response, run the tools, repeat.

One :class:`Agent` is one session. :meth:`Agent.run_turn` appends the user's
message and loops until the model replies without a tool call
(``docs/DESIGN.md`` section 4)::

    while True:
        deliver injected messages          # safe point: nothing is half-done
        stop if a cap is reached           # steps, tokens, wall-clock time
        response = stream one model request
        if it has tool calls:  run them, append the results, consult the loop guard
        elif it is unusable:   nudge the model (bounded) and ask again
        else:                  done (after at most one "verify your work" reminder)

Rules the loop keeps (``docs/ARCHITECTURE.md`` section 6):

* The history is append-only and every request is ``prefix + history``; nothing
  that was sent is ever changed, so a local server's prompt cache stays valid.
* Every tool call gets a result, on every path. A malformed call gets the
  provider's feedback as its result and never ends the turn.
* Every tool result passes through the tier-0 output pipeline.
* The loop never prints; it publishes events.

Everything the harness says to the model on its own (loop-guard nudges, the verify
reminder, "your response was cut off") is appended as a user message starting
with ``[system note]``: a system message in the middle of a conversation breaks
several local chat templates.

Interruption
------------

There are two ways to stop a running turn, and both leave a valid history:

* :meth:`Agent.interrupt` cancels the model request or tool run in progress. The
  turn ends with reason ``"interrupted"`` and ``run_turn`` *returns* normally.
  The request is latched on the turn and checked at every safe point, so one
  that arrives while nothing is running (between a response and its tools)
  still stops the turn before the next step.
* Cancelling the task that awaits ``run_turn`` does the same clean-up and then
  lets ``CancelledError`` continue.

Text that had already been streamed when a model request was interrupted is kept
as a partial assistant message; unfinished tool calls of that response are
dropped. Tool calls that were interrupted get the result ``Cancelled by user.``
When the user then sends a new message (not :meth:`Agent.resume_turn`), a
``[system note]`` before it says that the interrupted request is cancelled.
Without it, a request interrupted while the model was still thinking (nothing of
the answer is kept) looks unanswered, and the model does it first (issue #128).

How a turn ends
---------------

======================== =============== ==========================================
``reason``               loop state      meaning
======================== =============== ==========================================
``completed``            ``DONE``        the model replied without a tool call
``interrupted``          ``INTERRUPTED`` interrupt or cancellation
``step_limit``           ``INTERRUPTED`` ``max_steps`` model requests were made
``token_limit``          ``INTERRUPTED`` ``max_turn_tokens`` were used
``time_limit``           ``INTERRUPTED`` ``max_turn_seconds`` passed
``provider_unavailable`` ``INTERRUPTED`` the model server stayed unreachable
``loop_guard``           ``FAILED``      the model kept repeating itself
``denial_limit``         ``INTERRUPTED`` too many tool calls were denied (3 in a
                                         row or 20 in the turn; always on)
``no_progress``          ``FAILED``      the model kept returning nothing usable
``context_overflow``     ``FAILED``      too long, and no (working) compactor
``hook_blocked``         ``INTERRUPTED`` a ``UserPromptSubmit`` hook held the prompt
                                         back (it is not in the history)
``hook_stopped``         ``INTERRUPTED`` a hook answered ``continue: false``
``error``                ``FAILED``      any other failure
======================== =============== ==========================================

Lifecycle hooks (``AgentDeps.hooks``, see ``atrox.engine.hooks``) run at the start
of the session (``SessionStart``, with the first turn), before a prompt is added
(``UserPromptSubmit``), around every tool call (in the dispatcher), when the model
is about to finish (``Stop``), before a compaction (``PreCompact``) and in
:meth:`Agent.end_session` (``SessionEnd``).

The loop guard, the denial counter, the step, token and time budgets and the
nudge counters are per turn: a resumed turn starts with fresh ones.

``INTERRUPTED`` turns can be continued with :meth:`Agent.resume_turn`; a new
``run_turn`` works from every resting state. The limits are fields of
``EngineConfig``.

Reasoning budget
----------------

A response whose reasoning goes over its budget (``atrox.engine.reasoning``: too
many estimated tokens, too long before the answer starts, or reasoning that
repeats itself) is stopped while it streams: the stream is closed, a stalled one
by an alarm on the loop's clock. Nothing of it enters the history. The loop
publishes ``engine.reasoning_budget`` and sends the *same* request again with a
lower thinking effort (the profile's ``reasoning_retry_efforts``; for Qwen3 only
"off"), at most ``reasoning_budget_retries`` times in a row. The rest of the turn
keeps that effort, since a model that overthought one step of a task tends to do
it again at the next; the next turn starts at the configured one. With no lower effort
left the response counts as unusable: a note tells the model to act now (or, for
repetition, the loop guard nudges it), bounded by ``max_recovery_nudges``. The
budget comes from the model profile unless ``EngineConfig`` sets one. Each stopped
response gets ``model.response_discarded`` and is charged with the server's token
counts or, as there usually are none, estimates.

A retry whose request would be the same as the one that overran (the profile maps
both efforts to one wire value, ``ModelProfile.wire_thinking``) is skipped. The
retry keeps a local server's prompt cache, since only the end of the prompt
changes; on the Anthropic Messages API changing the thinking settings invalidates
the cached messages, so the Claude profiles list no retry efforts and get the note.

Malformed calls
---------------

A call the provider could not parse or validate is answered with its feedback (what
is wrong, the schema, an example) and the loop goes on. After
``malformed_calls_before_constrained`` unusable calls of one tool in a row, the
next request carries a ``response_format`` JSON Schema that only admits a valid
call of that tool, written as ``{"name": ..., "arguments": {...}}``, when the model
profile says its servers take one (``ModelProfile.constrained_output``; the
``constrained_retry`` setting overrides the profile either way). The provider's
leaked-call parser turns that answer into a normal tool call. If the server refuses
such a request, the loop says so once (``engine.constrained_unsupported``) and
does not try again in this session.
"""

import asyncio
from collections import deque
from collections.abc import Coroutine, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal, TypeVar

from atrox.context import ContextBudget, OutputPipeline
from atrox.core import (
    AssistantContentPart,
    AssistantMessage,
    AtroxError,
    Clock,
    ContextConfig,
    ContextLengthExceeded,
    EngineConfig,
    IdGenerator,
    IllegalTransition,
    Message,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ReasoningPart,
    SessionId,
    StateMachine,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    ToolResult,
    ToolSpec,
    TurnId,
    Usage,
    UserMessage,
    run_blocking,
)
from atrox.engine._async import Alarm, ChildInterrupted, DeadlineExceeded, run_with_deadline
from atrox.engine.approval import AllowAll, ApprovalGate
from atrox.engine.compaction import (
    CompactionRequest,
    CompactionResult,
    CompactionTrigger,
    Compactor,
    HistorySizer,
    Masker,
)
from atrox.engine.dispatch import (
    CANCELLED_TEXT,
    DEFAULT_VERBATIM_TOOLS,
    TIME_LIMIT_TEXT,
    CallOutcome,
    ToolDispatcher,
)
from atrox.engine.guard import (
    GuardAction,
    GuardFinding,
    LoopGuard,
    RepetitionDetector,
    VerifyTracker,
    constrained_response_note,
    empty_response_note,
    interrupted_note,
    loop_guard_note,
    reasoning_budget_note,
    repetition_note,
    resume_note,
    truncated_response_note,
    verify_note,
)
from atrox.engine.history import History, missing_tool_results, open_tool_calls
from atrox.engine.hooks import (
    MAX_STOP_CONTINUATIONS,
    HookPoints,
    HookRecorder,
    Hooks,
    permission_mode_name,
)
from atrox.engine.memory import (
    HANDOFF_MAX_OUTPUT_TOKENS,
    HANDOFF_TIMEOUT_S,
    HandoffReason,
    ModelAsker,
    SessionMemory,
    where_note,
)
from atrox.engine.policy import PolicyApprovalGate
from atrox.engine.prompt import PromptPrefix
from atrox.engine.reasoning import (
    DegenerationDetector,
    ReasoningBudget,
    ReasoningOverrun,
    ReasoningWatch,
    resolve_budget,
    retry_effort,
)
from atrox.engine.sessions import SessionHeader, SessionLog, TurnRecord
from atrox.engine.states import (
    LOOP_MACHINE_NAME,
    LoopState,
    ToolCallState,
    TurnCompaction,
    new_loop_machine,
    new_turn_compaction_machine,
)
from atrox.engine.taint import DurableFilesCheck, SessionTaint
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    CompactionProgress,
    CompactionStarted,
    ContextBudgetUpdated,
    ContextMaskApplied,
    ErrorEvent,
    Event,
    EventBus,
    InterruptRequested,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelResponseDiscarded,
    ModelTextDelta,
    ModelTimings,
    ModelToolCallComplete,
    ModelToolCallDelta,
    SessionEnded,
    SessionStarted,
    SteeringDelivered,
    SteeringQueued,
    ToolCallCompleted,
    TurnEnded,
    TurnStarted,
    WarningEvent,
)
from atrox.extensions.hooks import HookEvent
from atrox.providers import (
    CallStatus,
    Finish,
    FinishReason,
    ModelProfile,
    Provider,
    ReasoningComplete,
    ReasoningDelta,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
    estimate_text_tokens,
)
from atrox.safety import DenialTracker, TaintSource
from atrox.tools import ToolContext, ToolRegistry

__all__ = ["Agent", "AgentDeps", "QueuedMessage", "TurnEndReason", "TurnLimits", "TurnResult"]

T = TypeVar("T")


@dataclass(frozen=True)
class _Action:
    """A finished call waiting for the action log (``Agent._record_actions``)."""

    tool: str
    args: Mapping[str, Any]
    result: ToolResult
    files: Sequence[str]


TurnEndReason = Literal[
    "completed",
    "interrupted",
    "step_limit",
    "token_limit",
    "time_limit",
    "provider_unavailable",
    "loop_guard",
    "denial_limit",
    "no_progress",
    "context_overflow",
    "hook_blocked",
    "hook_stopped",
    "error",
]
"""Why a turn ended: the ``reason`` of ``turn.ended`` and of :class:`TurnResult`."""

_MAX_COMPACTION_FAILURES: Final[int] = 2
# Warning code: a compaction asked for (`request_compaction`) cannot help and was not run.
NOTHING_TO_COMPACT: Final[str] = "context.nothing_to_compact"
# `purpose` of the model request that asks for the progress.md update.
_HANDOFF: Final[str] = "handoff"
# A constrained request the server will not take is refused as a bad request.
_REFUSAL_STATUS: Final[frozenset[int]] = frozenset({400, 404, 415, 422, 501})

_MS_PER_S: Final[int] = 1000
# `finish_reason` of a response the harness stopped for its reasoning.
_BUDGET_FINISH: Final[str] = "reasoning_budget"
_PARSE_STATUS: Final[Mapping[CallStatus, Literal["ok", "repaired", "failed"]]] = MappingProxyType(
    {
        CallStatus.OK: "ok",
        CallStatus.REPAIRED: "repaired",
        CallStatus.INVALID: "failed",
    }
)
_RESTING: Final[frozenset[LoopState]] = frozenset(
    {LoopState.IDLE, LoopState.DONE, LoopState.FAILED, LoopState.INTERRUPTED}
)
_DURING: Final[Mapping[LoopState, str]] = MappingProxyType(
    {
        LoopState.AWAITING_MODEL: "model",
        LoopState.RUNNING_TOOLS: "tools",
        LoopState.AWAITING_APPROVAL: "approval",
    }
)


@dataclass(frozen=True, slots=True)
class AgentDeps:
    """Everything an :class:`Agent` works with; built by the composition root.

    Attributes:
        provider: The model client.
        registry: The session's tools, in their fixed order.
        tool_context: What the tools run with (sandbox, clock, limits).
        pipeline: The tier-0 output pipeline, with the session's spill sink.
        bus: The session's event bus.
        clock: Time source for durations, caps and timeouts.
        ids: Generator of turn, output and approval ids.
        config: Loop limits and recovery settings.
        context: The context budget (reported in ``context.budget_updated``).
        profile: The model profile; says whether a constrained retry is possible
            (``constrained_output``). ``None`` means it is not, unless
            ``EngineConfig.constrained_retry`` forces it.
        approval: Decides whether tool calls may run; ``None`` allows everything.
        compactor: Shrinks a history that no longer fits (the hook described in
            ``atrox.engine.compaction``); ``None`` means an overflow ends the turn.
        masker: Replaces old tool results by stubs (same module); ``None`` means
            tool results stay as they are until a compaction.
        sizer: Scales token estimates by server-reported usage for the check
            that no over-long prompt is sent (same module); ``None`` means
            the estimates are used as they are.
        verify: Tracks edits that were not checked; ``None`` uses the default
            (after ``edit``/``write``, a ``bash`` call or a ``read`` of the file).
        verbatim_tools: Tools whose output the pipeline must not clean.
        memory: The session's memory (per-turn block, action log, handoff; the
            hook described in ``atrox.engine.memory``); ``None`` runs without.
        taint: The session's taint tracker (``atrox.safety.TaintTracker``, the
            hook described in ``atrox.engine.taint``); the policy gate must be
            given the same one. ``None`` tracks no taint.
        durable: Verifies the memory and instruction files after every tool call
            (``atrox.safety.DurableFiles``, the hook described in
            ``atrox.engine.taint``); ``None`` verifies nothing.
        hooks: The session's lifecycle hooks (``atrox.extensions.hooks.HookRunner``);
            ``None`` runs none.
        hook_recorder: Where hook decisions are recorded (``AuditHookRecorder``);
            ``None`` records them nowhere (they are still published).
    """

    provider: Provider
    registry: ToolRegistry
    tool_context: ToolContext
    pipeline: OutputPipeline
    bus: EventBus
    clock: Clock
    ids: IdGenerator
    config: EngineConfig = field(default_factory=EngineConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    profile: ModelProfile | None = None
    approval: ApprovalGate | None = None
    compactor: Compactor | None = None
    masker: Masker | None = None
    sizer: HistorySizer | None = None
    verify: VerifyTracker | None = None
    verbatim_tools: frozenset[str] = DEFAULT_VERBATIM_TOOLS
    memory: SessionMemory | None = None
    taint: SessionTaint | None = None
    durable: DurableFilesCheck | None = None
    hooks: Hooks | None = None
    hook_recorder: HookRecorder | None = None


@dataclass(frozen=True, slots=True)
class TurnLimits:
    """Caps of one turn that replace ``EngineConfig``'s for that turn only.

    Attributes:
        max_steps: Most model requests.
        max_tokens: Most tokens (prompt plus output, summed over the requests).
        max_seconds: Longest wall-clock time.
    """

    max_steps: int
    max_tokens: int
    max_seconds: float


@dataclass(frozen=True, slots=True)
class QueuedMessage:
    """A message waiting for the current turn to end (``Agent.queue``).

    Attributes:
        id: Names it for ``Agent.withdraw``; unique within the agent.
        text: The message.
    """

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class TurnResult:
    """How a turn ended.

    Attributes:
        turn_id: Id of the turn.
        reason: Why it ended (see the table in the module docstring).
        state: The loop state it ended in.
        steps: Model requests made.
        text: The model's last answer text in this turn; empty if there was none.
        detail: Human-readable explanation when ``reason`` is not ``completed``.
        input_tokens: Prompt tokens used, summed over the requests.
        output_tokens: Output tokens used, summed over the requests.
        seconds: Wall-clock seconds the turn ran (what ``max_turn_seconds`` caps).
    """

    turn_id: TurnId
    reason: TurnEndReason
    state: LoopState
    steps: int
    text: str = ""
    detail: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0

    @property
    def completed(self) -> bool:
        """Whether the model finished the turn on its own."""
        return self.state is LoopState.DONE

    @property
    def resumable(self) -> bool:
        """Whether :meth:`Agent.resume_turn` can carry on from here."""
        return self.state is LoopState.INTERRUPTED


@dataclass(frozen=True, slots=True)
class _End:
    """Why and how the loop of one turn stopped."""

    reason: TurnEndReason
    state: LoopState
    detail: str | None = None


@dataclass(slots=True)
class _Turn:
    """Counters of the turn in progress."""

    turn_id: TurnId
    started: float
    limits: TurnLimits
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    text: str = ""
    # Unusable responses in a row (empty, cut off, repetition loop).
    recoveries: int = 0
    # Unusable calls in a row, per tool name.
    malformed: dict[str, int] = field(default_factory=dict)
    # For each of those tools, the name the model called it by (a router's, for a
    # deferred tool).
    malformed_via: dict[str, str] = field(default_factory=dict)
    # One-request overrides, consumed by the next request.
    constrain_tool: str | None = None
    thinking: ThinkingEffort | None = None
    # Times in a row the current request was asked again with less thinking after
    # its reasoning went over budget; reset by a usable response.
    budget_retries: int = 0
    # The effort the rest of the turn runs at after such a retry (the model
    # overthinks this task); ``None`` until then.
    reduced_effort: ThinkingEffort | None = None
    # The interrupt request of this turn, once there is one. It is the latch the
    # loop checks at every safe point, so a request is never lost between sections.
    interrupt: InterruptRequested | None = None
    # Failed compactions in a row (data: it is in the events); what they mean for
    # the rest of the turn is the `compaction` machine.
    compaction_failures: int = 0
    compaction: StateMachine[TurnCompaction] = field(default_factory=new_turn_compaction_machine)
    # Times in a row a Stop hook kept the turn going.
    stop_continuations: int = 0


@dataclass(frozen=True, slots=True)
class _Response:
    """One model response, as the loop needs it."""

    message: AssistantMessage
    calls: tuple[ToolCallComplete, ...]
    finish: FinishReason
    repetition: bool = False
    constrained: bool = False
    # Set when the harness stopped the response for its reasoning; nothing of it
    # is kept.
    overrun: ReasoningOverrun | None = None
    effort: ThinkingEffort | None = None


class _Parts:
    """Collects the content parts of a streamed response, merging adjacent deltas."""

    def __init__(self) -> None:
        self._parts: list[AssistantContentPart] = []
        # The reasoning collected from deltas since the last finished part, if any.
        self._open_reasoning: str | None = None

    def add_text(self, text: str) -> None:
        self._open_reasoning = None
        last = self._parts[-1] if self._parts else None
        if isinstance(last, TextPart):
            self._parts[-1] = TextPart(text=last.text + text)
        else:
            self._parts.append(TextPart(text=text))

    def add_reasoning(self, text: str) -> None:
        if self._open_reasoning is None:
            self._open_reasoning = text
            self._parts.append(ReasoningPart(text=text))
        else:
            self._open_reasoning += text
            self._parts[-1] = ReasoningPart(text=self._open_reasoning)

    def add(self, part: AssistantContentPart) -> None:
        self._open_reasoning = None
        self._parts.append(part)

    def complete_reasoning(self, part: ReasoningPart) -> None:
        """Store a finished reasoning block in place of the deltas that built it.

        Providers that sign their reasoning send the block again when it ends,
        with the signature that must go back to them unchanged. A block that came
        without deltas (redacted reasoning) is simply added.
        """
        if self._open_reasoning is None:
            self._parts.append(part)
        else:
            self._parts[-1] = part
        self._open_reasoning = None

    def all(self) -> tuple[AssistantContentPart, ...]:
        return tuple(self._parts)

    def prose(self) -> tuple[AssistantContentPart, ...]:
        """The reasoning and text parts (no tool calls)."""
        return tuple(part for part in self._parts if isinstance(part, TextPart | ReasoningPart))


class Agent:
    """One session's agent loop.

    Build it from a :class:`~atrox.engine.sessions.SessionHeader` (which carries the
    frozen prompt prefix), the history so far and, to persist the session, an open
    :class:`~atrox.engine.sessions.SessionLog`:

    * new session: ``Agent(deps, header, log=store.create(header))``;
    * resumed: ``stored, log = store.resume(id)`` then
      ``Agent(deps, stored.header, history=stored.messages, log=log, resumed=True,
      goal=stored.goal)``
      on a bus created with ``first_seq=stored.next_seq``;
    * fork: ``store.fork(...)``, then as for a resumed session with
      ``resumed=False``.

    The agent is driven by one task at a time (``run_turn``); ``inject``, ``queue``
    and ``interrupt`` may be called from other tasks of the same event loop.

    Attributes:
        session_id: Id of the session.
        prefix: The frozen prompt prefix.
    """

    def __init__(  # noqa: PLR0913 - keyword-only options of a session
        self,
        deps: AgentDeps,
        header: SessionHeader,
        *,
        history: Sequence[Message] = (),
        log: SessionLog | None = None,
        resumed: bool = False,
        goal: str | None = None,
        interrupted: bool = False,
    ) -> None:
        """Create the agent in ``IDLE``; nothing is sent or published yet.

        Args:
            deps: The collaborators.
            header: Identity of the session and its prompt prefix.
            history: The messages so far (resume or fork); empty for a new session.
            log: Where messages and turn records are persisted; ``None`` keeps the
                session in memory only.
            resumed: Whether this run continues a stored session under its own id
                (reported in ``session.started``).
            goal: The stored goal of a resumed or forked session
                (``StoredSession.goal``), handed to the session's memory;
                ``None`` uses the header's, if any.
            interrupted: Whether the stored session's last turn ended as
                ``interrupted`` (``StoredSession.turns``): the next user message
                is then preceded by the note that the request was cancelled.
        """
        self.session_id: Final[SessionId] = header.session_id
        self.prefix: Final[PromptPrefix] = header.prefix
        self._header: Final[SessionHeader] = header
        self._resumed: Final[bool] = resumed
        self._deps: Final[AgentDeps] = deps
        self._provider: Final[Provider] = deps.provider
        self._bus: Final[EventBus] = deps.bus
        self._clock: Final[Clock] = deps.clock
        self._config: Final[EngineConfig] = deps.config
        self._reasoning_budget: Final[ReasoningBudget] = resolve_budget(deps.config, deps.profile)
        self._tools: Final[tuple[ToolSpec, ...]] = deps.registry.specs()
        self._history: Final[History] = History(history)
        self._log: Final[SessionLog | None] = log
        self._machine: Final[StateMachine[LoopState]] = new_loop_machine()
        self._machine.subscribe(self._bus.state_observer(LOOP_MACHINE_NAME))
        self._hooks: Final[HookPoints | None] = (
            None
            if deps.hooks is None
            else HookPoints(
                deps.hooks,
                bus=deps.bus,
                pipeline=deps.pipeline,
                ids=deps.ids,
                session_id=header.session_id,
                transcript_path=str(log.path) if log is not None else None,
                permission_mode=self._permission_mode,
                recorder=deps.hook_recorder,
            )
        )
        self._dispatcher: Final[ToolDispatcher] = ToolDispatcher(
            registry=deps.registry,
            tool_context=deps.tool_context,
            pipeline=deps.pipeline,
            gate=deps.approval if deps.approval is not None else AllowAll(),
            bus=deps.bus,
            clock=deps.clock,
            ids=deps.ids,
            config=deps.config,
            loop=self._machine,
            verbatim_tools=deps.verbatim_tools,
            before_run=self._before_run,
            hooks=self._hooks,
        )
        self._guard: Final[LoopGuard] = LoopGuard(
            deps.config.loop_guard_nudge_after, deps.config.loop_guard_stop_after
        )
        self._denials: Final[DenialTracker] = DenialTracker()
        self._verify: Final[VerifyTracker] = (
            deps.verify if deps.verify is not None else VerifyTracker()
        )
        self._injected: Final[deque[str]] = deque()
        self._queued: Final[deque[QueuedMessage]] = deque()
        self._queue_count = 0  # numbers the queued messages' ids
        # A compaction someone asked for (`request_compaction`), not run yet.
        self._compaction_asked = False
        # The model request or tool run in progress; what `interrupt` cancels.
        self._active: asyncio.Task[Any] | None = None
        # The turn in progress, if any.
        self._turn: _Turn | None = None
        # The step's finished calls, for the action log: written together, in a
        # worker thread, once the step's calls have run (`_record_actions`).
        self._unlogged: Final[list[_Action]] = []
        # Id and steps of the last finished turn: what a handoff request at
        # session end is reported under.
        self._last_turn: tuple[TurnId, int] | None = None
        # Whether the last turn was interrupted (Esc, Ctrl+C): the next user
        # message is then preceded by `interrupted_note` (issue #128).
        self._interrupted = interrupted
        stored_goal = goal if goal is not None else header.goal
        if deps.memory is not None and stored_goal:
            deps.memory.restore_goal(stored_goal)
        self._prefix_tokens: Final[int] = self._provider.count_tokens(
            (self.prefix.system,), self._tools
        )
        self._budget: Final[ContextBudget] = ContextBudget.from_config(
            deps.context, prefix_tokens=self._prefix_tokens
        )
        # Set to "off" for the session when the server refuses a constrained request.
        self._constrained_retry: Literal["off", "response_format"] = _constrained_mode(
            deps.config, deps.profile
        )
        if deps.taint is not None:
            deps.taint.when_tainted(self._persist_taint)
            if deps.memory is not None:
                deps.taint.when_gated(self._quarantine_memory)

    # --- inspection -------------------------------------------------------------------

    @property
    def state(self) -> LoopState:
        """The current state of the loop."""
        return self._machine.state

    @property
    def machine(self) -> StateMachine[LoopState]:
        """The loop's state machine (for observers and transition tests)."""
        return self._machine

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation so far, without the system message."""
        return self._history.messages

    @property
    def pending_injected(self) -> tuple[str, ...]:
        """Injected messages not delivered yet."""
        return tuple(self._injected)

    @property
    def pending_queued(self) -> tuple[str, ...]:
        """Queued messages that have not started their turn yet."""
        return tuple(message.text for message in self._queued)

    @property
    def queued_messages(self) -> tuple["QueuedMessage", ...]:
        """Queued messages with their ids, in the order their turns will run."""
        return tuple(self._queued)

    def request_messages(self) -> tuple[Message, ...]:
        """Return what the next request would send: the system message, then the history."""
        return self.prefix.request(self._history.messages)

    # --- compaction on request --------------------------------------------------------

    def request_compaction(self) -> bool:
        """Ask for a compaction at the next safe point (trigger ``"manual"``, ``/compact``).

        In a running turn that is before the next model request; with no turn
        running, when the next turn starts. Asking twice before it happens asks
        once. At that point :meth:`Compactor.precheck` decides first whether
        compacting can help; if not, a ``context.nothing_to_compact`` warning
        says why and no model request is made.

        Returns:
            ``False`` if the agent has no compactor, ``True`` otherwise.
        """
        if self._deps.compactor is None:
            return False
        self._compaction_asked = True
        return True

    def compaction_refusal(self) -> str | None:
        """Say why compacting the history as it is now cannot help (no model request).

        For a front end that wants to answer ``/compact`` at once instead of at
        the next safe point.

        Returns:
            Why not, or ``None`` if a compaction may help (or there is no compactor).
        """
        compactor = self._deps.compactor
        if compactor is None:
            return None
        return compactor.precheck(self._history.messages, self._history_budget())

    # --- steering ---------------------------------------------------------------------

    def inject(self, text: str) -> None:
        """Hand the agent a message to read at the next safe point.

        In a running turn that is before the next model request (after the
        current tool calls have their results). If the model would otherwise
        finish, the message keeps the turn going. With no turn running, it is
        delivered at the start of the next one, before that turn's user message.
        """
        self._injected.append(text)
        self._bus.publish(SteeringQueued(mode="inject", text=text, pending=len(self._injected)))

    def queue(self, text: str) -> "QueuedMessage":
        """Hold a message until the current turn is over, then start a turn with it.

        Queued messages are run by :meth:`run` and :meth:`run_queued`, one turn
        each, in order, as long as each turn completes; :meth:`run_turn` alone
        leaves them queued.

        Returns:
            The message with its id (for :meth:`withdraw`).
        """
        self._queue_count += 1
        message = QueuedMessage(id=f"q{self._queue_count}", text=text)
        self._queued.append(message)
        self._bus.publish(SteeringQueued(mode="queue", text=text, pending=len(self._queued)))
        return message

    def withdraw(self, message_id: str) -> bool:
        """Take a queued message back before its turn starts.

        Returns:
            ``True`` if it was still queued, ``False`` otherwise (unknown id, or
            its turn has started).
        """
        for message in self._queued:
            if message.id == message_id:
                self._queued.remove(message)
                return True
        return False

    def interrupt(self, reason: str | None = None) -> bool:
        """Stop the running turn: cancel the model request or tool run in progress.

        The request is recorded on the turn and honoured at the next safe point even
        if nothing can be cancelled this instant (the response has just completed,
        the tools have not started yet): the turn then stops before its next step.
        The history stays valid (every tool call has a result) and ``run_turn``
        returns a result with reason ``"interrupted"``.

        Calling it again for the same turn changes nothing and publishes nothing.

        Returns:
            ``True`` if a turn is running (it will end as interrupted); ``False``
            if there is no turn to stop.
        """
        turn = self._turn
        if turn is None:
            return False
        if turn.interrupt is None:
            turn.interrupt = InterruptRequested(
                turn_id=turn.turn_id,
                during=_DURING.get(self._machine.state, "model"),
                reason=reason,
            )
            self._bus.publish(turn.interrupt)
        if self._active is not None:
            self._active.cancel()
        return True

    # --- turns ------------------------------------------------------------------------

    async def run_turn(self, text: str, *, limits: TurnLimits | None = None) -> TurnResult:
        """Append the user's message and run the loop until the turn ends.

        Args:
            text: The user's message.
            limits: Caps for this turn instead of ``EngineConfig``'s (a subagent
                that splits one budget over two turns); ``None`` uses the config.

        Raises:
            IllegalTransition: If a turn is already running or the agent is closed.
            asyncio.CancelledError: If the calling task is cancelled; the turn has
                then ended as ``interrupted`` and the history is valid.
        """
        return await self._run(UserMessage.from_text(text), queued=False, limits=limits)

    async def resume_turn(self, *, limits: TurnLimits | None = None) -> TurnResult:
        """Carry on without a new user message (after an interrupted turn).

        If the history ends with an assistant message (a response that was
        interrupted in mid-answer), a ``[system note]`` is appended first: a request
        must not end on an assistant message, which model servers read as a
        prefill and several refuse. The turn starts with fresh step, token and
        time budgets (``limits``, default ``EngineConfig``'s) and an empty loop guard;
        a front end that carries one turn on after an outage passes what is left of
        the turn's budgets.

        Raises:
            IllegalTransition: If a turn is already running or the agent is closed.
            asyncio.CancelledError: As for :meth:`run_turn`.
        """
        return await self._run(None, queued=False, limits=limits)

    async def run(self, text: str) -> tuple[TurnResult, ...]:
        """Run a turn for ``text``, then one turn per queued message while turns complete.

        Returns:
            The results, in order. Messages still queued after a turn that did
            not complete stay queued.
        """
        first = await self.run_turn(text)
        if not first.completed:
            return (first,)
        return (first, *await self.run_queued())

    async def run_queued(self) -> tuple[TurnResult, ...]:
        """Run one turn per queued message, in order, while turns complete.

        A message queued during one of these turns runs after it, in the same
        call. Messages still queued after a turn that did not complete stay
        queued.

        Returns:
            The results, in order; empty if nothing was queued.
        """
        results: list[TurnResult] = []
        while self._queued and (not results or results[-1].completed):
            follow_up = UserMessage.from_text(self._queued.popleft().text)
            results.append(await self._run(follow_up, queued=True))
        return tuple(results)

    def close(self, reason: str = "completed", detail: str | None = None) -> None:
        """End the session: publish ``session.ended`` and close the session log. Idempotent.

        Blocks on the log's final ``fsync``; :meth:`end_session` does it in a
        worker thread.

        Raises:
            IllegalTransition: If a turn is running.
        """
        if self._end(reason, detail) and self._log is not None:
            self._log.close()

    async def _aclose(self, reason: str, detail: str | None) -> None:
        """As :meth:`close`, with the log's final ``fsync`` in a worker thread (awaited)."""
        if self._end(reason, detail) and self._log is not None:
            await self._log.aclose()

    def _end(self, reason: str, detail: str | None) -> bool:
        """Move to ``CLOSED`` and append the end record; whether the log is to be closed now.

        Raises:
            IllegalTransition: If a turn is running.
        """
        previous = self._machine.state
        if previous is LoopState.CLOSED:
            return False
        self._machine.transition(LoopState.CLOSED, reason=reason)
        try:
            if previous is not LoopState.IDLE:
                self._bus.publish(SessionEnded(reason=reason, detail=detail))
            if self._log is not None:
                self._log.append_end(reason, self._bus.next_seq)
        except BaseException:
            if self._log is not None:
                self._log.close()
            raise
        return True

    async def end_session(
        self, reason: str = "completed", detail: str | None = None, *, ask_model: bool = True
    ) -> None:
        """Write the memory handoff of the session, then :meth:`close` it.

        With a memory (``AgentDeps.memory``) and at least one turn run, the
        session's ``progress.md`` entry is written first: the model is asked for
        it (one request on top of the history) unless ``ask_model`` is false, and
        the harness writes the entry itself if the answer is missing or unusable.
        The session is closed whatever happens to the handoff, also when the
        caller is cancelled while it is being written.

        Args:
            reason: Why the session ends (as for :meth:`close`).
            detail: Human-readable detail.
            ask_model: Whether the model may be asked. Pass ``False`` when the
                model server is known to be gone or the user is waiting to leave.

        Raises:
            IllegalTransition: If a turn is running.
        """
        memory = self._deps.memory
        state = self._machine.state
        try:
            if memory is not None and state in _RESTING and state is not LoopState.IDLE:
                await self._handoff(memory, "session_end", self._ask_model if ask_model else None)
            if self._hooks is not None and state in _RESTING and state is not LoopState.IDLE:
                await self._hooks.session_end(reason)
        finally:
            await self._aclose(reason, detail)

    async def _run(
        self, first: UserMessage | None, *, queued: bool, limits: TurnLimits | None = None
    ) -> TurnResult:
        state = self._machine.state
        if state not in _RESTING:
            # RUNNING_TOOLS -> AWAITING_MODEL is a legal move of the loop itself, so
            # the table alone would not refuse a second turn started in mid-turn.
            raise IllegalTransition(LOOP_MACHINE_NAME, state, LoopState.AWAITING_MODEL)
        starting = state is LoopState.IDLE
        if starting:
            self._announce_session()
        self._machine.transition(
            LoopState.AWAITING_MODEL, reason="resume" if first is None else "user message"
        )
        config = self._config
        turn = _Turn(
            turn_id=self._deps.ids.turn_id(),
            started=self._clock.monotonic(),
            limits=(
                limits
                if limits is not None
                else TurnLimits(config.max_steps, config.max_turn_tokens, config.max_turn_seconds)
            ),
        )
        self._turn = turn
        self._guard.reset()
        self._denials.reset()
        self._verify.reset()
        try:
            continues = (
                self._last_turn[0] if first is None and self._last_turn is not None else None
            )
            self._bus.publish(TurnStarted(turn_id=turn.turn_id, continues=continues))
            for lost in missing_tool_results(self._history.messages):
                self._append(lost)
            end = await self._begin(turn, first, starting=starting)
            if end is None:
                if first is not None and queued:
                    self._bus.publish(
                        SteeringDelivered(mode="queue", turn_id=turn.turn_id, text=first.text)
                    )
                end = await self._loop(turn)
        except asyncio.CancelledError:
            self._finish(turn, _End("interrupted", LoopState.INTERRUPTED, "the task was cancelled"))
            await self._commit_log()  # waits for the disk through the cancellation
            raise
        except Exception as exc:
            # The boundary of the turn: a bug below must not take the session
            # down. `_finish` closes any tool call that is still open.
            self._publish(
                ErrorEvent(
                    code="engine.internal",
                    message=f"{type(exc).__name__}: {exc}",
                    error_type=type(exc).__name__,
                )
            )
            end = _End("error", LoopState.FAILED, f"internal error: {type(exc).__name__}: {exc}")
        result = self._finish(turn, end)
        await self._commit_log()
        return result

    async def _commit_log(self) -> None:
        """Force the turn's record to disk, the ``fsync`` in a worker thread (awaited)."""
        if self._log is not None:
            await self._log.commit()

    async def _begin(
        self, turn: _Turn, first: UserMessage | None, *, starting: bool
    ) -> _End | None:
        """Add the turn's first message, after the ``SessionStart`` / ``UserPromptSubmit`` hooks.

        Returns:
            The end of the turn if a hook held the prompt back or stopped the turn,
            or the turn was interrupted meanwhile; ``None`` to run the loop.
        """
        hooks = self._hooks
        context: list[str] = []
        try:
            if hooks is not None and starting and hooks.handles(HookEvent.SESSION_START):
                source: Literal["startup", "resume"] = "resume" if self._resumed else "startup"
                started = await self._section(turn, hooks.session_start(source))
                if started:
                    context.append(f"[SessionStart hook context]\n{started}")
            if (
                hooks is not None
                and first is not None
                and hooks.handles(HookEvent.USER_PROMPT_SUBMIT)
            ):
                decision = await self._section(turn, hooks.user_prompt(first.text))
                if decision.block is not None:
                    return _End(
                        "hook_blocked",
                        LoopState.INTERRUPTED,
                        f"a UserPromptSubmit hook blocked the prompt: {decision.block}",
                    )
                if decision.context:
                    context.append(f"[UserPromptSubmit hook context]\n{decision.context}")
                if decision.stop is not None:
                    return _End("hook_stopped", LoopState.INTERRUPTED, decision.stop)
        except ChildInterrupted:
            return _interrupted("during a hook")
        except DeadlineExceeded:
            return self._time_limit()
        if first is not None:
            self._add_user_message(turn, first, context)
        else:
            self._interrupted = False  # carrying on: the interrupted work is wanted
            if context:
                self._note("\n\n".join(context))
            if self._history.messages and isinstance(self._history.messages[-1], AssistantMessage):
                self._note(resume_note())
        return None

    def _add_user_message(self, turn: _Turn, first: UserMessage, context: list[str]) -> None:
        """Append the user's message, after the notes that were written before it.

        After an interrupted turn the note that the request was cancelled comes
        first (issue #128), then the notes handed over while no turn ran, then
        the message with the "where am I" block and the hooks' context.
        """
        self._durable("verify", "when the turn started")
        if self._interrupted:
            self._interrupted = False
            self._note(interrupted_note())
        self._deliver_injected(turn)
        message = self._with_where_block(first)
        parts = tuple(TextPart(text="\n\n" + text) for text in context)
        self._append(UserMessage(content=(*message.content, *parts)))

    def _permission_mode(self) -> str:
        """The session's permission mode in Claude Code's words, for hook payloads."""
        approval = self._deps.approval
        if not isinstance(approval, PolicyApprovalGate):
            return "default"
        status = approval.policy_gate.status
        return permission_mode_name(status.mode.value, guardrails=status.guardrails)

    def _announce_session(self) -> None:
        header = self._header
        self._bus.publish(
            SessionStarted(
                model=header.model,
                profile=header.profile,
                workspace=header.workspace,
                parent_session_id=header.parent_session_id,
                parent_relation=header.parent_relation,
                resumed=self._resumed,
            )
        )
        if self._deps.taint is not None:
            # A session tainted from the start says so right after it starts,
            # whichever approval gate is installed (the policy gate's own call is
            # then a no-op).
            self._deps.taint.announce()
        memory = self._deps.memory
        if memory is not None:
            for problem in memory.startup_problems():
                self._publish(WarningEvent(code="memory.invalid_notes", message=problem))
        if self._tools != header.prefix.tools:
            self._bus.publish(
                WarningEvent(
                    code="session.tools_changed",
                    message=(
                        "the tools differ from the ones this session was started with; "
                        "the model server will re-read the prompt once"
                    ),
                    details={
                        "stored": [spec.name for spec in header.prefix.tools],
                        "current": [spec.name for spec in self._tools],
                    },
                )
            )

    def _finish(self, turn: _Turn, end: _End) -> TurnResult:
        """Move to the turn's resting state, publish ``turn.ended``, append the record.

        The caller then awaits :meth:`_commit_log`, which forces it to disk, and
        only then returns the :class:`TurnResult` (and starts no next turn before).
        ``turn.ended`` is published before that ``fsync``, on purpose: the record
        carries the session's ``next_seq``, which must count ``turn.ended`` itself,
        and other publishers may take sequence numbers while the ``fsync`` runs, so
        the event's number cannot be reserved for later. The record has reached the
        operating system when the event goes out; only a power cut in the
        ``fsync``'s window can lose a turn the UI already showed as ended, and the
        session then resumes from the turn before (as for any power cut mid-turn).
        """
        self._turn = None
        self._last_turn = (turn.turn_id, max(turn.steps, 1))
        if end.reason == "interrupted":
            self._interrupted = True
        self._close_open_calls(turn, end)
        self._machine.transition(end.state, reason=end.reason)
        self._publish(
            TurnEnded(turn_id=turn.turn_id, reason=end.reason, steps=turn.steps, detail=end.detail)
        )
        if self._log is not None:
            self._log.append_turn(
                TurnRecord(
                    turn_id=turn.turn_id,
                    reason=end.reason,
                    state=end.state.value,
                    steps=turn.steps,
                    message_count=len(self._history),
                    input_tokens=turn.input_tokens,
                    output_tokens=turn.output_tokens,
                    next_seq=self._bus.next_seq,
                    goal=self._goal(),
                )
            )
        return TurnResult(
            turn_id=turn.turn_id,
            reason=end.reason,
            state=end.state,
            steps=turn.steps,
            text=turn.text,
            detail=end.detail,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            seconds=max(0.0, self._clock.monotonic() - turn.started),
        )

    def _close_open_calls(self, turn: _Turn, end: _End) -> None:
        """Give every tool call that is still unanswered a result, whatever ended the turn.

        The dispatcher answers its calls itself, also when it is cancelled. But a
        dispatcher task that is cancelled before its first step never runs, and an
        interrupt can arrive between the response and the dispatch. This is the
        last line of the "every call gets a result" rule: it runs at every turn
        end and does nothing when the history is already valid.
        """
        if end.reason == "interrupted":
            text = CANCELLED_TEXT
        elif end.reason == "time_limit":
            text = TIME_LIMIT_TEXT
        else:
            text = f"Not run: the turn ended first ({end.reason})."
        for call in open_tool_calls(self._history.messages):
            self._append(ToolMessage.from_text(call.id, text, is_error=True))
            self._publish(
                ToolCallCompleted(
                    turn_id=turn.turn_id,
                    tool_call_id=call.id,
                    name=call.name,
                    is_error=True,
                    content=text,
                    duration_ms=0,
                )
            )

    def _cancel_text(self, turn: _Turn) -> str:
        """Say why the tool run is being cancelled right now (for the calls' results)."""
        if turn.interrupt is None and self._clock.monotonic() >= self._deadline(turn):
            return TIME_LIMIT_TEXT
        return CANCELLED_TEXT

    def _deadline(self, turn: _Turn) -> float:
        return turn.started + turn.limits.max_seconds

    # --- the loop ---------------------------------------------------------------------

    async def _loop(self, turn: _Turn) -> _End:  # noqa: PLR0911, PLR0912, PLR0915 - one exit per way a turn ends
        config = self._config
        while True:
            # The safe point: nothing is half-done here.
            if _interrupt_pending(turn):
                return _interrupted("between two steps")
            self._deliver_injected(turn)
            cap = self._cap_reached(turn)
            if cap is not None:
                return cap
            stopped = await self._compact_if_due(turn)
            if stopped is not None:
                return stopped
            turn.steps += 1
            try:
                response = await self._section(turn, self._request(turn))
            except ChildInterrupted:
                return _interrupted("during the model request")
            except DeadlineExceeded:
                return self._time_limit()
            except ContextLengthExceeded as exc:
                stopped = await self._on_context_overflow(turn, exc)
                if stopped is not None:
                    return stopped
                continue
            except (ProviderUnavailable, RateLimited) as exc:
                self._publish_error("provider.unavailable", exc)
                return _End("provider_unavailable", LoopState.INTERRUPTED, str(exc))
            except ProviderError as exc:
                if turn.constrain_tool is not None and _is_refusal(exc):
                    # The constrained retry was refused; carry on without it.
                    turn.constrain_tool = None
                    self._constrained_retry = "off"
                    self._publish(
                        WarningEvent(
                            code="engine.constrained_unsupported",
                            message=f"the server refused a constrained request: {exc}",
                        )
                    )
                    continue
                self._publish_error("provider.error", exc)
                return _End("error", LoopState.FAILED, str(exc))
            turn.constrain_tool = None

            if _interrupt_pending(turn):
                # The response completed in the instant it was interrupted. Keep the
                # answer text the user has seen; its tool calls are not run.
                kept = not response.repetition and response.overrun is None
                if kept and response.message.text.strip():
                    self._append(AssistantMessage(content=_prose(response.message)))
                return _interrupted("as the model response completed")

            if response.overrun is not None:
                stopped = self._on_overrun(turn, response, response.overrun)
                if stopped is not None:
                    return stopped
                continue

            if response.repetition:
                self._publish(
                    ModelResponseDiscarded(
                        turn_id=turn.turn_id, step=turn.steps, reason="repetition"
                    )
                )
                turn.recoveries += 1
                stop = turn.recoveries > config.max_recovery_nudges
                self._publish(
                    LoopGuardTriggered(
                        turn_id=turn.turn_id,
                        kind="repeated_text",
                        count=turn.recoveries,
                        action="stop" if stop else "nudge",
                    )
                )
                if stop:
                    return _End(
                        "loop_guard", LoopState.FAILED, "the model kept repeating the same text"
                    )
                self._note(repetition_note())
                continue

            if response.calls:
                self._append(response.message)
                turn.recoveries = turn.budget_retries = 0
                self._machine.transition(LoopState.RUNNING_TOOLS, reason="tool calls")
                try:
                    outcomes = await self._section(
                        turn,
                        self._dispatcher.run(
                            turn.turn_id,
                            response.calls,
                            self._deliver_result,
                            lambda: self._cancel_text(turn),
                        ),
                    )
                except ChildInterrupted:
                    self._durable("restore_pending")
                    return _interrupted("during a tool call")
                except DeadlineExceeded:
                    self._durable("restore_pending")
                    return self._time_limit()
                finally:
                    await self._record_actions()
                await self._check_durable_files()
                stopped = (
                    _hook_stopped(outcomes)
                    or self._denial_limit(outcomes)
                    or self._review(turn, outcomes)
                )
                if stopped is not None:
                    return stopped
                continue

            unusable = self._unusable(turn, response)
            if unusable is not None:
                turn.recoveries += 1
                if turn.recoveries > config.max_recovery_nudges:
                    return _End(
                        "no_progress",
                        LoopState.FAILED,
                        f"the model returned nothing usable {turn.recoveries} times in a row",
                    )
                self._publish(
                    WarningEvent(
                        code="engine.recovery_nudge",
                        message="the response had no answer and no tool call; nudging the model",
                        details={"finish_reason": response.finish.value, "count": turn.recoveries},
                    )
                )
                self._note(unusable)
                continue

            self._append(response.message)
            turn.recoveries = turn.budget_retries = 0
            turn.text = response.message.text
            if self._injected:
                continue
            unverified = self._verify.take_reminder() if config.verify_nudge else ()
            if unverified:
                self._publish(
                    WarningEvent(
                        code="engine.verify_nudge",
                        message="the model finished after editing without running a check",
                        details={"edited": list(unverified)},
                    )
                )
                self._note(verify_note(unverified))
                continue
            try:
                stopped = await self._stop_hooks(turn)
            except ChildInterrupted:
                return _interrupted("during a Stop hook")
            except DeadlineExceeded:
                return self._time_limit()
            if stopped is None:
                continue
            return stopped

    def _on_overrun(
        self, turn: _Turn, response: _Response, overrun: ReasoningOverrun
    ) -> _End | None:
        """After a response stopped for its reasoning: ask again with less thinking.

        Nothing of the response was kept, so the retry is the same request with a
        lower effort, and the server's cached prompt stays valid. The lower effort
        stays for the rest of the turn. With no lower
        effort left (or the retries used up) the response counts as unusable: a
        repetition goes to the loop guard, anything else gets a note telling the
        model to act now. Returns how the turn ends, or ``None`` to go on.
        """
        effort = retry_effort(self._reasoning_budget, response.effort, turn.budget_retries)
        self._publish(
            ModelResponseDiscarded(
                turn_id=turn.turn_id,
                step=turn.steps,
                reason=_BUDGET_FINISH,
                kind=overrun.kind,
                retry_effort=None if effort is None else effort.value,
            )
        )
        self._publish(
            WarningEvent(
                code="engine.reasoning_budget",
                message=_overrun_message(overrun, effort),
                details={
                    "kind": overrun.kind,
                    "reasoning_tokens": overrun.tokens,
                    "seconds": round(overrun.seconds, 1),
                    "effort": None if response.effort is None else response.effort.value,
                    "retry_effort": None if effort is None else effort.value,
                    "retries": turn.budget_retries,
                },
            )
        )
        if effort is not None:
            turn.budget_retries += 1
            turn.reduced_effort = effort
            return None
        turn.recoveries += 1
        stop = turn.recoveries > self._config.max_recovery_nudges
        if overrun.kind in ("repetition", "degenerate"):
            self._publish(
                LoopGuardTriggered(
                    turn_id=turn.turn_id,
                    kind="repeated_text",
                    count=turn.recoveries,
                    action="stop" if stop else "nudge",
                )
            )
            if stop:
                return _End(
                    "loop_guard", LoopState.FAILED, "the model kept repeating the same text"
                )
            self._note(repetition_note())
            return None
        if stop:
            return _End(
                "no_progress",
                LoopState.FAILED,
                f"the model returned nothing usable {turn.recoveries} times in a row",
            )
        self._publish(
            WarningEvent(
                code="engine.recovery_nudge",
                message="the response had no answer and no tool call; nudging the model",
                details={"finish_reason": _BUDGET_FINISH, "count": turn.recoveries},
            )
        )
        self._note(reasoning_budget_note())
        return None

    async def _stop_hooks(self, turn: _Turn) -> _End | None:
        """Run the ``Stop`` hooks as the model finishes; ``None`` keeps the turn going.

        A hook that blocks the stop gets its reason to the model, at most
        :data:`~atrox.engine.hooks.MAX_STOP_CONTINUATIONS` times in a row; the step,
        token and time caps hold as always.
        """
        done = _End("completed", LoopState.DONE)
        hooks = self._hooks
        if hooks is None or not hooks.handles(HookEvent.STOP):
            return done
        active = turn.stop_continuations > 0
        decision = await self._section(turn, hooks.stop(turn.text, active=active))
        if decision.stop is not None:
            return _End("hook_stopped", LoopState.INTERRUPTED, decision.stop)
        if decision.proceed is None:
            return done
        if turn.stop_continuations >= MAX_STOP_CONTINUATIONS:
            self._publish(
                WarningEvent(
                    code="hook.stop_loop",
                    message=(
                        f"a Stop hook kept the turn going {turn.stop_continuations} times in a "
                        "row; the turn ends anyway"
                    ),
                    details={"limit": MAX_STOP_CONTINUATIONS},
                )
            )
            return done
        turn.stop_continuations += 1
        self._note(f"[Stop hook] asks you to continue: {decision.proceed}")
        return None

    def _unusable(self, turn: _Turn, response: _Response) -> str | None:
        """Return the note for a response with no calls that is not a final answer.

        Appends what is worth keeping of the response (cut-off answer text) first.
        """
        text = response.message.text.strip()
        if response.constrained:
            # The answer had to be a tool call. Whatever came instead (JSON the
            # parser could not read as a call) is not an answer for the user.
            return constrained_response_note()
        if response.finish is FinishReason.LENGTH:
            if text:
                self._append(response.message)
                return truncated_response_note(reasoning_only=False)
            # Nothing but thinking came out. Keeping thousands of tokens of it would
            # only fill the context; ask again with thinking off.
            turn.thinking = ThinkingEffort.OFF
            return truncated_response_note(reasoning_only=True)
        if not text:
            return empty_response_note()
        return None

    def _review(self, turn: _Turn, outcomes: Sequence[CallOutcome]) -> _End | None:
        """After a tool step: loop guard, malformed-call streaks, verify tracking.

        Returns:
            The end of the turn if the loop guard stops it, else ``None`` (the loop
            is back in ``AWAITING_MODEL`` and nudges are appended).
        """
        config = self._config
        notes: list[str] = []
        stop: GuardFinding | None = None
        for outcome in outcomes:
            name = outcome.call.name
            self._verify.record(name, outcome.result)
            # A streak belongs to the tool the call was about: bad arguments to two
            # different deferred tools are not two failures of `call_tool`.
            target = outcome.tool_name
            if outcome.malformed:
                turn.malformed[target] = turn.malformed.get(target, 0) + 1
                turn.malformed_via[target] = name
            else:
                turn.malformed.pop(target, None)
            finding = self._guard.record(outcome.call, outcome.result)
            if finding is None:
                continue
            self._publish(
                LoopGuardTriggered(
                    turn_id=turn.turn_id,
                    kind=finding.kind,
                    count=finding.count,
                    action=finding.action.value,
                )
            )
            if finding.action is GuardAction.STOP:
                stop = stop or finding
            else:
                note = loop_guard_note(finding)
                if note not in notes:
                    notes.append(note)
        if stop is not None:
            what = "error" if stop.kind == "identical_error" else "call"
            return _End(
                "loop_guard",
                LoopState.FAILED,
                f"stopped: `{stop.tool}` repeated the same {what} {stop.count} times",
            )
        self._machine.transition(LoopState.AWAITING_MODEL, reason="tool results")
        if notes:
            self._note("\n\n".join(notes))
        if self._constrained_retry != "off":
            for name, failures in turn.malformed.items():
                if failures >= config.malformed_calls_before_constrained:
                    # Constrain to the tool the model can call (the router).
                    turn.constrain_tool = turn.malformed_via.get(name, name)
                    self._publish(
                        WarningEvent(
                            code="engine.constrained_retry",
                            message=f"{failures} unusable `{name}` calls in a row; "
                            "constraining the next response",
                            details={"tool": name, "failures": failures},
                        )
                    )
                    break
        return None

    def _denial_limit(self, outcomes: Sequence[CallOutcome]) -> _End | None:
        """Count denied calls; return the end of the turn if a denial limit is reached."""
        stop: str | None = None
        for outcome in outcomes:
            stop = self._denials.record(outcome.state is ToolCallState.DENIED) or stop
        return None if stop is None else _End("denial_limit", LoopState.INTERRUPTED, stop)

    def _cap_reached(self, turn: _Turn) -> _End | None:
        limits = turn.limits
        if turn.steps >= limits.max_steps:
            return _End(
                "step_limit",
                LoopState.INTERRUPTED,
                f"stopped after {turn.steps} model requests (engine.max_steps)",
            )
        used = turn.input_tokens + turn.output_tokens
        if used >= limits.max_tokens:
            return _End(
                "token_limit",
                LoopState.INTERRUPTED,
                f"stopped after {used} tokens (engine.max_turn_tokens)",
            )
        if self._clock.monotonic() - turn.started >= limits.max_seconds:
            return self._time_limit()
        return None

    def _time_limit(self) -> _End:
        turn = self._turn
        seconds = turn.limits.max_seconds if turn is not None else self._config.max_turn_seconds
        return _End(
            "time_limit",
            LoopState.INTERRUPTED,
            f"stopped after {seconds:g} s (engine.max_turn_seconds)",
        )

    # --- compaction hook (atrox.engine.compaction) --------------------------------------

    def _history_budget(self) -> int:
        return self._budget.history_tokens

    def _history_tokens(self) -> int:
        return self._provider.count_tokens(self._history.messages, ())

    def _prompt_tokens(self, extra: tuple[Message, ...] = ()) -> int:
        """The size of the next prompt (plus ``extra``) as the server is expected to count it."""
        estimated = self._prefix_tokens + self._history_tokens()
        if extra:
            estimated += self._provider.count_tokens(extra, ())
        sizer = self._deps.sizer
        return estimated if sizer is None else sizer.used_tokens(estimated)

    async def _compact_if_due(self, turn: _Turn) -> _End | None:
        """At the safe point: mask, compact if due, and refuse to send an overflow.

        Returns:
            The end of the turn if compaction was interrupted or ran into the time
            cap, or if the history does not fit the window and could not be made
            to; ``None`` otherwise (compacted, failed harmlessly, or not due).
        """
        self._mask_if_due()
        compactor = self._deps.compactor
        if compactor is not None and self._compaction_asked:
            self._compaction_asked = False
            stopped = await self._compact_on_request(turn, compactor)
            if stopped is not None:
                return stopped
        elif (
            compactor is not None
            and turn.compaction.state is not TurnCompaction.HELD_BACK
            and compactor.due(self._history_tokens(), self._history_budget())
        ):
            stopped = await self._compact(turn, compactor, "threshold")
            if stopped is not None:
                return stopped
        budget = self._budget
        tokens = self._prompt_tokens()
        if budget.fits(tokens):
            return None
        # Never sent: a server may truncate an over-long prompt without a word. The
        # estimate is calibrated by the sizer, and the margin covers what is left.
        stopped = await self._on_context_overflow(
            turn,
            ContextLengthExceeded(
                f"the prompt is about {tokens} tokens, the most that fits is "
                f"{budget.prompt_limit - budget.prompt_margin} (a margin of "
                f"{budget.prompt_margin} kept free); the request was not sent"
            ),
        )
        if stopped is None and not budget.fits(self._prompt_tokens()):
            return self._overflow_end(" and is still too large after compaction")
        return stopped

    async def _compact_on_request(self, turn: _Turn, compactor: Compactor) -> _End | None:
        """Run the compaction asked for, unless the compactor says it cannot help."""
        try:
            why = compactor.precheck(self._history.messages, self._history_budget())
        except Exception as exc:
            # A boundary like the compactor: reported, and the compaction is tried.
            self._publish_error("context.precheck_failed", exc)
            why = None
        if why is not None:
            self._publish(
                WarningEvent(
                    code=NOTHING_TO_COMPACT,
                    message=f"the compaction asked for was not run: {why}",
                    details={"tokens": self._history_tokens()},
                )
            )
            return None
        return await self._compact(turn, compactor, "manual")

    def _mask_if_due(self) -> None:
        """At the safe point: let the masker replace old tool results by stubs."""
        masker = self._deps.masker
        if masker is None:
            return
        history = self._history.messages
        before = self._provider.count_tokens(history, ())
        try:
            result = masker.mask(history, before, self._history_budget())
        except Exception as exc:
            # A boundary like the compactor: reported, and the turn goes on.
            self._publish_error("context.mask_failed", exc)
            return
        if result is None:
            return
        messages = tuple(result.messages)
        if len(messages) != len(history) or open_tool_calls(messages):
            self._publish(
                WarningEvent(
                    code="context.mask_rejected",
                    message="the masked history is not valid; the history was left as it was",
                )
            )
            return
        self._history.replace(messages)
        if self._log is not None:
            self._log.append_compaction(messages)
        self._publish(
            ContextMaskApplied(
                masked_results=result.masked_results,
                tokens_before=before,
                tokens_after=self._provider.count_tokens(messages, ()),
            )
        )

    async def _on_context_overflow(self, turn: _Turn, exc: ContextLengthExceeded) -> _End | None:
        """Handle a request that no longer fits the context window.

        With a compactor, compact and let the loop make the request again. Without
        one, or if compaction fails, the turn stops with a clear message.

        Returns:
            The end of the turn, or ``None`` to retry the request.
        """
        self._publish_error("context.length_exceeded", exc)
        compactor = self._deps.compactor
        if compactor is not None:
            stopped = await self._compact(turn, compactor, "context_exceeded")
            if stopped is not None:
                return stopped
            if turn.compaction.state is TurnCompaction.CLEAR:
                return None
        return self._overflow_end(
            " and could not be compacted"
            if compactor is not None
            else "; start a new session or fork this one from an earlier message"
        )

    def _overflow_end(self, why: str) -> _End:
        return _End(
            "context_overflow",
            LoopState.FAILED,
            "the conversation no longer fits the model's context window "
            f"({self._deps.context.window_tokens} tokens configured){why}",
        )

    async def _compact(  # noqa: PLR0912 - one branch per way a compaction ends
        self, turn: _Turn, compactor: Compactor, trigger: CompactionTrigger
    ) -> _End | None:
        """Run the compactor in ``COMPACTING`` and, if it succeeds, swap the history.

        Returns:
            The end of the turn if the compaction was interrupted or hit the time
            cap (the history is unchanged); ``None`` otherwise, with the loop back
            in ``AWAITING_MODEL`` and ``turn.compaction`` saying how it went.
        """
        if self._hooks is not None and self._hooks.handles(HookEvent.PRE_COMPACT):
            try:
                held = await self._section(
                    turn, self._hooks.pre_compact("manual" if trigger == "manual" else "auto")
                )
            except ChildInterrupted:
                return _interrupted("during a PreCompact hook")
            except DeadlineExceeded:
                return self._time_limit()
            if held is not None:
                _compaction_failed(turn)
                self._publish(
                    CompactionFailed(
                        reason=f"a PreCompact hook held it back: {held}",
                        consecutive_failures=turn.compaction_failures,
                    )
                )
                return None
        history = self._history.messages
        before = self._provider.count_tokens(history, ())
        self._machine.transition(LoopState.COMPACTING, reason=trigger)
        self._publish(CompactionStarted(trigger=trigger, tokens_before=before))
        started = self._clock.monotonic()
        request = CompactionRequest(
            turn_id=turn.turn_id,
            trigger=trigger,
            prefix=self.prefix,
            history=history,
            history_tokens=before,
            history_budget_tokens=self._history_budget(),
        )
        failure: str | None = None
        result: CompactionResult | None = None
        memory = self._deps.memory
        try:
            if memory is not None:
                # The history that is about to be summarised is the last chance to
                # get the handoff from the model. A context that is already too
                # long cannot take the question: memory writes the entry itself.
                ask = self._ask_model if trigger != "context_exceeded" else None
                self._publish(
                    CompactionProgress(
                        phase="preparing", detail="writing the handoff to progress.md"
                    )
                )
                await self._section(turn, self._handoff(memory, "compaction", ask))
            self._durable("verify", "before the compaction")
            result = await self._section(turn, compactor.compact(request))
        except ChildInterrupted:
            return _interrupted("during compaction")
        except DeadlineExceeded:
            return self._time_limit()
        except Exception as exc:
            # The compactor is a boundary like a tool: its failure is reported and
            # the turn goes on with the history it had.
            failure = f"{type(exc).__name__}: {exc}"
        if result is None:
            failure = failure or "the compactor returned no history"
        elif open_tool_calls(tuple(result.messages)):
            failure = "the compacted history has unanswered tool calls"
        if failure is not None or result is None:
            _compaction_failed(turn)
            self._publish(
                CompactionFailed(
                    reason=failure or "failed", consecutive_failures=turn.compaction_failures
                )
            )
        else:
            messages = tuple(result.messages)
            self._history.replace(messages)
            if self._log is not None:
                self._log.append_compaction(messages)
            _compaction_succeeded(turn)
            self._publish(
                CompactionCompleted(
                    tokens_before=before,
                    tokens_after=self._provider.count_tokens(messages, ()),
                    summary_tokens=result.summary_tokens,
                    duration_ms=_ms(self._clock.monotonic() - started),
                )
            )
            block = self._where_block(None, after_compaction=True)
            if block:
                self._note(where_note(block))
        self._machine.transition(LoopState.AWAITING_MODEL, reason="compaction finished")
        return None

    async def _section(self, turn: _Turn, work: Coroutine[Any, Any, T]) -> T:
        """Run one interruptible piece of the turn, bounded by the turn's time cap.

        Raises:
            ChildInterrupted: The turn was interrupted, before or while ``work`` ran.
            DeadlineExceeded: The turn's time cap passed while ``work`` ran.
        """
        if _interrupt_pending(turn):
            work.close()  # never started; closing it avoids a "never awaited" warning
            raise ChildInterrupted("interrupted before the next step")
        remaining = self._deadline(turn) - self._clock.monotonic()
        try:
            return await run_with_deadline(self._clock, work, remaining, started=self._activate)
        finally:
            self._active = None

    def _activate(self, task: "asyncio.Task[Any]") -> None:
        self._active = task

    # --- one model request ------------------------------------------------------------

    def _settings(self, turn: _Turn) -> StreamSettings:
        config = self._config
        thinking = None if config.thinking == "default" else ThinkingEffort(config.thinking)
        response_format: dict[str, Any] | None = None
        if turn.reduced_effort is not None:
            thinking = turn.reduced_effort
        if turn.thinking is not None:
            thinking, turn.thinking = turn.thinking, None
        if turn.constrain_tool is not None:
            # A constrained answer is the call itself; reasoning has no place in it.
            thinking = ThinkingEffort.OFF
            response_format = _call_schema(turn.constrain_tool, self._tools)
        return StreamSettings(
            max_output_tokens=config.max_output_tokens,
            thinking=thinking,
            response_format=response_format,
        )

    async def _request(self, turn: _Turn) -> _Response:  # noqa: PLR0912, PLR0915 - one branch per stream item
        settings = self._settings(turn)
        messages = self.request_messages()
        history_tokens = self._provider.count_tokens(self._history.messages, ())
        context = self._deps.context
        self._publish(
            ContextBudgetUpdated(
                window_tokens=context.window_tokens,
                prefix_tokens=self._prefix_tokens,
                history_tokens=history_tokens,
                history_budget_tokens=self._history_budget(),
            )
        )
        self._publish(
            ModelRequestStarted(
                turn_id=turn.turn_id,
                step=turn.steps,
                model=self._header.model,
                message_count=len(messages),
                tool_count=len(self._tools),
            )
        )
        started = self._clock.monotonic()
        first_token: float | None = None
        parts = _Parts()
        calls: list[ToolCallComplete] = []
        usage: Usage | None = None
        timings: Timings | None = None
        finish = FinishReason.OTHER
        finish_text = "error"
        unsent = False
        repetition = False
        overrun: ReasoningOverrun | None = None
        text_watch = self._detector()
        reasoning = ReasoningWatch(self._reasoning_budget, self._detector(), DegenerationDetector())
        # Stops a response that reasons past its time budget, even one gone quiet.
        alarm = Alarm(self._clock)
        try:
            async with aclosing(
                self._provider.stream(messages, self._tools, settings=settings)
            ) as stream:
                try:
                    async for item in stream:
                        now = self._clock.monotonic()
                        if first_token is None and not isinstance(item, UsageReport | Finish):
                            first_token = now
                        if isinstance(item, TextDelta | ToolCallDelta | ToolCallComplete):
                            reasoning.answer_started()
                            alarm.clear()
                        if isinstance(item, TextDelta):
                            parts.add_text(item.text)
                            self._publish(
                                ModelTextDelta(
                                    turn_id=turn.turn_id, step=turn.steps, text=item.text
                                )
                            )
                            repetition = text_watch.feed(item.text)
                        elif isinstance(item, ReasoningDelta):
                            parts.add_reasoning(item.text)
                            self._publish(
                                ModelReasoningDelta(
                                    turn_id=turn.turn_id, step=turn.steps, text=item.text
                                )
                            )
                            timed = reasoning.deadline() is not None
                            overrun = reasoning.feed(item.text, now)
                            deadline = reasoning.deadline()
                            if not timed and deadline is not None:
                                alarm.set(deadline - now)
                        elif isinstance(item, ReasoningComplete):
                            parts.complete_reasoning(item.part)
                        elif isinstance(item, ToolCallDelta):
                            self._publish(
                                ModelToolCallDelta(
                                    turn_id=turn.turn_id,
                                    step=turn.steps,
                                    index=item.index,
                                    tool_call_id=None if item.id is None else ToolCallId(item.id),
                                    name=item.name,
                                    arguments_delta=item.arguments,
                                )
                            )
                        elif isinstance(item, ToolCallComplete):
                            calls.append(item)
                            parts.add(item.part)
                            self._publish(
                                ModelToolCallComplete(
                                    turn_id=turn.turn_id,
                                    step=turn.steps,
                                    index=item.index,
                                    call=item.part,
                                    parse_status=_PARSE_STATUS[item.call.status],
                                    source=item.call.source.value,
                                )
                            )
                        elif isinstance(item, UsageReport):
                            usage, timings = item.usage, item.timings
                        else:
                            finish = item.reason
                        if repetition or overrun is not None:
                            break
                finally:
                    # No await between the loop and here: the alarm can only
                    # cancel this task while it waits for the stream.
                    alarm.clear()
            if overrun is not None:
                finish_text = _BUDGET_FINISH
            else:
                finish_text = "repetition" if repetition else finish.value
        except ProviderUnavailable as exc:
            unsent = not exc.sent and not parts.all()
            raise
        except asyncio.CancelledError:
            if not alarm.absorb():
                finish_text = "cancelled"
                # Keep what the user has already read; drop calls that never ran.
                prose = parts.prose()
                if any(isinstance(part, TextPart) and part.text.strip() for part in prose):
                    self._append(AssistantMessage(content=prose))
                raise
            # Only the reasoning alarm: the stream is closed, the response dropped.
            overrun = reasoning.overrun("seconds", self._clock.monotonic())
            finish_text = _BUDGET_FINISH
        finally:
            content = parts.all()
            if not unsent:
                # A request that provably never reached the server (refused, no such
                # host) used nothing; any other failure (a read timeout, a 5xx) came
                # after the server may have read the prompt, and is charged the
                # estimate, so a server that always times out still spends budget.
                charged = self._account(turn, messages, content, usage)
                if usage is None and (repetition or overrun is not None):
                    # Stopped by the harness: the server never reported usage, but the
                    # tokens were spent. Charge the estimate (goal budgets, totals).
                    usage = charged
            self._publish(
                ModelResponseComplete(
                    turn_id=turn.turn_id,
                    step=turn.steps,
                    finish_reason=finish_text,
                    content=content,
                    usage=usage if usage is not None else Usage(),
                    timings=self._timings(started, first_token, timings),
                )
            )
        dropped = repetition or overrun is not None
        return _Response(
            message=AssistantMessage(content=parts.all()),
            calls=() if dropped else tuple(calls),
            finish=finish,
            repetition=repetition,
            constrained=settings.response_format is not None,
            overrun=overrun,
            effort=settings.thinking,
        )

    def _detector(self) -> RepetitionDetector:
        config = self._config
        return RepetitionDetector(
            min_chars=config.repetition_min_chars,
            min_repeats=config.repetition_min_repeats,
            max_period=config.repetition_max_period,
        )

    def _account(
        self,
        turn: _Turn,
        messages: Sequence[Message],
        content: Sequence[AssistantContentPart],
        usage: Usage | None,
    ) -> Usage:
        """Add one request's tokens to the turn; estimate what the server did not report.

        Returns:
            The counts charged: the server's where it reported them, estimates
            otherwise.
        """
        reported_in = usage.input_tokens if usage is not None else None
        reported_out = usage.output_tokens if usage is not None else None
        if reported_in is None:
            reported_in = self._provider.count_tokens(messages, self._tools)
        if reported_out is None:
            produced = "".join(
                part.text if isinstance(part, TextPart | ReasoningPart) else part.arguments
                for part in content
            )
            reported_out = estimate_text_tokens(produced)
        turn.input_tokens += reported_in
        turn.output_tokens += reported_out
        reasoning = usage.reasoning_tokens if usage is not None else None
        if reasoning is None:
            reasoning = estimate_text_tokens(
                "".join(part.text for part in content if isinstance(part, ReasoningPart))
            )
        return Usage(
            input_tokens=reported_in, output_tokens=reported_out, reasoning_tokens=reasoning
        )

    def _timings(
        self, started: float, first_token: float | None, timings: Timings | None
    ) -> ModelTimings:
        return ModelTimings(
            total_ms=_ms(self._clock.monotonic() - started),
            first_token_ms=None if first_token is None else _ms(first_token - started),
            server_prompt_ms=(
                None
                if timings is None or timings.prompt_ms is None
                else _ms(timings.prompt_ms / _MS_PER_S)
            ),
            server_generation_ms=(
                None
                if timings is None or timings.output_ms is None
                else _ms(timings.output_ms / _MS_PER_S)
            ),
        )

    # --- history and events -----------------------------------------------------------

    def _append(self, message: Message) -> None:
        """Append to the history and, if the session is persisted, to its log."""
        self._history.append(message)
        if self._log is not None:
            self._log.append_message(message)

    def _note(self, text: str) -> None:
        """Append a harness note for the model."""
        self._append(UserMessage.from_text(text))

    def _deliver_result(self, outcome: CallOutcome) -> None:
        call = outcome.call
        args: Mapping[str, Any] = call.parsed if call.parsed is not None else {}
        files: Sequence[str] = ()
        if not outcome.malformed and call.name in self._deps.registry:
            try:
                files = self._deps.registry.get(call.name).touches_paths(
                    args, self._deps.tool_context.workspace_root
                )
            except (AtroxError, OSError, ValueError, TypeError):
                files = ()
        if not outcome.ran:
            # Cancelled or abandoned (it may have started): its grant ends here.
            self._durable("end_call", tool_call_id=call.id)
        else:
            # What the call changed on disk is checked first: a restore taints.
            self._durable("after_call", outcome.tool_name, files, tool_call_id=call.id)
            if self._deps.taint is not None:
                # Before the result is appended: a taint record names the index at
                # which the untrusted content enters the history.
                self._deps.taint.observe(outcome.tool_name, args, tool_call_id=call.id, paths=files)
        self._append(
            ToolMessage.from_text(
                outcome.call.id, outcome.result.content, is_error=outcome.result.is_error
            )
        )
        if self._deps.memory is not None:
            self._unlogged.append(_Action(call.name, args, outcome.result, files))

    async def _record_actions(self) -> None:
        """Write the step's calls to the action log, in order, in a worker thread.

        Batched per step: the dispatcher delivers each call's result on the event
        loop, and the log's witnessed appends (each one a few ``fsync`` of the
        integrity manifest) are written together, off the loop, once the step's
        calls have run, also when the step was cut short. The step's next move
        (the durable-file check, the next model request) waits for them.
        """
        memory = self._deps.memory
        actions = tuple(self._unlogged)
        self._unlogged.clear()
        if memory is None or not actions:
            return

        def write() -> list[Exception]:
            failures: list[Exception] = []
            for action in actions:
                try:
                    memory.record_action(action.tool, action.args, action.result, action.files)
                except (AtroxError, OSError) as exc:
                    failures.append(exc)
            return failures

        for exc in await run_blocking(write):
            self._memory_failed("the action log could not be written", exc)

    # --- durable files ----------------------------------------------------------------

    def _durable(
        self,
        step: Literal["verify", "after_call", "end_call", "restore_pending"],
        tool: str = "",
        files: Sequence[str] = (),
        *,
        tool_call_id: str | None = None,
    ) -> None:
        """Run one synchronous step of the durable-file check; a failure is reported."""
        durable = self._deps.durable
        if durable is None:
            return
        try:
            if step == "after_call":
                durable.after_call(tool, files, tool_call_id=tool_call_id)
            elif step == "end_call":
                durable.end_call(tool_call_id or "")
            elif step == "verify":
                durable.verify(tool)
            else:
                durable.restore_pending()
        except (AtroxError, OSError) as exc:
            self._durable_failed(exc)

    async def _check_durable_files(self) -> None:
        """Settle the instruction changes of the step (a person may be asked)."""
        durable = self._deps.durable
        if durable is None:
            return
        try:
            await run_with_deadline(
                self._clock, durable.after_step(), self._config.approval_timeout_s
            )
        except DeadlineExceeded:
            self._durable("restore_pending")
        except asyncio.CancelledError:
            self._durable("restore_pending")
            raise
        except (AtroxError, OSError) as exc:
            self._durable_failed(exc)
            self._durable("restore_pending")

    def _before_run(self, tool: str, tool_call_id: str) -> None:
        """The durable-file check right before a call runs; a failure is reported and raised.

        Unlike the other steps it fails closed: the dispatcher does not run the call
        (its approved writes would run without their grant).
        """
        durable = self._deps.durable
        if durable is None:
            return
        try:
            durable.before_run(tool, tool_call_id=tool_call_id)
        except (AtroxError, OSError) as exc:
            self._durable_failed(exc)
            raise

    def _durable_failed(self, exc: Exception) -> None:
        self._publish(
            ErrorEvent(
                code="integrity.check_failed",
                message=f"the memory and instruction files could not be verified: {exc}",
                error_type=type(exc).__name__,
            )
        )

    # --- taint ------------------------------------------------------------------------

    def _persist_taint(self, source: TaintSource) -> None:
        """Record the session's taint in its file (once), so a resume keeps it."""
        if self._log is None:
            return
        try:
            self._log.append_taint(source, len(self._history))
        except (AtroxError, OSError) as exc:
            # The taint holds in this process; only a later resume would lose it.
            self._publish(
                ErrorEvent(
                    code="session.taint_not_saved",
                    message=f"the session's taint could not be written to its file: {exc}",
                    error_type=type(exc).__name__,
                )
            )

    def _quarantine_memory(self, source: TaintSource) -> None:
        """Mark the session's memory tainted: memory writes go to the inbox from now on."""
        memory = self._deps.memory
        if memory is None:  # pragma: no cover - only subscribed with a memory
            return
        try:
            memory.mark_tainted(source.describe())
        except (AtroxError, OSError) as exc:
            self._memory_failed("memory could not be marked tainted", exc)

    # --- memory -----------------------------------------------------------------------

    def _goal(self) -> str | None:
        """The session's goal as memory has it, for the turn record; ``None`` without one."""
        memory = self._deps.memory
        if memory is None:
            return None
        return memory.goal or None

    def _memory_failed(self, what: str, exc: Exception) -> None:
        """Report a failure of the memory hook; memory never ends a turn."""
        self._publish(
            WarningEvent(
                code="memory.failed",
                message=f"{what}: {exc}",
                details={"error_type": type(exc).__name__},
            )
        )

    def _where_block(self, user_text: str | None, *, after_compaction: bool = False) -> str:
        memory = self._deps.memory
        if memory is None:
            return ""
        try:
            return memory.turn_block(user_text, after_compaction=after_compaction)
        except (AtroxError, OSError) as exc:
            self._memory_failed("the per-turn memory block could not be built", exc)
            return ""

    def _with_where_block(self, message: UserMessage) -> UserMessage:
        """Return the user's message with the "where am I" block as a further text part."""
        block = self._where_block(message.text)
        if not block:
            return message
        note = TextPart(text="\n\n" + where_note(block))
        return UserMessage(content=(*message.content, note))

    async def _handoff(
        self,
        memory: SessionMemory,
        reason: HandoffReason,
        ask: ModelAsker | None,
    ) -> None:
        """Have memory write the handoff entry; report a failure or a fallback."""
        try:
            problem = await memory.handoff(reason, ask)
        except (AtroxError, OSError) as exc:
            self._memory_failed("the handoff (progress.md) could not be written", exc)
            return
        if problem is not None:
            self._publish(
                WarningEvent(
                    code="memory.handoff_fallback",
                    message=f"the harness wrote the handoff entry itself: {problem}",
                    details={"reason": reason},
                )
            )

    async def _ask_model(self, prompt: str) -> str:
        """Ask the model one question on top of the history and return its answer text.

        The request is the unchanged prefix, the history and ``prompt``, so the
        server's prompt cache is reused; nothing is appended to the history. It
        is published as ``model.request_started`` / ``model.response_complete``
        with purpose ``"handoff"``, under the turn in progress (or the last one),
        and its tokens are added to the turn in progress.

        Raises:
            ContextLengthExceeded: The request would not fit the window (with the
                prompt margin and its output limit); it is not sent.
            ProviderError: The request failed.
            DeadlineExceeded: No answer within ``HANDOFF_TIMEOUT_S``.
        """
        question = UserMessage.from_text(prompt)
        tokens = self._prompt_tokens((question,))
        if not self._budget.fits(tokens, HANDOFF_MAX_OUTPUT_TOKENS):
            raise ContextLengthExceeded(
                f"the handoff request would be about {tokens} tokens, more than fits with "
                f"its output limit and a margin of {self._budget.prompt_margin}; it was not sent"
            )
        messages = (*self.request_messages(), question)
        settings = StreamSettings(
            max_output_tokens=HANDOFF_MAX_OUTPUT_TOKENS,
            thinking=ThinkingEffort.OFF,
            tool_choice="none",
        )
        turn = self._turn
        if turn is not None:
            turn_id, step = turn.turn_id, max(turn.steps, 1)
        elif self._last_turn is not None:
            turn_id, step = self._last_turn
        else:  # pragma: no cover - a handoff is only asked for after a turn has run
            raise IllegalTransition(LOOP_MACHINE_NAME, self._machine.state, self._machine.state)

        async def collect() -> str:
            self._publish(
                ModelRequestStarted(
                    turn_id=turn_id,
                    step=step,
                    model=self._header.model,
                    message_count=len(messages),
                    tool_count=len(self._tools),
                    purpose=_HANDOFF,
                )
            )
            started = self._clock.monotonic()
            first_token: float | None = None
            pieces: list[str] = []
            usage: Usage | None = None
            timings: Timings | None = None
            finish_text = "error"
            unsent = False
            try:
                async with aclosing(
                    self._provider.stream(messages, self._tools, settings=settings)
                ) as stream:
                    async for item in stream:
                        if first_token is None and not isinstance(item, UsageReport | Finish):
                            first_token = self._clock.monotonic()
                        if isinstance(item, TextDelta):
                            pieces.append(item.text)
                        elif isinstance(item, UsageReport):
                            usage, timings = item.usage, item.timings
                        elif isinstance(item, Finish):
                            finish_text = item.reason.value
            except ProviderUnavailable as exc:
                unsent = not exc.sent and not pieces
                raise
            except asyncio.CancelledError:
                finish_text = "cancelled"
                raise
            finally:
                text = "".join(pieces)
                content = (TextPart(text=text),) if text else ()
                if turn is not None and not unsent:
                    self._account(turn, messages, content, usage)
                self._publish(
                    ModelResponseComplete(
                        turn_id=turn_id,
                        step=step,
                        finish_reason=finish_text,
                        content=content,
                        usage=usage if usage is not None else Usage(),
                        timings=self._timings(started, first_token, timings),
                        purpose=_HANDOFF,
                    )
                )
            return "".join(pieces)

        return await run_with_deadline(self._clock, collect(), HANDOFF_TIMEOUT_S)

    def _deliver_injected(self, turn: _Turn) -> None:
        while self._injected:
            text = self._injected.popleft()
            self._append(UserMessage.from_text(text))
            self._publish(SteeringDelivered(mode="inject", turn_id=turn.turn_id, text=text))

    def _publish(self, event: Event) -> None:
        self._bus.publish(event)

    def _publish_error(self, code: str, exc: Exception) -> None:
        self._publish(ErrorEvent(code=code, message=str(exc), error_type=type(exc).__name__))


def _ms(seconds: float) -> int:
    return max(0, round(seconds * _MS_PER_S))


def _interrupt_pending(turn: _Turn) -> bool:
    """Whether an interrupt was requested for ``turn``.

    A function, so that a type checker does not assume the answer still holds
    after an ``await``: ``Agent.interrupt`` sets the latch from another task.
    """
    return turn.interrupt is not None


def _compaction_failed(turn: _Turn) -> None:
    """Count a failed compaction of ``turn`` and move its retry machine on."""
    turn.compaction_failures += 1
    state = turn.compaction.state
    if turn.compaction_failures >= _MAX_COMPACTION_FAILURES:
        if state is not TurnCompaction.HELD_BACK:
            turn.compaction.transition(TurnCompaction.HELD_BACK, reason="too many failures")
    elif state is TurnCompaction.CLEAR:
        turn.compaction.transition(TurnCompaction.FAILING, reason="compaction failed")


def _compaction_succeeded(turn: _Turn) -> None:
    """Reset the failure count of ``turn``: its retry machine is ``CLEAR`` again."""
    turn.compaction_failures = 0
    if turn.compaction.state is not TurnCompaction.CLEAR:
        turn.compaction.transition(TurnCompaction.CLEAR, reason="compacted")


def _overrun_message(overrun: ReasoningOverrun, effort: ThinkingEffort | None) -> str:
    """The ``engine.reasoning_budget`` warning text."""
    what = {
        "tokens": f"reasoned for more than {overrun.tokens} tokens",
        "seconds": f"reasoned for {overrun.seconds:.0f} s without acting",
        "repetition": "kept repeating itself while reasoning",
        "degenerate": "kept going round in circles while reasoning",
    }[overrun.kind]
    then = (
        "nothing lower to retry with; nudging the model"
        if effort is None
        else f"asking again with thinking {effort.value}"
    )
    return f"the response {what} and was stopped; {then}"


def _hook_stopped(outcomes: Sequence[CallOutcome]) -> _End | None:
    """Return the end of the turn if a tool hook answered ``continue: false``."""
    reason = next((outcome.hook_stop for outcome in outcomes if outcome.hook_stop), None)
    return None if reason is None else _End("hook_stopped", LoopState.INTERRUPTED, reason)


def _interrupted(when: str) -> _End:
    return _End("interrupted", LoopState.INTERRUPTED, f"interrupted {when}")


def _prose(message: AssistantMessage) -> tuple[AssistantContentPart, ...]:
    """The parts of ``message`` without its tool calls."""
    return tuple(part for part in message.content if not isinstance(part, ToolCallPart))


def _is_refusal(exc: ProviderError) -> bool:
    """Whether a failed constrained request was refused for being constrained.

    A bad-request status (or none at all: an error reported inside the stream)
    means the server does not take the request; anything else (credentials, a
    server fault) has nothing to do with the constraint.
    """
    return exc.status_code is None or exc.status_code in _REFUSAL_STATUS


def _constrained_mode(
    config: EngineConfig, profile: ModelProfile | None
) -> Literal["off", "response_format"]:
    """Return how malformed-call retries are constrained: ``response_format`` or ``off``.

    The engine setting wins when it is explicit; ``auto`` follows the profile.
    Only JSON Schema output is used: a profile that offers a grammar alone gets
    no constrained retry (the engine does not write GBNF).
    """
    if config.constrained_retry != "auto":
        return config.constrained_retry
    if profile is not None and profile.constrained_output == "json_schema":
        return "response_format"
    return "off"


def _call_schema(tool_name: str, tools: Sequence[ToolSpec]) -> dict[str, Any]:
    """Build the ``response_format`` that makes the next response one valid tool call.

    The answer is the JSON object ``{"name": ..., "arguments": {...}}``, which the
    provider's leaked-call parser reads as a tool call. For a known tool the
    schema allows exactly that tool; otherwise any of the session's tools.
    """
    chosen = [spec for spec in tools if spec.name == tool_name] or list(tools)
    variants = [
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": [spec.name]},
                "arguments": spec.parameters,
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        for spec in chosen
    ]
    schema = variants[0] if len(variants) == 1 else {"anyOf": variants}
    return {
        "type": "json_schema",
        "json_schema": {"name": "tool_call", "strict": True, "schema": schema},
    }
