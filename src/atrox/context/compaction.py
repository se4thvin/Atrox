"""Tier 2: compaction, and the object that runs the context tiers of a session.

:class:`ContextManager` is what the composition root builds once per session and
gives to the engine (through ``atrox.engine.ContextHooks``). It decides when old
tool results are masked (tier 1, :mod:`atrox.context.masking`), when the history
is compacted, and it watches the server's prompt cache
(:mod:`atrox.context.cache`).

Compaction (``docs/DESIGN.md`` section 6) is an explicit state machine::

    idle ──► summarising ──► rebuilding ──► done
                  │               │           │
                  └──► failed ◄───┘           │
                         │                    │
                         └──► summarising ◄───┘      (the next compaction)

* **summarising**: the pre-compaction hook runs (memory writes ``progress.md``
  there), then the model is asked for a handoff summary. The request is the
  history as it is with the instruction *appended*, same system prompt and same
  tools, so the server reuses its cached prompt and only reads the instruction.
  Thinking is off for this one request. If the history already opens with a
  summary, the model is asked to update it. The answer is validated
  (:func:`atrox.context.summary.parse_summary`); one that lost only its last,
  optional sections (typically cut at the output limit) is repaired and a
  ``context.summary_repaired`` warning says what was filled in.
* **rebuilding**: the new history is put together
  (:func:`atrox.context.rebuild.rebuild_history`): original task, later user
  messages, summary, harness-tracked facts, the most recent turns.
* **done** / **failed**: the result is returned, or :class:`CompactionError` (or
  the provider's error) is raised and the history stays as it was.

When the request itself does not fit (the trigger was the server's "context
length exceeded", the summary request is refused for that reason, or its
calibrated size with the prompt margin and its output limit is over the window,
:meth:`atrox.context.budget.ContextBudget.fits`), the model is shown a reduced
history instead: old tool results masked and, if that
is not enough, the oldest turns left out. That costs a full prompt read, which
cannot be avoided at that point.

**Failures.** After ``max_consecutive_failures`` failed compactions in a row
(two), the manager publishes an ``error`` event with code
:data:`COMPACTION_STOPPED` and :meth:`ContextManager.compaction_due` answers
"no" from then on: a model that cannot write a valid summary would otherwise
spend a minute on every step trying. A compaction asked for because the context
is really full (trigger ``"context_exceeded"``) is still attempted, as the
alternative is a dead session; a success resets the count. Whether compaction on
the threshold is still tried is the ``compaction_gate`` state machine::

    open ──► stopped    (the max_consecutive_failures-th failure in a row)
      ▲         │
      └─────────┘       (a compaction that succeeds)

It publishes no ``state.changed`` events: the move to ``stopped`` is announced by
the ``context.compaction_stopped`` error, and the count is in every
``compaction.failed`` event (``docs/ARCHITECTURE.md`` section 3). The harness never
sends a request that is over the limit and lets the server truncate it: the
engine ends the turn with ``context_overflow`` instead.

**Progress.** While a compaction runs the manager publishes
``context.compaction_progress``: once per phase (``preparing`` while the hook
runs, ``summarising``, ``rebuilding``) and, while the model writes the summary,
again for about every hundred tokens of it. The summary request is the
manager's own model call and is not a ``model.*`` request of the turn.

**Masking stays rare.** Every masking is a full prompt re-read on a local
server, so besides the threshold and the minimum gain there is a minimum
distance: no masking within ``mask_min_interval_requests`` model requests of
the last masking or compaction. The distance is counted from the session's events; a resumed
session starts with none, so its first masking is only held back by the gain. It is a
count-down of the requests still to wait, not a phase: masking may happen at zero.

**Events.** The manager reads the session's bus instead of being called for
every event: ``tool.completed`` (exit codes and spill paths for the mask
stubs), ``context.budget_updated`` and ``model.response_complete`` (estimated
against reported prompt size, and cached tokens; only of the turn's own
requests, purpose ``"turn"``: a handoff request is a prompt of another shape).
It reads them when the
engine calls it, at the safe point before a model request, and in
:meth:`ContextManager.poll`; it never runs a task of its own.
"""

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Final, Literal, Protocol

from atrox.context.budget import ContextBudget, UsageCalibration
from atrox.context.cache import CacheMonitor
from atrox.context.estimate import TokenEstimator
from atrox.context.facts import FactRules, HarnessFacts, extract_facts
from atrox.context.masking import (
    MaskOutcome,
    MaskPolicy,
    ToolOutputLedger,
    mask_tool_results,
)
from atrox.context.rebuild import Rebuilt, opening, rebuild_history, tail_start
from atrox.context.summary import parse_summary, summary_instruction
from atrox.core import (
    SYSTEM_NOTE_PREFIX,
    Clock,
    CompactionError,
    ContextConfig,
    ContextLengthExceeded,
    Message,
    StateMachine,
    SystemMessage,
    TextPart,
    ToolSpec,
    UserMessage,
)
from atrox.events import (
    CompactionCompleted,
    CompactionProgress,
    ContextBudgetUpdated,
    ContextMaskApplied,
    ErrorEvent,
    Event,
    EventBus,
    ModelResponseComplete,
    Subscription,
    SubscriptionState,
    ToolCallCompleted,
    WarningEvent,
)
from atrox.providers import (
    Finish,
    FinishReason,
    Provider,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    estimate_text_tokens,
)

__all__ = [
    "COMPACTION_GATE_MACHINE_NAME",
    "COMPACTION_GATE_TRANSITIONS",
    "COMPACTION_MACHINE_NAME",
    "COMPACTION_STOPPED",
    "COMPACTION_TRANSITIONS",
    "SUMMARY_REPAIRED",
    "CompactionGate",
    "CompactionJob",
    "CompactionOutcome",
    "CompactionSettings",
    "CompactionState",
    "ContextManager",
    "PreCompactionHook",
    "PreCompactionInfo",
    "new_compaction_gate",
    "new_compaction_machine",
]

COMPACTION_MACHINE_NAME: Final[str] = "compaction"
"""``machine`` of the ``state.changed`` events of the compaction state machine."""

COMPACTION_STOPPED: Final[str] = "context.compaction_stopped"
"""Error code: compaction failed too often in a row and is no longer attempted."""

HOOK_FAILED: Final[str] = "context.pre_compaction_hook_failed"
SUMMARY_REPAIRED: Final[str] = "context.summary_repaired"
EVENTS_MISSED: Final[str] = "context.events_missed"

# Requests that ended without a usable usage report.
_NO_USAGE: Final[frozenset[str]] = frozenset({"error", "cancelled"})
# Responses the engine stopped itself: their usage is its own estimate, which says
# nothing about the server's counts.
_ESTIMATED_USAGE: Final[frozenset[str]] = frozenset({"reasoning_budget", "repetition"})
# A reduced summary input aims at half the history budget: when the server has
# just refused the prompt, the estimates that said it would fit were wrong.
_REDUCED_DIVISOR: Final[int] = 2
# The `purpose` of the turn's own model requests (`model.response_complete`).
_TURN_PURPOSE: Final[str] = "turn"
# A progress event while the summary is written, every time it has grown by this.
_PROGRESS_STEP_TOKENS: Final[int] = 100
# The share of its cap a summary is expected to use, for "would compacting make the
# history smaller at all?" asked before the model is (a full cap would refuse
# histories a shorter summary still shrinks; the rebuild checks the real size).
_EXPECTED_SUMMARY_SHARE: Final[tuple[int, int]] = (1, 2)
# Room for the last words of a summary that is exactly at the cap.
_OUTPUT_MARGIN: Final[tuple[int, int]] = (5, 4)


class CompactionState(Enum):
    """Where a compaction is."""

    IDLE = "idle"
    SUMMARISING = "summarising"
    REBUILDING = "rebuilding"
    DONE = "done"
    FAILED = "failed"


COMPACTION_TRANSITIONS: Final[Mapping[CompactionState, frozenset[CompactionState]]] = {
    CompactionState.IDLE: frozenset({CompactionState.SUMMARISING}),
    CompactionState.SUMMARISING: frozenset({CompactionState.REBUILDING, CompactionState.FAILED}),
    CompactionState.REBUILDING: frozenset({CompactionState.DONE, CompactionState.FAILED}),
    CompactionState.DONE: frozenset({CompactionState.SUMMARISING}),
    CompactionState.FAILED: frozenset({CompactionState.SUMMARISING}),
}
"""The legal moves. ``done`` and ``failed`` are where a compaction rests; the next
one starts from either."""


def new_compaction_machine() -> StateMachine[CompactionState]:
    """Return a compaction state machine in ``idle``."""
    return StateMachine(CompactionState.IDLE, COMPACTION_TRANSITIONS, name=COMPACTION_MACHINE_NAME)


COMPACTION_GATE_MACHINE_NAME: Final[str] = "compaction_gate"
"""Name of the machine that says whether compaction on the threshold is still tried."""


class CompactionGate(Enum):
    """Whether the manager still compacts when the history reaches the threshold."""

    OPEN = "open"
    STOPPED = "stopped"


COMPACTION_GATE_TRANSITIONS: Final[Mapping[CompactionGate, frozenset[CompactionGate]]] = {
    CompactionGate.OPEN: frozenset({CompactionGate.STOPPED}),
    CompactionGate.STOPPED: frozenset({CompactionGate.OPEN}),
}
"""``open`` until ``max_consecutive_failures`` compactions in a row failed; a
compaction that succeeds (asked for because the context was full) opens it again."""


def new_compaction_gate(*, stopped: bool = False) -> StateMachine[CompactionGate]:
    """Return a compaction gate, ``open`` unless ``stopped``."""
    return StateMachine(
        CompactionGate.STOPPED if stopped else CompactionGate.OPEN,
        COMPACTION_GATE_TRANSITIONS,
        name=COMPACTION_GATE_MACHINE_NAME,
    )


@dataclass(frozen=True, slots=True)
class PreCompactionInfo:
    """What a pre-compaction hook is told.

    Attributes:
        trigger: Why the history is compacted.
        history: The history about to be compacted, oldest first.
        history_tokens: Its estimated size.
        compaction_number: 1 for the session's first compaction, and so on.
    """

    trigger: str
    history: tuple[Message, ...]
    history_tokens: int
    compaction_number: int


class PreCompactionHook(Protocol):
    """Called before a compaction, while the whole history still exists.

    The memory layer uses it to bring ``.agent/progress.md`` up to date. The hook
    may not change the history. It is awaited with a time limit
    (``CompactionSettings.hook_timeout_s``); if it raises or takes too long, a
    ``warning`` event is published and the compaction goes on.
    """

    async def before_compaction(self, info: PreCompactionInfo) -> None:
        """Do what must happen before the old messages are gone."""
        ...


@dataclass(frozen=True, slots=True)
class CompactionSettings:
    """Tuning of masking and compaction that is not part of the configuration.

    Attributes:
        thinking: Thinking effort of the summary request. Off by default: the
            summary is a transcription task and every reasoning token is decode
            time. ``None`` leaves the model's default.
        note_prefix: How the harness's own notes to the model start
            (``atrox.core.SYSTEM_NOTE_PREFIX``). The summary request starts with it,
            and user messages starting with it are not carried over as "what
            the user said".
        max_consecutive_failures: Failed compactions in a row after which no
            more are attempted on the threshold; ``0`` never compacts on the
            threshold.
        drop_reasoning: Whether unsigned reasoning is dropped from the turns
            that are kept.
        keep_recent_errors: The most recent error results masking leaves alone.
        hook_timeout_s: Longest the pre-compaction hook may take.
        facts: Which tool calls the harness facts are read from.
    """

    thinking: ThinkingEffort | None = ThinkingEffort.OFF
    note_prefix: str = SYSTEM_NOTE_PREFIX
    max_consecutive_failures: int = 2
    drop_reasoning: bool = True
    keep_recent_errors: int = 3
    hook_timeout_s: float = 60.0
    facts: FactRules = field(default_factory=FactRules)

    def __post_init__(self) -> None:
        """Refuse a negative failure limit."""
        if self.max_consecutive_failures < 0:
            raise ValueError("max_consecutive_failures must not be negative")


@dataclass(frozen=True, slots=True)
class CompactionJob:
    """One request to compact a history.

    Attributes:
        trigger: ``"threshold"`` (the history reached the compaction
            threshold), ``"context_exceeded"`` (the server refused a request as
            too long) or ``"manual"``.
        system: The system message of the frozen prompt prefix.
        tools: The tool specs of the frozen prompt prefix, in their order.
        history: The history to compact, oldest first, without the system message.
        history_budget_tokens: Tokens the history may use.
    """

    trigger: Literal["threshold", "context_exceeded", "manual"]
    system: SystemMessage
    tools: tuple[ToolSpec, ...]
    history: tuple[Message, ...]
    history_budget_tokens: int


@dataclass(frozen=True, slots=True)
class CompactionOutcome:
    """A finished compaction.

    Attributes:
        messages: The complete new history, oldest first.
        summary: The handoff summary inside it.
        summary_tokens: Its estimated size.
        tokens_before: Estimated size of the old history.
        tokens_after: Estimated size of ``messages``.
        compaction_number: How many compactions the session has now been through.
        removed_messages: Messages of the old history that are gone.
        facts: The harness-tracked facts written into the handoff.
    """

    messages: tuple[Message, ...]
    summary: str
    summary_tokens: int
    tokens_before: int
    tokens_after: int
    compaction_number: int
    removed_messages: int
    facts: HarnessFacts


class ContextManager:
    """Runs masking, compaction and cache metrics for one session."""

    def __init__(  # noqa: PLR0913 - the session's collaborators, each a keyword
        self,
        provider: Provider,
        bus: EventBus,
        clock: Clock,
        config: ContextConfig | None = None,
        *,
        settings: CompactionSettings | None = None,
        hook: PreCompactionHook | None = None,
        estimate: TokenEstimator = estimate_text_tokens,
    ) -> None:
        """Create the manager and subscribe it to the session's events.

        Args:
            provider: The model client; asked for the summaries and for token
                estimates of history messages.
            bus: The session's event bus.
            clock: Time source for the hook's time limit.
            config: The context configuration; the defaults if ``None``.
            settings: Tuning; the defaults if ``None``.
            hook: Called before every compaction; ``None`` for no hook.
            estimate: Token estimate for plain text (summary, user messages).
        """
        self._provider: Final[Provider] = provider
        self._bus: Final[EventBus] = bus
        self._clock: Final[Clock] = clock
        self._config: Final[ContextConfig] = config if config is not None else ContextConfig()
        self._settings: Final[CompactionSettings] = (
            settings if settings is not None else CompactionSettings()
        )
        self._hook: Final[PreCompactionHook | None] = hook
        self._estimate: Final[TokenEstimator] = estimate
        self._policy: Final[MaskPolicy] = MaskPolicy(
            keep_recent=self._config.mask_keep_recent,
            keep_recent_errors=self._settings.keep_recent_errors,
            shell_tools=self._settings.facts.shell_tools,
            read_tools=self._settings.facts.read_tools,
        )
        self._machine: Final[StateMachine[CompactionState]] = new_compaction_machine()
        self._machine.subscribe(bus.state_observer(COMPACTION_MACHINE_NAME))
        self._ledger: Final[ToolOutputLedger] = ToolOutputLedger()
        self._calibration: Final[UsageCalibration] = UsageCalibration()
        self._cache: Final[CacheMonitor] = CacheMonitor()
        self._subscription: Subscription = bus.subscribe(name="context")
        # The harness's estimate of the request in flight (from its budget
        # update), waiting for the server's count in the response.
        self._estimated_prompt: int | None = None
        # Failed compactions in a row (data: it is in the events); whether
        # compaction on the threshold is still tried is the gate.
        self._failures = 0
        self._gate: Final[StateMachine[CompactionGate]] = new_compaction_gate(
            stopped=self._settings.max_consecutive_failures == 0
        )
        # Model requests still to wait before the next masking: set when the
        # history is rewritten (masked or compacted), counted down by each response.
        self._mask_cooldown = 0

    # --- what others may look at ------------------------------------------------------

    @property
    def state(self) -> CompactionState:
        """Where the compaction state machine is."""
        return self._machine.state

    @property
    def machine(self) -> StateMachine[CompactionState]:
        """The compaction state machine (for observers and transition tests)."""
        return self._machine

    @property
    def cache(self) -> CacheMonitor:
        """The prompt-cache figures of the session."""
        return self._cache

    @property
    def calibration(self) -> UsageCalibration:
        """The estimated-to-reported token ratio in use."""
        return self._calibration

    @property
    def ledger(self) -> ToolOutputLedger:
        """Exit codes and spill paths of the tool outputs seen so far."""
        return self._ledger

    @property
    def gate(self) -> StateMachine[CompactionGate]:
        """The compaction gate (for transition tests)."""
        return self._gate

    @property
    def consecutive_failures(self) -> int:
        """Failed compactions in a row."""
        return self._failures

    @property
    def stopped(self) -> bool:
        """Whether compaction on the threshold was given up after repeated failures."""
        return self._gate.state is CompactionGate.STOPPED

    def budget(self, history_budget_tokens: int) -> ContextBudget:
        """Return the context budget for a history budget of this size."""
        return ContextBudget.for_history(self._config, history_budget_tokens)

    def used_tokens(self, history_tokens: int) -> int:
        """Return a history estimate scaled by what the server last reported."""
        return self._calibration.adjust(history_tokens)

    def close(self) -> None:
        """Stop reading the session's events. Idempotent."""
        self._subscription.close()

    # --- events -----------------------------------------------------------------------

    def poll(self) -> None:
        """Take in the events published since the last call.

        Called by the manager itself whenever the engine asks it something; call
        it after a turn as well if cache warnings for the turn's last request
        should not wait for the next turn.
        """
        subscription = self._subscription
        for envelope in subscription.drain():
            self._take(envelope.event)
        if subscription.state is SubscriptionState.OVERFLOWED:
            # Only possible if nothing asked the manager anything for thousands of
            # events. What was missed only makes stubs and warnings less exact.
            subscription.close()
            self._subscription = self._bus.subscribe(name="context")
            self._bus.publish(
                WarningEvent(
                    code=EVENTS_MISSED,
                    message="the context manager fell behind the event stream; some "
                    "tool-output facts and cache figures were missed",
                )
            )

    def _take(self, event: Event) -> None:
        if isinstance(event, ToolCallCompleted):
            self._ledger.record(
                event.tool_call_id,
                event.content,
                exit_code=event.exit_code,
                spill_path=event.raw_output_path,
                pinned=event.pinned,
            )
        elif isinstance(event, ContextBudgetUpdated):
            self._estimated_prompt = event.prefix_tokens + event.history_tokens
        elif isinstance(event, ModelResponseComplete):
            self._response(event)
        elif isinstance(event, ContextMaskApplied | CompactionCompleted):
            self._cache.history_rewritten()
            self._mask_cooldown = self._config.mask_min_interval_requests

    def _response(self, event: ModelResponseComplete) -> None:
        if event.purpose != _TURN_PURPOSE:
            # A side request (the memory handoff) is a prompt of another shape: some
            # servers leave the tools out when it asks for no tool call. Measured
            # against the turn's requests it would look like a truncation (a false
            # ``prompt_shrank``, issue #118) and skew the calibration.
            return
        estimated, self._estimated_prompt = self._estimated_prompt, None
        self._mask_cooldown = max(0, self._mask_cooldown - 1)
        usage = event.usage
        if usage.input_tokens is None and event.finish_reason in _NO_USAGE:
            return
        if event.finish_reason in _ESTIMATED_USAGE:
            return
        if estimated is not None:
            self._calibration.observe(estimated, usage.input_tokens)
        finding = self._cache.observe(usage.input_tokens, usage.cached_input_tokens)
        if finding is not None:
            self._bus.publish(
                WarningEvent(code=finding.code, message=finding.message, details=finding.details())
            )

    # --- tier 1 -----------------------------------------------------------------------

    def _count(self, messages: Sequence[Message]) -> int:
        return self._provider.count_tokens(messages, ())

    def mask(
        self, history: Sequence[Message], history_tokens: int, history_budget_tokens: int
    ) -> MaskOutcome | None:
        """Mask old tool results if the history is big enough and it pays off.

        Args:
            history: The history, oldest first.
            history_tokens: Its estimated size.
            history_budget_tokens: Tokens the history may use.

        Returns:
            The masked history, or ``None`` if the mask threshold is not reached,
            the last masking or compaction was fewer than
            ``mask_min_interval_requests`` model requests ago, or masking would
            free less than the minimum (the larger of the scaled ``mask_min_freed_tokens`` and
            ``mask_min_freed_fraction`` of the budget). Applying it is the
            caller's job (the engine replaces its history and publishes
            ``context.mask_applied``).
        """
        self.poll()
        budget = self.budget(history_budget_tokens)
        if not budget.mask_due(self.used_tokens(history_tokens)):
            return None
        if self._mask_cooldown > 0:
            return None
        policy = replace(self._policy, keep_recent_tokens=budget.keep_recent_tokens)
        outcome = mask_tool_results(history, count=self._count, policy=policy, ledger=self._ledger)
        if outcome.masked_results == 0:
            return None
        if self.used_tokens(outcome.freed_tokens) < budget.mask_min_freed:
            return None
        return outcome

    # --- tier 2 -----------------------------------------------------------------------

    def compaction_due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        """Say whether the history has reached the compaction threshold.

        Always ``False`` once compaction was given up (:attr:`stopped`).
        """
        self.poll()
        if self.stopped:
            return False
        return self.budget(history_budget_tokens).compaction_due(self.used_tokens(history_tokens))

    async def compact(self, job: CompactionJob) -> CompactionOutcome:
        """Compact the history of ``job``.

        Cancellation-safe: a cancelled compaction leaves the machine in
        ``failed`` and does not count as a failure.

        Returns:
            The new history and what is in it.

        Raises:
            CompactionError: No valid summary could be obtained, or the rebuilt
                history would not be small enough. The history is unchanged.
            ProviderError: The summary request failed (server unreachable, ...).
        """
        self.poll()
        self._machine.transition(CompactionState.SUMMARISING, reason=job.trigger)
        try:
            outcome = await self._run(job)
        except asyncio.CancelledError:
            self._machine.transition(CompactionState.FAILED, reason="cancelled")
            raise
        except Exception as exc:
            self._machine.transition(CompactionState.FAILED, reason=type(exc).__name__)
            self._count_failure(exc)
            raise
        self._machine.transition(CompactionState.DONE)
        self._failures = 0
        if self.stopped and self._settings.max_consecutive_failures > 0:
            self._gate.transition(CompactionGate.OPEN, reason="a compaction succeeded")
        return outcome

    def _count_failure(self, exc: Exception) -> None:
        self._failures += 1
        if not self.stopped and self._failures >= self._settings.max_consecutive_failures:
            self._gate.transition(CompactionGate.STOPPED, reason=type(exc).__name__)
            self._bus.publish(
                ErrorEvent(
                    code=COMPACTION_STOPPED,
                    message=f"compaction failed {self._failures} times in a row (last: {exc}); "
                    "it will only be tried again when the context is full",
                    error_type=type(exc).__name__,
                    details={"consecutive_failures": self._failures},
                )
            )

    async def _run(self, job: CompactionJob) -> CompactionOutcome:
        budget = self.budget(job.history_budget_tokens)
        before = self._count(job.history)
        _, previous, _ = opening(job.history)
        # Checked before the model is asked: a summary would be wasted.
        refusal = self._refusal(job.history, budget)
        if refusal is not None:
            raise CompactionError(refusal)
        number = (previous.number if previous is not None else 0) + 1
        if self._hook is not None:
            self._progress("preparing")
            await self._run_hook(PreCompactionInfo(job.trigger, job.history, before, number))
        summary = await self._summarise(
            job, budget, previous=previous.summary if previous is not None else None
        )
        self._machine.transition(CompactionState.REBUILDING)
        self._progress("rebuilding", self._estimate(summary))
        earlier = previous.facts if previous is not None else HarnessFacts()
        rules = self._settings.facts
        facts = earlier.merged(extract_facts(job.history, rules=rules, ledger=self._ledger), rules)
        rebuilt = self._rebuild(job, budget, summary, facts, before)
        return CompactionOutcome(
            messages=rebuilt.messages,
            summary=summary,
            summary_tokens=self._estimate(summary),
            tokens_before=before,
            tokens_after=self._count(rebuilt.messages),
            compaction_number=rebuilt.handoff.number,
            removed_messages=rebuilt.removed_messages,
            facts=facts,
        )

    def _progress(
        self,
        phase: Literal["preparing", "summarising", "rebuilding"],
        summary_tokens: int = 0,
        detail: str | None = None,
    ) -> None:
        self._bus.publish(
            CompactionProgress(phase=phase, summary_tokens=summary_tokens, detail=detail)
        )

    async def _run_hook(self, info: PreCompactionInfo) -> None:
        hook = self._hook
        if hook is None:
            return
        work = asyncio.ensure_future(hook.before_compaction(info))
        timer = asyncio.ensure_future(self._clock.sleep(self._settings.hook_timeout_s))
        problem: str | None = None
        try:
            await asyncio.wait({work, timer}, return_when=asyncio.FIRST_COMPLETED)
            if not work.done():
                problem = f"it did not finish within {self._settings.hook_timeout_s:g} s"
            elif not work.cancelled() and (error := work.exception()) is not None:
                problem = f"{type(error).__name__}: {error}"
        finally:
            work.cancel()
            timer.cancel()
        if problem is not None:
            self._bus.publish(
                WarningEvent(
                    code=HOOK_FAILED,
                    message=f"the pre-compaction hook failed ({problem}); compacting anyway",
                )
            )

    async def _summarise(
        self, job: CompactionJob, budget: ContextBudget, *, previous: str | None
    ) -> str:
        """Ask the model for the summary and return it validated (and repaired)."""
        instruction = summary_instruction(
            update=previous is not None,
            max_tokens=budget.summary_tokens,
            note_prefix=self._settings.note_prefix,
        )
        # The whole history first (the cached prompt is reused), a reduced one if
        # that does not fit. After a server-side overflow the whole one is known
        # not to fit, and so is one whose calibrated size is over the window.
        inputs: list[tuple[Message, ...]] = []
        if job.trigger != "context_exceeded":
            whole_request = _with_instruction(job.history, instruction)
            if self._fits(budget, whole_request):
                inputs.append(whole_request)
        overflow: ContextLengthExceeded | None = None
        for attempt in range(2):
            whole = attempt < len(inputs)
            request = (
                inputs[attempt]
                if whole
                else _with_instruction(self._reduced(job, budget), instruction)
            )
            self._progress("summarising", detail=None if whole else "reduced history")
            if not whole and not self._fits(budget, request):
                overflow = ContextLengthExceeded(
                    "the reduced summary request is still over the window; it was not sent"
                )
                break
            try:
                text, cut_off = await self._ask(job, request, budget)
            except ContextLengthExceeded as exc:
                overflow = exc
                if attempt >= len(inputs):
                    break
                continue
            summary = parse_summary(
                text,
                max_tokens=budget.summary_tokens,
                estimate_tokens=self._estimate,
                previous=previous,
                cut_off=cut_off,
            )
            if summary.repaired or summary.cut_off:
                self._report_repair(summary.repaired, cut_off=summary.cut_off)
            return summary.text
        raise CompactionError(
            "the history does not fit the context window even with old tool results "
            f"masked and the oldest turns left out ({overflow})"
        )

    def _fits(self, budget: ContextBudget, request: Sequence[Message]) -> bool:
        """Whether a summary request of this history may be sent (calibrated, with margin)."""
        numerator, denominator = _OUTPUT_MARGIN
        prompt = self.used_tokens(budget.prefix_tokens + self._count(request))
        return budget.fits(prompt, budget.summary_tokens * numerator // denominator)

    def _report_repair(self, repaired: tuple[str, ...], *, cut_off: bool) -> None:
        what = (
            f"filled in the missing section{'s' if len(repaired) > 1 else ''} "
            + ", ".join(repaired)
            if repaired
            else "marked its last section as cut off"
        )
        self._bus.publish(
            WarningEvent(
                code=SUMMARY_REPAIRED,
                message=(
                    "the handoff summary "
                    + ("ended at the output limit" if cut_off else "was incomplete")
                    + f"; the harness {what}"
                ),
                details={"repaired_sections": list(repaired), "cut_off": cut_off},
            )
        )

    def _reduced(self, job: CompactionJob, budget: ContextBudget) -> tuple[Message, ...]:
        """Return a history small enough to be summarised after an overflow."""
        masked = mask_tool_results(
            job.history, count=self._count, policy=self._policy, ledger=self._ledger
        ).messages
        limit = budget.history_tokens // _REDUCED_DIVISOR
        if self.used_tokens(self._count(masked)) <= limit:
            return masked
        reported, estimated = self._calibration.ratio
        room = limit * estimated // reported
        head = masked[:1] if masked and isinstance(masked[0], UserMessage) else ()
        body = masked[len(head) :]
        start = tail_start(body, room - self._count(head), self._count)
        return masked if start is None else (*head, *body[start:])

    async def _ask(
        self, job: CompactionJob, history: Sequence[Message], budget: ContextBudget
    ) -> tuple[str, bool]:
        """Send the summary request; return the text and whether it hit the output limit."""
        numerator, denominator = _OUTPUT_MARGIN
        settings = StreamSettings(
            max_output_tokens=budget.summary_tokens * numerator // denominator,
            thinking=self._settings.thinking,
        )
        pieces: list[str] = []
        calls = 0
        cut_off = False
        size = reported = 0
        # The tools are sent as always: leaving them out would change the start of
        # the prompt and throw the server's cache away.
        stream = self._provider.stream((job.system, *history), job.tools, settings=settings)
        async with aclosing(stream):
            async for item in stream:
                if isinstance(item, TextDelta):
                    pieces.append(item.text)
                    # Estimated on the whole text: fragment by fragment, every
                    # estimate would be rounded up and the figure run ahead.
                    size = self._estimate("".join(pieces))
                    if size - reported >= _PROGRESS_STEP_TOKENS:
                        reported = size
                        self._progress("summarising", size)
                elif isinstance(item, ToolCallComplete):
                    calls += 1
                elif isinstance(item, Finish):
                    cut_off = item.reason is FinishReason.LENGTH
        text = "".join(pieces)
        if not text.strip():
            raise CompactionError(
                "the model called a tool instead of writing the summary"
                if calls
                else "the model wrote no summary"
            )
        return text, cut_off

    def _rebuild(
        self,
        job: CompactionJob,
        budget: ContextBudget,
        summary: str,
        facts: HarnessFacts,
        before: int,
    ) -> Rebuilt:
        """Build the new history with real headroom, or fail.

        A history rebuilt just under the compaction threshold would be compacted
        again a few steps later, and again, each time at the price of a summary
        and a full prompt read, and each time "successfully", so that nothing
        would ever stop it. The rebuilt history therefore has to fit
        ``compact_target`` (half the history budget by default).

        Too little is as bad: a history rebuilt to the task, the summary and a
        few turns makes the model read its working set again. So the first try
        keeps as many recent turns as bring the history to ``rebuild_target``
        (``keep_recent_tokens`` at the least). If a try does not fit, the kept
        turns are shortened (to ``keep_recent_tokens``, half of it, then only
        the latest turn), then the later user messages (half their budget). If
        that is still too much, the compaction fails and counts towards the stop.
        """
        limit = budget.compact_target
        after = before
        for keep_recent, user_messages in (
            (self._fill_tokens(job, budget, summary, facts), budget.user_messages_tokens),
            (budget.keep_recent_tokens, budget.user_messages_tokens),
            (budget.keep_recent_tokens // 2, budget.user_messages_tokens),
            (0, budget.user_messages_tokens),
            (0, budget.user_messages_tokens // 2),
        ):
            rebuilt = rebuild_history(
                job.history,
                summary=summary,
                facts=facts,
                keep_recent_tokens=keep_recent,
                user_messages_tokens=user_messages,
                count=self._count,
                estimate=self._estimate,
                note_prefix=self._settings.note_prefix,
                drop_reasoning=self._settings.drop_reasoning,
            )
            after = self._count(rebuilt.messages)
            if after < before and self.used_tokens(after) <= limit:
                return rebuilt
        if after >= before:
            raise CompactionError(
                f"compacting would not make the history smaller ({before} tokens before, "
                f"{after} after)"
            )
        raise CompactionError(_too_big(self.used_tokens(after), limit))

    def _fill_tokens(
        self, job: CompactionJob, budget: ContextBudget, summary: str, facts: HarnessFacts
    ) -> int:
        """Tokens of recent turns that bring the rebuilt history to ``rebuild_target``.

        The target is a calibrated size, the turns are counted by estimate, so
        the room is scaled back by the calibration ratio. Never less than
        ``keep_recent_tokens``.
        """
        bare = rebuild_history(
            job.history,
            summary=summary,
            facts=facts,
            keep_recent_tokens=0,
            user_messages_tokens=budget.user_messages_tokens,
            count=self._count,
            estimate=self._estimate,
            note_prefix=self._settings.note_prefix,
            drop_reasoning=self._settings.drop_reasoning,
        )
        reported, estimated = self._calibration.ratio
        room = budget.rebuild_target * estimated // reported - self._count(bare.messages[:1])
        return max(budget.keep_recent_tokens, room)

    def precheck(self, history: Sequence[Message], history_budget_tokens: int) -> str | None:
        """Say why compacting ``history`` cannot help, without asking the model anything.

        The checks :meth:`compact` makes before it asks for a summary, for a caller
        that would spend something else first (the engine asks the model for the
        memory handoff before a compaction, and a ``/compact`` should answer at
        once): no model turn to summarise, only the latest one, a smallest
        possible rebuild over the target, or one that would not be smaller than
        the history is now (a short history: the summary alone would be about as
        long).

        Returns:
            Why not, or ``None`` if a compaction may go ahead.
        """
        self.poll()
        return self._refusal(tuple(history), self.budget(history_budget_tokens))

    def _refusal(self, history: tuple[Message, ...], budget: ContextBudget) -> str | None:
        _, _, body = opening(history)
        newest = tail_start(body, 0, self._count)
        if newest is None:
            return "there is nothing to compact: no model turn in the history yet"
        if newest == 0:
            return "there is nothing to compact: the history holds only the latest model turn"
        return self._floor_refusal(history, budget, facts=HarnessFacts())

    def _floor_refusal(
        self, history: tuple[Message, ...], budget: ContextBudget, facts: HarnessFacts
    ) -> str | None:
        """Refuse if even the smallest possible rebuild is over the target or not smaller.

        The smallest rebuild is the task, the later user messages cut to half
        their budget, the latest turn, and a summary, for which its size cap is
        reserved. If that is too big (a very long task, a huge last turn), no
        summary can help, so the model is not asked for one. If the same
        rebuild with a summary of the expected size (half its cap) is not
        smaller than the history (a short conversation: issue #118), compacting
        would only make the history longer.
        """
        smallest = rebuild_history(
            history,
            summary="",
            facts=facts,
            keep_recent_tokens=0,
            user_messages_tokens=budget.user_messages_tokens // 2,
            count=self._count,
            estimate=self._estimate,
            note_prefix=self._settings.note_prefix,
            drop_reasoning=self._settings.drop_reasoning,
        )
        kept = self._count(smallest.messages)
        floor = self.used_tokens(kept + budget.summary_tokens)
        if floor > budget.compact_target:
            return _too_big(floor, budget.compact_target)
        numerator, denominator = _EXPECTED_SUMMARY_SHARE
        expected = budget.summary_tokens * numerator // denominator
        before = self._count(history)
        if kept + expected >= before:
            return (
                f"there is nothing to compact yet: the history is about {before} tokens, and "
                f"a compacted one would be about {kept + expected} (the task, the latest turn "
                f"and a summary of about {expected} tokens)"
            )
        return None


def _too_big(tokens: int, limit: int) -> str:
    return (
        f"what has to be kept (the task, the summary and the latest turn) is about "
        f"{tokens} tokens, over the target of {limit} for a compacted history; "
        "compacting would have to be repeated every few steps"
    )


def _with_instruction(history: Sequence[Message], instruction: str) -> tuple[Message, ...]:
    """Append the summary request to ``history`` without breaking role alternation.

    After a user message the request becomes one more text part of that message
    (its text so far is still the start of what is sent, so the cached prompt
    is reused); otherwise it is a user message of its own.
    """
    if history and isinstance(history[-1], UserMessage):
        last = history[-1]
        merged = UserMessage(content=(*last.content, TextPart(text="\n\n" + instruction)))
        return (*history[:-1], merged)
    return (*history, UserMessage.from_text(instruction))
