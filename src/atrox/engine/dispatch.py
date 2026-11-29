"""Tool dispatch: take the tool calls of one model response and get a result for each.

For every call the dispatcher walks the tool-call state machine
(``atrox.engine.states``) and publishes the matching ``tool.*`` events:

1. ``tool.requested``. A call the provider marked invalid, or one that names no
   registered tool, fails here: its result is the feedback for the model.
2. The :class:`~atrox.engine.approval.ApprovalGate` decides. If it wants a person,
   the loop moves to ``AWAITING_APPROVAL`` until the answer (or a timeout, which
   denies). A denied call's result tells the model why.
3. ``tool.started``, the tool runs under ``EngineConfig.tool_timeout_s``, and its
   output goes through the tier-0 output pipeline. ``tool.completed``.

Order: calls run one after another, each approved just before it runs, so a
decision can depend on what the earlier calls did. The one exception: when
``EngineConfig.parallel_read_only_tools`` is on and *every* call of the response
is valid and read-only, they are all approved first and then run at the same time.

Whatever happens once the dispatcher runs, **every call gets exactly one result**,
delivered to the ``deliver`` callback in call order: when it is cancelled, the
calls that did not finish get the text of the ``cancel_text`` callback (the loop
knows whether the user or the time cap stopped the turn); if the dispatcher
itself fails, they get an error text. A dispatcher that is cancelled before its
first step never runs at all, so the loop closes whatever is still open when the
turn ends (``Agent._close_open_calls``); between the two, the history is valid
(each tool call answered) on every path.

A ``state.changed`` event is not published per tool call: the ``tool.*`` events
carry the same information, with the call id.

Routed calls: a tool that is a :class:`CallRouter` (``call_tool``, which reaches the
deferred tools of ``atrox.extensions.toolsearch``) does not run itself. The
dispatcher asks it which tool and arguments the call stands for, and it is *that*
tool the approval gate is asked about and that runs, as if the model had called it
directly. The history keeps the call as the model made it; the ``tool.*`` events
carry both names (``name`` and ``routed_name``), and the output pipeline's verbatim
check, crash reports and the loop's malformed-call streaks go by the real one.

The engine is the trust boundary here, so it does not rely on a router behaving:

* a routed tool whose name is a registered tool's (``bash``, a loaded MCP tool), or
  that is itself a router, is refused before the gate is asked, so a rule written
  for a registered tool can never decide about something else of the same name;
* a routed call is checked again (``RoutedCall.stale``) after the verdict and
  immediately before it runs. Approval can take as long as a person takes; a tool
  that was removed, disabled or redefined in the meantime does not run;
* a router that raises fails that one call (``tool.router_failed``), not the turn.

Hooks (``atrox.engine.hooks``): with ``HookPoints``, ``PreToolUse`` runs before the
gate is asked, for the real tool and its arguments. A hook denial is final; an
``ask`` makes the policy ask; arguments a hook replaces are checked against the
tool's schema (a call they do not fit is denied) and the gate decides about the
replaced ones. ``PostToolUse`` / ``PostToolUseFailure`` run after the output
pipeline; what the hooks say to the model is added to the result. When an
approval is requested, ``Notification`` runs alongside the wait.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol, runtime_checkable

from atrox.context import PINNED_METADATA_KEY, OutputPipeline
from atrox.core import (
    AtroxError,
    Clock,
    EngineConfig,
    IdGenerator,
    StateMachine,
    ToolCallPart,
    ToolResult,
    TurnId,
    canonical_json,
)
from atrox.engine._async import DeadlineExceeded, run_with_deadline, settle
from atrox.engine.approval import (
    ApprovalGate,
    ApprovalOutcome,
    ApprovalRequest,
    ApprovalVerdict,
)
from atrox.engine.hooks import HookPoints
from atrox.engine.states import LoopState, ToolCallState, new_tool_call_machine
from atrox.events import (
    ApprovalRequested,
    ApprovalResolved,
    ErrorEvent,
    EventBus,
    ToolCallApproved,
    ToolCallAwaitingApproval,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    ToolCallStarted,
)
from atrox.extensions.hooks import HookEvent
from atrox.providers import ToolCallComplete
from atrox.providers.schema import validate_arguments
from atrox.tools import ERROR_INVALID_ARGUMENTS, Tool, ToolContext, ToolRegistry

__all__ = [
    "CANCELLED_TEXT",
    "DEFAULT_VERBATIM_TOOLS",
    "ERROR_CANCELLED",
    "ERROR_DENIED",
    "ERROR_INTERNAL",
    "ERROR_INVALID_CALL",
    "ERROR_TIMEOUT",
    "ERROR_UNAVAILABLE",
    "TIME_LIMIT_TEXT",
    "CallOutcome",
    "CallRouter",
    "RoutedCall",
    "SlottedTool",
    "ToolDispatcher",
]

CANCELLED_TEXT: Final[str] = "Cancelled by user."
"""Result of a tool call that an interrupt stopped (or kept from starting)."""

TIME_LIMIT_TEXT: Final[str] = "Stopped: the turn reached its time limit."
"""Result of a tool call that the turn's wall-clock cap stopped."""

DEFAULT_VERBATIM_TOOLS: Final[frozenset[str]] = frozenset({"read"})
"""Tools whose output is file content: capped, but never cleaned or collapsed."""

ERROR_INVALID_CALL: Final[str] = "invalid_tool_call"
ERROR_DENIED: Final[str] = "denied"
ERROR_CANCELLED: Final[str] = "cancelled"
ERROR_TIMEOUT: Final[str] = "timeout"
ERROR_INTERNAL: Final[str] = "internal"
ERROR_UNAVAILABLE: Final[str] = "tool_unavailable"
"""A routed call names a tool that exists but cannot be used right now."""

_MS_PER_S: Final[int] = 1000
_EMPTY_OUTPUT: Final[str] = "[no output]"
# How long a Notification hook may go on after the approval request was answered.
_NOTIFY_GRACE_S: Final[float] = 2.0


class RoutedCall(Protocol):
    """Where a call to a :class:`CallRouter` really goes."""

    @property
    def tool(self) -> Tool | None:
        """The tool to run; ``None`` when the call cannot be routed."""
        ...

    @property
    def arguments(self) -> Mapping[str, Any]:
        """The arguments for that tool."""
        ...

    @property
    def error(self) -> str | None:
        """Why the call cannot be routed, as feedback for the model."""
        ...

    @property
    def malformed(self) -> bool:
        """Whether that is the model's mistake, not a tool that is unavailable."""
        ...

    @property
    def name(self) -> str | None:
        """Name of the tool the call stands for, when the router knows such a tool."""
        ...

    def stale(self) -> str | None:
        """Return why the call must not run any more, or ``None`` if it still may.

        Asked after the approval verdict, immediately before the tool runs: the
        tool may have been removed, disabled or redefined since it was routed.
        """
        ...


@runtime_checkable
class SlottedTool(Protocol):
    """A tool that runs only when one of a limited number of slots is free (``explore``).

    The dispatcher waits for the slot *before* the call's time limit
    (``EngineConfig.tool_timeout_s``) starts, so time spent waiting for another
    call of the same tool does not count against this one.
    """

    def slot(self) -> AbstractAsyncContextManager[object]:
        """Return the context to hold while the call runs."""
        ...


@runtime_checkable
class CallRouter(Protocol):
    """A registered tool that stands for other tools, which are not registered."""

    def route(self, arguments: Mapping[str, Any]) -> RoutedCall:
        """Return the tool and arguments a call with ``arguments`` stands for."""
        ...

    def hint(self, name: str) -> str | None:
        """Return how to reach ``name`` through this tool; ``None`` if it cannot."""
        ...


@dataclass(frozen=True, slots=True)
class CallOutcome:
    """One tool call and what became of it.

    Attributes:
        call: The call as it stands in the history.
        result: The result as the model sees it (after the output pipeline).
        state: The final state of the call's state machine.
        malformed: Whether the call could not be run because of how the model
            wrote it (unparseable, unknown tool, arguments that do not fit).
        routed_name: For a call made through a :class:`CallRouter`: the name of
            the tool it stood for.
        ran: Whether the tool was started, so its result holds what it produced
            (``False`` for a call that was denied, refused or cancelled first).
        hook_stop: Why a hook ended the turn (``continue: false``), if one did.
    """

    call: ToolCallPart
    result: ToolResult
    state: ToolCallState
    malformed: bool = False
    routed_name: str | None = None
    ran: bool = False
    hook_stop: str | None = None

    @property
    def tool_name(self) -> str:
        """The tool the call was really about: ``routed_name``, else the call's name."""
        return self.routed_name or self.call.name


class _Record:
    """A tool call on its way through the lifecycle."""

    def __init__(self, item: ToolCallComplete) -> None:
        self.item: Final[ToolCallComplete] = item
        self.call: Final[ToolCallPart] = item.part
        self.machine: Final[StateMachine[ToolCallState]] = new_tool_call_machine()
        self.tool: Tool | None = None
        # What the tool runs with: the call's own arguments unless it was routed.
        self.arguments: Mapping[str, Any] = self.call.parsed if self.call.parsed is not None else {}
        # Set when the call goes through a router: where it goes, the real tool's
        # name (once known), or why it goes nowhere (text, error kind, malformed).
        self.routed: RoutedCall | None = None
        self.routed_name: str | None = None
        self.refusal: tuple[str, str, bool] | None = None
        self.outcome: CallOutcome | None = None
        # What the PreToolUse hooks said for the model, and a hook's stop reason.
        self.hook_note: str | None = None
        self.hook_stop: str | None = None

    @property
    def tool_name(self) -> str:
        """The real tool's name for a routed call, else the name the model called."""
        return self.routed_name or self.call.name


class ToolDispatcher:
    """Runs tool calls through approval, execution and the output pipeline.

    Args:
        registry: The session's tools.
        tool_context: What the tools run with (sandbox, clock, limits).
        pipeline: The tier-0 output pipeline.
        gate: Decides whether a call may run.
        bus: Where the ``tool.*`` and ``approval.*`` events go.
        clock: Measures durations and timeouts.
        ids: Makes output ids and approval ids.
        config: Timeouts and the parallel switch.
        loop: The agent loop's machine, moved to ``AWAITING_APPROVAL`` and back
            while a person decides.
        verbatim_tools: Names of the tools whose output is not cleaned.
        before_run: Called with the tool's name and the call's id right before
            it runs (the durable-file check of ``atrox.engine.taint``); ``None``
            calls nothing. It fails closed: when it raises (``AtroxError`` or
            ``OSError``), the call does not run and fails with
            :data:`ERROR_UNAVAILABLE`.
        hooks: The session's lifecycle hooks; ``None`` runs none.
    """

    def __init__(  # noqa: PLR0913 - the dispatcher's collaborators
        self,
        *,
        registry: ToolRegistry,
        tool_context: ToolContext,
        pipeline: OutputPipeline,
        gate: ApprovalGate,
        bus: EventBus,
        clock: Clock,
        ids: IdGenerator,
        config: EngineConfig,
        loop: StateMachine[LoopState],
        verbatim_tools: frozenset[str] = DEFAULT_VERBATIM_TOOLS,
        before_run: Callable[[str, str], None] | None = None,
        hooks: HookPoints | None = None,
    ) -> None:
        """Create a dispatcher; see the class docstring for the arguments."""
        self._registry: Final[ToolRegistry] = registry
        self._context: Final[ToolContext] = tool_context
        self._pipeline: Final[OutputPipeline] = pipeline
        self._gate: Final[ApprovalGate] = gate
        self._bus: Final[EventBus] = bus
        self._clock: Final[Clock] = clock
        self._ids: Final[IdGenerator] = ids
        self._config: Final[EngineConfig] = config
        self._loop: Final[StateMachine[LoopState]] = loop
        self._verbatim: Final[frozenset[str]] = verbatim_tools
        self._before_run: Final[Callable[[str, str], None] | None] = before_run
        self._hooks: Final[HookPoints | None] = hooks

    async def run(
        self,
        turn_id: TurnId,
        calls: Sequence[ToolCallComplete],
        deliver: Callable[[CallOutcome], None],
        cancel_text: Callable[[], str] | None = None,
    ) -> tuple[CallOutcome, ...]:
        """Run ``calls`` and hand each outcome to ``deliver``, in call order.

        ``deliver`` is called exactly once per call, also when this coroutine is
        cancelled or fails (the unfinished calls then get a cancelled or error
        outcome before the exception continues).

        Args:
            turn_id: The turn the calls belong to.
            calls: The calls of one model response, in order.
            deliver: Receives each outcome.
            cancel_text: Asked, at the moment of a cancellation, for the result
                text of the calls it stops; ``None`` uses :data:`CANCELLED_TEXT`.

        Returns:
            The outcomes, in call order.

        Raises:
            asyncio.CancelledError: On cancellation, after every call was delivered.
        """
        records = [_Record(item) for item in calls]
        delivered = 0

        def flush() -> None:
            nonlocal delivered
            while delivered < len(records):
                outcome = records[delivered].outcome
                if outcome is None:
                    return
                delivered += 1
                deliver(outcome)

        try:
            if self._all_parallel(records):
                for record in records:
                    await self._admit(turn_id, record)
                await self._execute_together(turn_id, records)
                flush()
            else:
                for record in records:
                    await self._admit(turn_id, record)
                    if record.machine.state is ToolCallState.APPROVED:
                        await self._execute(turn_id, record)
                    flush()
        except asyncio.CancelledError:
            text = CANCELLED_TEXT if cancel_text is None else cancel_text()
            self._abandon(turn_id, records, text, ERROR_CANCELLED)
            flush()
            raise
        except Exception as exc:
            self._abandon(
                turn_id,
                records,
                f"Not run: the harness failed while handling this response ({type(exc).__name__}).",
                ERROR_INTERNAL,
            )
            flush()
            raise
        return tuple(record.outcome for record in records if record.outcome is not None)

    # --- admission: requested -> approved / denied / failed ---------------------------

    def _all_parallel(self, records: Sequence[_Record]) -> bool:
        if not self._config.parallel_read_only_tools or len(records) < 2:  # noqa: PLR2004
            return False
        return all(
            record.item.valid
            and record.call.name in self._registry
            and self._registry.get(record.call.name).read_only
            for record in records
        )

    async def _admit(self, turn_id: TurnId, record: _Record) -> None:
        """Take one call from ``REQUESTED`` to ``APPROVED``, ``DENIED`` or ``FAILED``."""
        call = record.call
        self._route(record)
        self._bus.publish(
            ToolCallRequested(
                turn_id=turn_id,
                tool_call_id=call.id,
                name=call.name,
                arguments=call.parsed,
                routed_name=record.routed_name,
            )
        )
        if not record.item.valid or call.parsed is None:
            feedback = (
                self._routing_hint(call.name)
                or record.item.call.error
                or "Invalid tool call: the arguments could not be read."
            )
            await self._reject(turn_id, record, feedback, ERROR_INVALID_CALL)
            return
        if call.name not in self._registry:
            known = ", ".join(self._registry.names)
            await self._reject(
                turn_id,
                record,
                f"Invalid tool call: there is no tool named `{call.name}`. "
                f"Available tools: {known}.",
                ERROR_INVALID_CALL,
            )
            return
        if record.refusal is not None:
            text, kind, malformed = record.refusal
            await self._reject(turn_id, record, text, kind, malformed=malformed)
            return
        tool = self._registry.get(call.name)
        arguments: Mapping[str, Any] = call.parsed
        asked = call
        routed = record.routed
        if routed is not None and routed.tool is not None:
            tool, arguments = routed.tool, routed.arguments
            # The gate sees the call it stands for, under the same call id.
            asked = call.model_copy(
                update={
                    "name": tool.spec.name,
                    "arguments": canonical_json(arguments),
                    "parsed": dict(arguments),
                }
            )
        record.tool = tool
        request = ApprovalRequest(
            turn_id=turn_id,
            call=asked,
            tool=tool,
            arguments=arguments,
            touched_paths=tuple(tool.touches_paths(arguments, self._context.workspace_root)),
        )
        request, verdict = await self._pre_tool_use(record, request)
        record.arguments = request.arguments
        if verdict is None:
            verdict = await self._check(request)
            if verdict.outcome is ApprovalOutcome.ASK:
                verdict = await self._ask(request, record, verdict)
        if verdict.outcome is ApprovalOutcome.ALLOW:
            record.machine.transition(ToolCallState.APPROVED, reason=verdict.by)
            self._bus.publish(
                ToolCallApproved(
                    turn_id=turn_id, tool_call_id=call.id, by=verdict.by, rule=verdict.rule
                )
            )
            return
        reason = verdict.reason or "not allowed"
        record.machine.transition(ToolCallState.DENIED, reason=reason)
        self._bus.publish(
            ToolCallDenied(
                turn_id=turn_id,
                tool_call_id=call.id,
                by=verdict.by,
                rule=verdict.rule,
                reason=reason,
            )
        )
        text = (
            f"Denied: {reason}. This call was not run. Do not repeat it unchanged; "
            "continue another way, or explain to the user what you need."
        )
        result = await self._processed(
            ToolResult.error(text, error_kind=ERROR_DENIED), record.tool_name
        )
        self._finish(turn_id, record, _with_notes(result, record.hook_note, None), started=None)

    async def _pre_tool_use(
        self, record: _Record, request: ApprovalRequest
    ) -> tuple[ApprovalRequest, ApprovalVerdict | None]:
        """Run the ``PreToolUse`` hooks for ``request``.

        Returns:
            The request to put before the gate (with the hooks' arguments and
            question), and the verdict if the hooks settled it (a denial).
        """
        hooks = self._hooks
        if hooks is None:
            return request, None
        tool = request.tool
        name = tool.spec.name
        decision = await hooks.pre_tool_use(name, request.arguments, request.call.id)
        record.hook_note, record.hook_stop = decision.note, decision.stop
        if decision.deny is not None:
            return request, ApprovalVerdict.deny(decision.deny, by="hook", rule="hook.PreToolUse")
        arguments = request.arguments
        call = request.call
        if decision.updated_input is not None:
            checked = validate_arguments(decision.updated_input, tool.spec.parameters)
            if not checked.ok:
                problems = "; ".join(checked.errors)
                return request, ApprovalVerdict.deny(
                    f"a PreToolUse hook replaced the arguments with ones `{name}` does not "
                    f"accept ({problems})",
                    by="hook",
                    rule="hook.updated_input",
                )
            arguments = checked.value
            call = call.model_copy(
                update={"arguments": canonical_json(arguments), "parsed": dict(arguments)}
            )
        replaced = ApprovalRequest(
            turn_id=request.turn_id,
            call=call,
            tool=tool,
            arguments=arguments,
            touched_paths=tuple(tool.touches_paths(arguments, self._context.workspace_root)),
            hook_ask=decision.ask,
        )
        return replaced, None

    def _route(self, record: _Record) -> None:
        """Resolve a call to a :class:`CallRouter`; sets ``routed``/``refusal`` on the record.

        Nothing happens for an invalid call or one to an ordinary tool. What the
        router answers is not trusted: see the module docstring.
        """
        call = record.call
        if not record.item.valid or call.parsed is None or call.name not in self._registry:
            return
        router = self._registry.get(call.name)
        if not isinstance(router, CallRouter):
            return
        try:
            routed = router.route(call.parsed)
        except Exception as exc:
            record.refusal = (self._router_failure(call, exc), ERROR_UNAVAILABLE, False)
            return
        record.routed = routed
        target = routed.tool
        if target is None:
            record.routed_name = routed.name
            record.refusal = (
                routed.error or f"Invalid tool call: `{call.name}` could not be routed.",
                ERROR_INVALID_CALL if routed.malformed else ERROR_UNAVAILABLE,
                routed.malformed,
            )
        elif isinstance(target, CallRouter):
            record.refusal = (
                f"`{target.spec.name}` cannot be called through `{call.name}`.",
                ERROR_INVALID_CALL,
                True,
            )
        elif target.spec.name in self._registry:
            record.refusal = (
                f"`{target.spec.name}` is in your tool list; call it directly, "
                f"not through `{call.name}`.",
                ERROR_INVALID_CALL,
                True,
            )
        else:
            record.routed_name = target.spec.name

    def _router_failure(self, call: ToolCallPart, exc: Exception) -> str:
        """Report a router that raised; returns the feedback for the model.

        Like a tool that raises, this is a boundary: a broken router (or one of
        the tool sources behind it) must not end the turn.
        """
        self._bus.publish(
            ErrorEvent(
                code="tool.router_failed",
                message=f"{call.name} could not route a call: {type(exc).__name__}: {exc}",
                error_type=type(exc).__name__,
                details={"tool": call.name, "tool_call_id": call.id},
            )
        )
        return (
            f"The call could not be routed: `{call.name}` failed internally "
            f"({type(exc).__name__}: {exc}). This is not a problem with your call; "
            "continue another way."
        )

    def _stale(self, record: _Record) -> str | None:
        """Return why an approved routed call must not run any more, if so."""
        if record.routed is None:
            return None
        try:
            return record.routed.stale()
        except Exception as exc:
            return self._router_failure(record.call, exc)

    def _routing_hint(self, name: str) -> str | None:
        """Return feedback for a call to a tool that is only reachable through a router."""
        if name in self._registry:
            return None
        hints = (tool.hint(name) for tool in self._registry if isinstance(tool, CallRouter))
        return next((hint for hint in hints if hint), None)

    async def _check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Ask the gate, bounded like every external call (a policy may run hooks)."""
        timeout_s = self._config.approval_timeout_s
        try:
            return await run_with_deadline(self._clock, self._gate.check(request), timeout_s)
        except DeadlineExceeded:
            return ApprovalVerdict.deny(
                f"the approval check did not answer within {timeout_s:g} s", by="timeout"
            )

    async def _ask(
        self, request: ApprovalRequest, record: _Record, asked: ApprovalVerdict
    ) -> ApprovalVerdict:
        """Wait for a person's decision, with the loop in ``AWAITING_APPROVAL``.

        The request shows the exact call, and which rule asks and why (``asked``).
        """
        call = request.call
        approval_id = f"apr_{self._ids.ulid()}"
        notify: asyncio.Future[None] | None = None
        record.machine.transition(ToolCallState.AWAITING_APPROVAL, reason="policy asks")
        self._loop.transition(LoopState.AWAITING_APPROVAL, reason=f"{call.name} needs approval")
        self._bus.publish(
            ToolCallAwaitingApproval(
                turn_id=request.turn_id, tool_call_id=call.id, approval_id=approval_id
            )
        )
        self._bus.publish(
            ApprovalRequested(
                approval_id=approval_id,
                kind="tool_call",
                summary=request.summary,
                payload={
                    "name": call.name,
                    "arguments": dict(request.arguments),
                    "rule": asked.rule,
                    "reason": asked.reason,
                    **({} if asked.taint is None else {"taint": dict(asked.taint)}),
                },
                tool_call_id=call.id,
            )
        )
        if self._hooks is not None and self._hooks.handles(HookEvent.NOTIFICATION):
            notify = asyncio.ensure_future(
                self._hooks.notification(f"ATROX needs your permission to use {call.name}")
            )
        try:
            verdict = await self._wait(request, approval_id)
        except BaseException:
            if notify is not None:
                await _wind_down(notify, grace=0.0)
            raise
        if notify is not None:
            await _wind_down(notify, grace=_NOTIFY_GRACE_S)
        if verdict.outcome is ApprovalOutcome.ASK:
            verdict = ApprovalVerdict.deny("the approval gate gave no decision", by=verdict.by)
        self._bus.publish(
            ApprovalResolved(
                approval_id=approval_id,
                decision="approved" if verdict.outcome is ApprovalOutcome.ALLOW else "denied",
                by=verdict.by,
                reason=verdict.reason,
            )
        )
        self._loop.transition(LoopState.RUNNING_TOOLS, reason="approval resolved")
        return verdict

    async def _wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Wait for the gate's answer, bounded; an abandoned request is resolved as denied."""
        timeout_s = self._config.approval_timeout_s
        try:
            return await run_with_deadline(
                self._clock, self._gate.wait(request, approval_id), timeout_s
            )
        except DeadlineExceeded:
            return ApprovalVerdict.deny(
                f"nobody answered the approval request within {timeout_s:g} s", by="timeout"
            )
        except asyncio.CancelledError:
            self._bus.publish(
                ApprovalResolved(
                    approval_id=approval_id, decision="denied", by="interrupt", reason="interrupted"
                )
            )
            raise
        except Exception as exc:
            # The request must not stay open in a front end when the gate breaks.
            self._bus.publish(
                ApprovalResolved(
                    approval_id=approval_id,
                    decision="denied",
                    by="error",
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )
            raise

    async def _reject(
        self, turn_id: TurnId, record: _Record, text: str, kind: str, *, malformed: bool = True
    ) -> None:
        """Fail a call that cannot run at all; ``text`` is the feedback for the model."""
        result = await self._processed(ToolResult.error(text, error_kind=kind), record.tool_name)
        record.machine.transition(ToolCallState.FAILED, reason=kind)
        self._finish(turn_id, record, result, started=None, malformed=malformed)

    # --- execution: approved -> running -> completed / failed -------------------------

    async def _execute_together(self, turn_id: TurnId, records: Sequence[_Record]) -> None:
        """Run the approved calls of an all-read-only response at the same time."""
        tasks = [
            asyncio.ensure_future(self._execute(turn_id, record))
            for record in records
            if record.machine.state is ToolCallState.APPROVED
        ]
        if not tasks:
            return
        try:
            await asyncio.wait(tasks)
        except asyncio.CancelledError:
            for task in tasks:
                task.cancel()
            for task in tasks:
                await settle(task)
            raise
        for task in tasks:
            task.result()  # _execute handles its own failures; this surfaces bugs

    async def _execute(self, turn_id: TurnId, record: _Record) -> None:
        """Run one approved call and record its outcome."""
        call, tool = record.call, record.tool
        if tool is None:  # pragma: no cover - _admit sets the tool before approving
            raise AssertionError("approved call without a tool")
        name = record.tool_name
        # The verdict may have taken a person's time: what was approved must still
        # be what would run.
        stale = self._stale(record)
        if stale is not None:
            await self._reject(turn_id, record, stale, ERROR_UNAVAILABLE, malformed=False)
            return
        if self._before_run is not None:
            try:
                self._before_run(name, call.id)
            except (AtroxError, OSError) as exc:
                # Fail closed: an approved write must never run unprotected.
                text = (
                    f"Not run: the protected files could not be checked before `{name}` "
                    f"ran ({type(exc).__name__}: {exc}). Nothing was changed; try again."
                )
                await self._reject(turn_id, record, text, ERROR_UNAVAILABLE, malformed=False)
                return
        record.machine.transition(ToolCallState.RUNNING)
        self._bus.publish(
            ToolCallStarted(
                turn_id=turn_id,
                tool_call_id=call.id,
                name=call.name,
                routed_name=record.routed_name,
            )
        )
        started = self._clock.monotonic()
        timeout_s = self._config.tool_timeout_s
        slot = tool.slot() if isinstance(tool, SlottedTool) else nullcontext()
        try:
            async with slot:
                raw = await run_with_deadline(
                    self._clock,
                    tool.run(record.arguments, replace(self._context, tool_call_id=call.id)),
                    timeout_s,
                )
        except DeadlineExceeded:
            raw = ToolResult.error(
                f"[{name} did not finish within {timeout_s:g} s and was stopped]",
                error_kind=ERROR_TIMEOUT,
            )
        except Exception as exc:
            # A tool must return its failures as results; one that raises is broken.
            # This is the boundary that keeps a broken tool from ending the turn.
            self._bus.publish(
                ErrorEvent(
                    code="tool.crashed",
                    message=f"{name} raised {type(exc).__name__}: {exc}",
                    error_type=type(exc).__name__,
                    details={
                        "tool": name,
                        "tool_call_id": call.id,
                        **({"called_as": call.name} if record.routed_name else {}),
                    },
                )
            )
            raw = ToolResult.error(
                f"The tool `{name}` failed internally ({type(exc).__name__}: {exc}). "
                "This is a bug in the tool, not in your call; try another way.",
                error_kind=ERROR_INTERNAL,
            )
        result = await self._processed(raw, name)
        result = await self._post_tool_use(record, result, started)
        record.machine.transition(
            ToolCallState.FAILED if result.is_error else ToolCallState.COMPLETED
        )
        malformed = result.metadata.get("error_kind") == ERROR_INVALID_ARGUMENTS
        self._finish(turn_id, record, result, started=started, malformed=malformed)

    async def _post_tool_use(
        self, record: _Record, result: ToolResult, started: float
    ) -> ToolResult:
        """Run the ``PostToolUse`` hooks; add what the hooks say to the result."""
        post: str | None = None
        hooks = self._hooks
        if hooks is not None:
            elapsed = round(max(0.0, self._clock.monotonic() - started) * _MS_PER_S)
            post, stop = await hooks.post_tool_use(
                record.tool_name, record.arguments, record.call.id, result, elapsed
            )
            record.hook_stop = record.hook_stop or stop
        return _with_notes(result, record.hook_note, post)

    async def _processed(self, raw: ToolResult, tool_name: str) -> ToolResult:
        """Pass a raw result through the tier-0 pipeline (ARCHITECTURE 6.4)."""
        exit_code = raw.metadata.get("exit_code")
        pinned = raw.metadata.get(PINNED_METADATA_KEY) is True
        processed = await asyncio.to_thread(
            self._pipeline.process,
            self._ids.tool_call_id(),
            raw.content,
            exit_code=exit_code if isinstance(exit_code, int) else None,
            clean=tool_name not in self._verbatim and not pinned,
            pinned=pinned,
        )
        result = processed.to_tool_result(is_error=raw.is_error, **raw.metadata)
        if result.content:
            return result
        return result.model_copy(update={"content": _EMPTY_OUTPUT})

    # --- outcomes ---------------------------------------------------------------------

    def _finish(
        self,
        turn_id: TurnId,
        record: _Record,
        result: ToolResult,
        *,
        started: float | None,
        malformed: bool = False,
    ) -> None:
        """Record the outcome of ``record`` and publish ``tool.completed``."""
        call = record.call
        record.outcome = CallOutcome(
            call=call,
            result=result,
            state=record.machine.state,
            malformed=malformed,
            routed_name=record.routed_name,
            ran=started is not None,
            hook_stop=record.hook_stop,
        )
        elapsed = 0.0 if started is None else max(0.0, self._clock.monotonic() - started)
        path = result.metadata.get("raw_output_path")
        exit_code = result.metadata.get("exit_code")
        self._bus.publish(
            ToolCallCompleted(
                turn_id=turn_id,
                tool_call_id=call.id,
                name=call.name,
                routed_name=record.routed_name,
                is_error=result.is_error,
                content=result.content,
                capped=result.metadata.get("capped") is True,
                pinned=result.metadata.get(PINNED_METADATA_KEY) is True,
                raw_output_path=path if isinstance(path, str) else None,
                exit_code=(
                    exit_code
                    if isinstance(exit_code, int) and not isinstance(exit_code, bool)
                    else None
                ),
                duration_ms=round(elapsed * _MS_PER_S),
            )
        )

    def _abandon(self, turn_id: TurnId, records: Sequence[_Record], text: str, kind: str) -> None:
        """Give every call without an outcome the result ``text`` (no awaiting)."""
        for record in records:
            if record.outcome is not None:
                continue
            note = text
            if record.machine.state is ToolCallState.RUNNING:
                note += " It had already started and may have had some effect."
            if record.machine.can(ToolCallState.CANCELLED):
                record.machine.transition(ToolCallState.CANCELLED, reason=kind)
            self._finish(turn_id, record, ToolResult.error(note, error_kind=kind), started=None)


def _with_notes(result: ToolResult, pre: str | None, post: str | None) -> ToolResult:
    """Add what the hooks said to a call's result (each part is capped already)."""
    event = "PostToolUseFailure" if result.is_error else "PostToolUse"
    notes = [f"[{name} hook] {text}" for name, text in (("PreToolUse", pre), (event, post)) if text]
    if not notes:
        return result
    return result.model_copy(update={"content": "\n\n".join((result.content, *notes))})


async def _wind_down(task: "asyncio.Future[None]", *, grace: float) -> None:
    """Give a Notification hook up to ``grace`` seconds to finish, then stop it."""
    try:
        if grace > 0 and not task.done():
            await asyncio.wait({task}, timeout=grace)
    finally:
        task.cancel()
        if await settle(task):
            raise asyncio.CancelledError
