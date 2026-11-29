"""Where the engine fires lifecycle hooks, and what their answers mean for a session.

``atrox.extensions.hooks`` runs the hook commands and reads their answers by the
Claude Code contract; this module decides what an answer does here. The loop and
the dispatcher call :class:`HookPoints`, which the agent builds from
``AgentDeps.hooks``:

============================ ==========================================================
event                        effect
============================ ==========================================================
``SessionStart``             ``additionalContext`` / plain output joins the session's
                             first user message (source ``startup`` or ``resume``)
``UserPromptSubmit``         block: the prompt is not added and the turn ends
                             (``hook_blocked``); context joins the prompt
``PreToolUse``               ``deny`` / exit 2: the call is denied with the reason;
                             ``ask``: the policy asks a person; ``allow``: nothing
                             more than the policy allows; ``updatedInput``: the
                             arguments are replaced, checked against the tool's
                             schema and decided by the policy as replaced
``PostToolUse``,             block reason and context are added to the tool result
``PostToolUseFailure``       the model sees (after a failed run: the failure event)
``Stop``                     block: the model is told the reason and the turn goes
                             on, at most :data:`MAX_STOP_CONTINUATIONS` times in a row
``PreCompact``               block: no compaction this time (counted as a failure)
``Notification``             fired when an approval is requested; no effect
``SessionEnd``               fired by ``Agent.end_session``; no effect
============================ ==========================================================

``continue: false`` from any event ends the turn (``hook_stopped``) after the
current step. Every text a hook gives the model passes through the tier-0 output
pipeline first (cap and spill), like a tool result. Decisions are published as
``hook.blocked`` and recorded through the :class:`HookRecorder`
(:class:`AuditHookRecorder` writes them to the audit log). Hooks run whether the
guardrails are on or off: they are the user's own programs, so their denials
hold; with guardrails off the policy allows everything, so an ``ask`` allows.
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol

from atrox.context import OutputPipeline
from atrox.core import IdGenerator, ToolCallId, ToolResult
from atrox.events import ErrorEvent, EventBus, HookBlocked
from atrox.extensions.hooks import MESSAGE_CHARS, HookEvent, HookOutcome
from atrox.safety import Actor, AuditLog, Decision

__all__ = [
    "MAX_STOP_CONTINUATIONS",
    "AuditHookRecorder",
    "HookPoints",
    "HookRecorder",
    "Hooks",
    "PreToolDecision",
    "PromptDecision",
    "StopDecision",
    "permission_mode_name",
]

MAX_STOP_CONTINUATIONS: Final[int] = 8
"""Most times in a row a ``Stop`` hook can keep one turn going."""

HookDecision = Literal["deny", "ask", "allow", "update_input", "block", "stop"]
"""What a hook decision is recorded as."""

_AUDIT_DECISIONS: Final[Mapping[str, Decision]] = MappingProxyType(
    {
        "deny": Decision.DENY,
        "block": Decision.DENY,
        "stop": Decision.DENY,
        "ask": Decision.ASK,
        "allow": Decision.ALLOW,
        "update_input": Decision.NONE,
    }
)
# Claude Code's names for the permission modes; guardrails off is "bypass".
_MODES: Final[Mapping[str, str]] = MappingProxyType(
    {"default": "default", "accept-edits": "acceptEdits", "plan": "plan"}
)


class Hooks(Protocol):
    """Runs the hooks of an event (``atrox.extensions.hooks.HookRunner``)."""

    def handles(self, event: HookEvent) -> bool:
        """Return whether any hook is configured for ``event``."""
        ...

    async def run(
        self,
        event: HookEvent,
        payload: Mapping[str, Any],
        *,
        match: str | None = None,
        tool_call_id: str | None = None,
    ) -> HookOutcome:
        """Run the matching hooks of ``event``; failures are part of the outcome."""
        ...


class HookRecorder(Protocol):
    """Records hook decisions (normally in the audit log)."""

    async def record(  # noqa: PLR0913 - one argument per recorded field
        self,
        *,
        event: HookEvent,
        decision: HookDecision,
        reason: str,
        hook_ids: Sequence[str],
        target: str,
        tool_call_id: str | None,
    ) -> None:
        """Record one decision.

        Raises:
            AtroxError: The record could not be written (reported, nothing blocks).
        """
        ...


class AuditHookRecorder:
    """A :class:`HookRecorder` that appends to the hash-chained audit log."""

    def __init__(self, audit: AuditLog, session_id: str) -> None:
        """Record into ``audit`` under ``session_id``."""
        self._audit: Final[AuditLog] = audit
        self._session_id: Final[str] = session_id

    async def record(  # noqa: PLR0913 - see HookRecorder.record
        self,
        *,
        event: HookEvent,
        decision: HookDecision,
        reason: str,
        hook_ids: Sequence[str],
        target: str,
        tool_call_id: str | None,
    ) -> None:
        """Append one ``hook.decision`` record; see :meth:`HookRecorder.record`."""
        await asyncio.to_thread(
            self._audit.append,
            actor=Actor.HOOK,
            action="hook.decision",
            target=target,
            decision=_AUDIT_DECISIONS[decision],
            session_id=self._session_id,
            rule_id=f"hook.{event.value}",
            approver=",".join(hook_ids) or None,
            details={
                "event": event.value,
                "decision": decision,
                "reason": reason[:MESSAGE_CHARS],
                "hook_ids": list(hook_ids),
                "tool_call_id": tool_call_id,
            },
        )


@dataclass(frozen=True, slots=True)
class PreToolDecision:
    """What the ``PreToolUse`` hooks decided about one call.

    Attributes:
        deny: The denial reason, if a hook denied the call.
        ask: Why a hook wants a person to decide, if one asked.
        updated_input: Replacement arguments, if a hook gave some (unchecked).
        note: Context for the model, already capped, to add to the call's result.
        stop: The stop reason, if a hook answered ``continue: false``.
    """

    deny: str | None = None
    ask: str | None = None
    updated_input: Mapping[str, Any] | None = None
    note: str | None = None
    stop: str | None = None


@dataclass(frozen=True, slots=True)
class PromptDecision:
    """What the ``UserPromptSubmit`` hooks decided about a prompt.

    Attributes:
        block: Why the prompt is held back, if it is.
        context: Context to add to the prompt, already capped.
        stop: The stop reason, if a hook answered ``continue: false``.
    """

    block: str | None = None
    context: str | None = None
    stop: str | None = None


@dataclass(frozen=True, slots=True)
class StopDecision:
    """What the ``Stop`` hooks decided about the end of a turn.

    Attributes:
        proceed: What to tell the model when a hook wants the turn to go on.
        stop: The stop reason, if a hook answered ``continue: false``.
    """

    proceed: str | None = None
    stop: str | None = None


class HookPoints:
    """The engine's side of the hooks: builds payloads, applies outcomes."""

    def __init__(  # noqa: PLR0913 - the collaborators of the hook points
        self,
        hooks: Hooks,
        *,
        bus: EventBus,
        pipeline: OutputPipeline,
        ids: IdGenerator,
        session_id: str,
        transcript_path: str | None = None,
        permission_mode: Callable[[], str] | None = None,
        recorder: HookRecorder | None = None,
    ) -> None:
        """Create the hook points of one session.

        Args:
            hooks: Runs the hooks.
            bus: Where ``hook.blocked`` and failures go.
            pipeline: The tier-0 output pipeline every model-facing text passes.
            ids: Names the pipeline's outputs.
            session_id: ``session_id`` of every payload.
            transcript_path: ``transcript_path`` of every payload (the session log).
            permission_mode: Returns ``permission_mode`` for a payload (Claude
                Code's names); ``None`` reports ``"default"``.
            recorder: Where decisions are recorded; ``None`` records nothing.
        """
        self._hooks: Final[Hooks] = hooks
        self._bus: Final[EventBus] = bus
        self._pipeline: Final[OutputPipeline] = pipeline
        self._ids: Final[IdGenerator] = ids
        self._session_id: Final[str] = session_id
        self._transcript: Final[str | None] = transcript_path
        self._mode: Final[Callable[[], str]] = (
            permission_mode if permission_mode is not None else lambda: "default"
        )
        self._recorder: Final[HookRecorder | None] = recorder

    def handles(self, event: HookEvent) -> bool:
        """Return whether any hook is configured for ``event``."""
        return self._hooks.handles(event)

    # --- tool calls ---------------------------------------------------------------------

    async def pre_tool_use(
        self, tool: str, arguments: Mapping[str, Any], tool_call_id: str
    ) -> PreToolDecision:
        """Run ``PreToolUse`` for a call of ``tool`` (the real tool, not a router)."""
        event = HookEvent.PRE_TOOL_USE
        if not self._hooks.handles(event):
            return PreToolDecision()
        outcome = await self._run(
            event,
            {"tool_name": tool, "tool_input": dict(arguments), "tool_use_id": tool_call_id},
            match=tool,
            tool_call_id=tool_call_id,
        )
        note = await self._capped(outcome.context)
        stop = await self._stopped(outcome, tool, tool_call_id)
        reason = outcome.permission_reason
        if outcome.permission == "deny":
            text = await self._capped((reason or "a PreToolUse hook denied this call",))
            await self._decided(event, "deny", text or "", outcome, tool, tool_call_id)
            return PreToolDecision(deny=text, note=note, stop=stop)
        ask: str | None = None
        if outcome.permission == "ask":
            ask = reason or "a PreToolUse hook wants you to decide"
            await self._decided(event, "ask", ask, outcome, tool, tool_call_id)
        elif outcome.permission == "allow":
            await self._decided(
                event, "allow", reason or "", outcome, tool, tool_call_id, publish=False
            )
        if outcome.updated_input is not None:
            await self._decided(
                event,
                "update_input",
                "a PreToolUse hook replaced the arguments",
                outcome,
                tool,
                tool_call_id,
            )
        return PreToolDecision(ask=ask, updated_input=outcome.updated_input, note=note, stop=stop)

    async def post_tool_use(
        self,
        tool: str,
        arguments: Mapping[str, Any],
        tool_call_id: str,
        result: ToolResult,
        duration_ms: int,
    ) -> tuple[str | None, str | None]:
        """Run ``PostToolUse`` (or ``PostToolUseFailure`` for an error result).

        Returns:
            The note for the model to add to the result (capped), and the stop
            reason if a hook answered ``continue: false``.
        """
        event = HookEvent.POST_TOOL_USE_FAILURE if result.is_error else HookEvent.POST_TOOL_USE
        if not self._hooks.handles(event):
            return None, None
        payload: dict[str, Any] = {
            "tool_name": tool,
            "tool_input": dict(arguments),
            "tool_use_id": tool_call_id,
            "duration_ms": duration_ms,
        }
        if result.is_error:
            payload.update(error=result.content, is_interrupt=False)
        else:
            exit_code = result.metadata.get("exit_code")
            payload["tool_response"] = {
                "content": result.content,
                "is_error": False,
                "exit_code": exit_code if isinstance(exit_code, int) else None,
            }
        outcome = await self._run(event, payload, match=tool, tool_call_id=tool_call_id)
        note = await self._capped((*outcome.reasons, *outcome.context))
        if outcome.blocked:
            await self._decided(event, "block", outcome.reason, outcome, tool, tool_call_id)
        return note, await self._stopped(outcome, tool, tool_call_id)

    # --- the turn -----------------------------------------------------------------------

    async def user_prompt(self, prompt: str) -> PromptDecision:
        """Run ``UserPromptSubmit`` for the prompt a turn starts with."""
        event = HookEvent.USER_PROMPT_SUBMIT
        if not self._hooks.handles(event):
            return PromptDecision()
        outcome = await self._run(event, {"prompt": prompt})
        stop = await self._stopped(outcome, "prompt", None)
        if outcome.blocked:
            reason = _bounded(outcome.reason)
            await self._decided(event, "block", reason, outcome, "prompt", None)
            return PromptDecision(block=reason, stop=stop)
        return PromptDecision(context=await self._capped(outcome.context), stop=stop)

    async def session_start(self, source: Literal["startup", "resume"]) -> str | None:
        """Run ``SessionStart``; returns the context for the model (capped), if any."""
        event = HookEvent.SESSION_START
        if not self._hooks.handles(event):
            return None
        outcome = await self._run(event, {"source": source}, match=source)
        return await self._capped(outcome.context)

    async def stop(self, last_message: str, *, active: bool) -> StopDecision:
        """Run ``Stop`` when the model has answered without a tool call.

        Args:
            last_message: The model's final text.
            active: Whether an earlier ``Stop`` hook already kept this turn going
                (``stop_hook_active`` in the payload).
        """
        event = HookEvent.STOP
        if not self._hooks.handles(event):
            return StopDecision()
        outcome = await self._run(
            event, {"stop_hook_active": active, "last_assistant_message": last_message}
        )
        stop = await self._stopped(outcome, "turn", None)
        # Only a block keeps the turn going; context alone does not (as in Claude Code).
        if stop is not None or not outcome.blocked:
            return StopDecision(stop=stop)
        proceed = await self._capped((*outcome.reasons, *outcome.context))
        await self._decided(event, "block", proceed or "", outcome, "turn", None)
        return StopDecision(proceed=proceed)

    async def pre_compact(self, trigger: Literal["manual", "auto"]) -> str | None:
        """Run ``PreCompact``; returns why the compaction is held back, if it is."""
        event = HookEvent.PRE_COMPACT
        if not self._hooks.handles(event):
            return None
        outcome = await self._run(
            event, {"trigger": trigger, "custom_instructions": ""}, match=trigger
        )
        if not outcome.blocked:
            return None
        reason = _bounded(outcome.reason)
        await self._decided(event, "block", reason, outcome, "compaction", None)
        return reason

    async def notification(self, message: str, *, kind: str = "permission_prompt") -> None:
        """Run ``Notification`` (an approval request is waiting); no effect."""
        event = HookEvent.NOTIFICATION
        if self._hooks.handles(event):
            await self._run(
                event,
                {"message": message, "title": "ATROX", "notification_type": kind},
                match=kind,
            )

    async def session_end(self, reason: str) -> None:
        """Run ``SessionEnd``; no effect. ``reason`` is ``other`` unless Claude Code knows it."""
        event = HookEvent.SESSION_END
        if self._hooks.handles(event):
            known = reason if reason in {"clear", "logout", "prompt_input_exit"} else "other"
            await self._run(event, {"reason": known}, match=known)

    # --- helpers ------------------------------------------------------------------------

    async def _run(
        self,
        event: HookEvent,
        fields: Mapping[str, Any],
        *,
        match: str | None = None,
        tool_call_id: str | None = None,
    ) -> HookOutcome:
        payload = {
            "session_id": self._session_id,
            "transcript_path": self._transcript,
            "permission_mode": self._mode(),
            **fields,
        }
        return await self._hooks.run(event, payload, match=match, tool_call_id=tool_call_id)

    async def _capped(self, texts: Sequence[str]) -> str | None:
        """Join ``texts`` and pass them through the tier-0 pipeline; ``None`` if empty."""
        text = "\n\n".join(part for part in texts if part.strip())
        if not text:
            return None
        processed = await asyncio.to_thread(
            self._pipeline.process, self._ids.tool_call_id(), text, clean=False
        )
        return processed.text

    async def _stopped(
        self, outcome: HookOutcome, target: str, tool_call_id: str | None
    ) -> str | None:
        if not outcome.stop:
            return None
        reason = _bounded(outcome.stop_reason or f"a {outcome.event.value} hook stopped the turn")
        await self._decided(outcome.event, "stop", reason, outcome, target, tool_call_id)
        return reason

    async def _decided(  # noqa: PLR0913, PLR0917 - one argument per recorded field
        self,
        event: HookEvent,
        decision: HookDecision,
        reason: str,
        outcome: HookOutcome,
        target: str,
        tool_call_id: str | None,
        *,
        publish: bool = True,
    ) -> None:
        """Publish ``hook.blocked`` (unless told not to) and record the decision."""
        if publish:
            self._bus.publish(
                HookBlocked(
                    hook_event=event.value,
                    decision=decision,
                    reason=_bounded(reason),
                    hook_ids=outcome.deciders,
                    tool_call_id=ToolCallId(tool_call_id) if tool_call_id is not None else None,
                )
            )
        if self._recorder is None:
            return
        try:
            await self._recorder.record(
                event=event,
                decision=decision,
                reason=reason,
                hook_ids=outcome.deciders,
                target=target,
                tool_call_id=tool_call_id,
            )
        except Exception as exc:
            # A boundary: a record that cannot be written must not undo a hook's
            # decision (a denial still holds; nothing is allowed by it).
            self._bus.publish(
                ErrorEvent(
                    code="hook.audit_failed",
                    message=f"a hook decision could not be recorded: {exc}",
                    error_type=type(exc).__name__,
                    details={"event": event.value, "decision": decision},
                )
            )


def permission_mode_name(mode: str, *, guardrails: bool) -> str:
    """Return Claude Code's name for an ATROX permission mode (for payloads)."""
    if not guardrails:
        return "bypassPermissions"
    return _MODES.get(mode, mode)


def _bounded(text: str) -> str:
    return text if len(text) <= MESSAGE_CHARS else text[: MESSAGE_CHARS - 1] + "…"
