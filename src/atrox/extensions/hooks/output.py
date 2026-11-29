"""Reading a hook's exit status and output by the Claude Code hook contract.

One run (:func:`read_run`):

* **exit 0**: success. Standard output that is a JSON object is the hook's
  answer; other output is plain text, which is context for ``UserPromptSubmit``
  and ``SessionStart`` and ignored elsewhere. Output that starts like JSON (``{``)
  but is not a valid JSON object is an error: nothing of it is used.
* **exit 2**: a blocking error; standard error is the reason, standard output is
  ignored. What it blocks depends on the event (below).
* **any other exit**, a command that cannot be started, a time limit: a
  non-blocking error. The action goes ahead; the run is reported.

All runs of one event together (:func:`combine`):

* ``PreToolUse``: ``hookSpecificOutput.permissionDecision`` ``allow`` / ``deny`` /
  ``ask`` (``defer`` = none; the deprecated top-level ``decision`` ``approve`` /
  ``block`` still count), with ``permissionDecisionReason``; exit 2 is ``deny``.
  The strongest wins: deny, then ask, then allow. ``updatedInput`` replaces the
  arguments (the first hook's, in configuration order).
* ``UserPromptSubmit``, ``PostToolUse``, ``PostToolUseFailure``, ``Stop``,
  ``PreCompact``: exit 2 or ``decision: "block"`` with ``reason`` blocks.
* ``additionalContext`` in ``hookSpecificOutput`` is context for every event that
  feeds the model.
* ``continue: false`` (with ``stopReason``) stops the turn, for every event.
* ``systemMessage`` is shown to the user; ``suppressOutput`` is accepted and has no
  effect.
"""

import json
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any, Final

from atrox.extensions.hooks.model import (
    HookCommand,
    HookEvent,
    HookOutcome,
    HookRunResult,
    PermissionDecision,
)

__all__ = ["MESSAGE_CHARS", "combine", "read_run"]

MESSAGE_CHARS: Final[int] = 2000
"""Longest ``message`` / ``system_message`` kept for an event."""

_MS_PER_S: Final[int] = 1000
_BLOCKING_EXIT: Final[int] = 2
_EXIT_TWO_BLOCKS: Final[frozenset[HookEvent]] = frozenset(
    {
        HookEvent.PRE_TOOL_USE,
        HookEvent.POST_TOOL_USE,
        HookEvent.POST_TOOL_USE_FAILURE,
        HookEvent.USER_PROMPT_SUBMIT,
        HookEvent.STOP,
        HookEvent.PRE_COMPACT,
    }
)
_DECISION_BLOCKS: Final[frozenset[HookEvent]] = _EXIT_TWO_BLOCKS - {HookEvent.PRE_TOOL_USE}
_CONTEXT_EVENTS: Final[frozenset[HookEvent]] = frozenset(
    {
        HookEvent.PRE_TOOL_USE,
        HookEvent.POST_TOOL_USE,
        HookEvent.POST_TOOL_USE_FAILURE,
        HookEvent.USER_PROMPT_SUBMIT,
        HookEvent.SESSION_START,
        HookEvent.STOP,
    }
)
_TEXT_CONTEXT_EVENTS: Final[frozenset[HookEvent]] = frozenset(
    {HookEvent.USER_PROMPT_SUBMIT, HookEvent.SESSION_START}
)
_PERMISSIONS: Final[Mapping[str, PermissionDecision]] = MappingProxyType(
    {"allow": "allow", "approve": "allow", "deny": "deny", "block": "deny", "ask": "ask"}
)
_RANK: Final[Mapping[PermissionDecision, int]] = MappingProxyType({"allow": 1, "ask": 2, "deny": 3})


def read_run(  # noqa: PLR0913 - the parts of one finished process
    hook: HookCommand,
    *,
    exit_code: int,
    stdout: bytes,
    stderr: bytes,
    duration_s: float,
    timed_out: bool,
    truncated: bool,
) -> HookRunResult:
    """Read one finished run of ``hook`` (see the module docstring)."""
    duration_ms = max(0, round(duration_s * _MS_PER_S))
    err = stderr.decode("utf-8", "replace").strip()
    if timed_out:
        return HookRunResult(
            hook=hook,
            status="timeout",
            duration_ms=duration_ms,
            stderr=err,
            message=f"did not finish within {hook.timeout_s:g} s and was stopped",
        )
    if exit_code == _BLOCKING_EXIT:
        return HookRunResult(
            hook=hook,
            status="blocking",
            exit_code=exit_code,
            duration_ms=duration_ms,
            stderr=err,
            message=_short(err) or None,
        )
    if exit_code != 0:
        detail = f": {_short(err)}" if err else ""
        return HookRunResult(
            hook=hook,
            status="error",
            exit_code=exit_code,
            duration_ms=duration_ms,
            stderr=err,
            message=f"exited with status {exit_code}{detail}",
        )
    text = stdout.decode("utf-8", "replace").strip()
    if not text.startswith("{"):
        return HookRunResult(
            hook=hook, status="success", exit_code=0, duration_ms=duration_ms, text=text, stderr=err
        )
    problem: str | None = None
    output: Any = None
    if truncated:
        problem = "its output was larger than the limit and was not read"
    else:
        try:
            output = json.loads(text)
        except (ValueError, RecursionError) as exc:
            problem = f"its output is not valid JSON ({exc})"
    if problem is None:
        problem = _shape_problem(hook.event, output)
    if problem is not None:
        return HookRunResult(
            hook=hook,
            status="error",
            exit_code=0,
            duration_ms=duration_ms,
            stderr=err,
            message=problem,
        )
    system = output.get("systemMessage")
    return HookRunResult(
        hook=hook,
        status="success",
        exit_code=0,
        duration_ms=duration_ms,
        output=output,
        stderr=err,
        system_message=_short(system) if isinstance(system, str) and system else None,
    )


def combine(event: HookEvent, results: Sequence[HookRunResult]) -> HookOutcome:  # noqa: PLR0912, PLR0915 - one branch per output field
    """Put the runs of one event together (see the module docstring)."""
    permission: PermissionDecision | None = None
    permission_reason: str | None = None
    updated: Mapping[str, Any] | None = None
    reasons: list[str] = []
    context: list[str] = []
    deciders: list[str] = []
    stop_reason: str | None = None
    stop = False
    for result in results:
        hook_id = result.hook.id
        if result.status == "blocking":
            if event in _EXIT_TWO_BLOCKS:
                reason = result.stderr or f"blocked by the hook {hook_id}"
                if event is HookEvent.PRE_TOOL_USE:
                    permission, permission_reason = _stronger(
                        (permission, permission_reason), ("deny", reason)
                    )
                else:
                    reasons.append(reason)
                deciders.append(hook_id)
            continue
        if result.status != "success":
            continue
        output = result.output
        if output is None:
            if event in _TEXT_CONTEXT_EVENTS and result.text:
                context.append(result.text)
            continue
        specific = output.get("hookSpecificOutput")
        specific = specific if isinstance(specific, Mapping) else {}
        if output.get("continue") is False:
            stop = True
            given = output.get("stopReason")
            stop_reason = stop_reason or (given if isinstance(given, str) and given else None)
            deciders.append(hook_id)
        if event is HookEvent.PRE_TOOL_USE:
            raw = specific.get("permissionDecision", output.get("decision"))
            decision = _PERMISSIONS.get(raw) if isinstance(raw, str) else None
            if decision is not None:
                given = specific.get("permissionDecisionReason", output.get("reason"))
                why = given if isinstance(given, str) and given else None
                permission, permission_reason = _stronger(
                    (permission, permission_reason), (decision, why)
                )
                deciders.append(hook_id)
            replacement = specific.get("updatedInput")
            if isinstance(replacement, Mapping) and updated is None:
                updated = replacement
                deciders.append(hook_id)
        elif event in _DECISION_BLOCKS and output.get("decision") == "block":
            given = output.get("reason")
            reasons.append(given if isinstance(given, str) and given else f"blocked by {hook_id}")
            deciders.append(hook_id)
        extra = specific.get("additionalContext")
        if event in _CONTEXT_EVENTS and isinstance(extra, str) and extra.strip():
            context.append(extra.strip())
    return HookOutcome(
        event=event,
        results=tuple(results),
        permission=permission,
        permission_reason=permission_reason,
        updated_input=updated,
        blocked=bool(reasons),
        reasons=tuple(reasons),
        context=tuple(context),
        stop=stop,
        stop_reason=stop_reason,
        deciders=tuple(dict.fromkeys(deciders)),
    )


def _shape_problem(event: HookEvent, output: Any) -> str | None:
    """Say why a parsed JSON answer does not fit the contract, if it does not."""
    if not isinstance(output, dict):
        return "its output is JSON but not an object"
    specific = output.get("hookSpecificOutput")
    if specific is None:
        return None
    if not isinstance(specific, dict):
        return "`hookSpecificOutput` is not an object"
    named = specific.get("hookEventName", event.value)
    if named != event.value:
        return f"`hookSpecificOutput` is for `{named}`, not `{event.value}`"
    if "updatedInput" in specific and not isinstance(specific["updatedInput"], dict):
        return "`updatedInput` is not an object"
    return None


def _stronger(
    current: tuple[PermissionDecision | None, str | None],
    new: tuple[PermissionDecision, str | None],
) -> tuple[PermissionDecision | None, str | None]:
    """Keep the stronger of two permission decisions (deny over ask over allow)."""
    decision, _ = current
    if decision is None or _RANK[new[0]] > _RANK[decision]:
        return new
    return current


def _short(text: str) -> str:
    return text if len(text) <= MESSAGE_CHARS else text[: MESSAGE_CHARS - 1] + "…"
