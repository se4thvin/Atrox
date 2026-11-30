"""The tools a work session of a goal gets.

They change nothing in the workspace (``read_only``; the policy lets them run
without asking, and their output is the harness's own words, so they do not taint).
They only record what the agent says in the session's :class:`GoalReport`, which
the supervisor reads when the session is over:

* ``goal_complete(summary)`` is a **claim**. The supervisor runs the pristine
  ``verify.sh`` after the session; only a pass completes the goal.
* ``goal_blocked(reason)`` says the agent cannot go on without the user (a missing
  credential, a decision only they can make). The goal waits in ``BLOCKED`` until
  the user resumes it, with an answer if they like.

* ``sleep(duration_s | until, reason)`` ends the session and has the goal woken
  later (``SLEEPING``). The time is bounded by :class:`WakeLimits`: at most one
  maximal sleep, never past the goal's wall-clock deadline.
* ``wait_for_job(job_id, timeout_s)`` ends the session and has the goal woken when
  one of *its own* background jobs (``atrox.goals.jobs``: started with
  ``bash(..., run_in_background=true)`` in a session of this goal, recorded by
  the harness) ends, or at the timeout (``WAITING_ON_JOB``).

Each result tells the model to finish its turn: the session ends there (with its
handoff, as every session does). If it calls several, the supervisor takes a claim
first, then a block, then the latest sleep or wait.
"""

import asyncio
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core import ToolResult, ToolSpec
from atrox.events import format_ts
from atrox.goals.errors import GoalFileError
from atrox.goals.jobs import JobRegistry
from atrox.goals.record import WakeRecord
from atrox.goals.spec import format_duration
from atrox.sandbox import WORKSPACE_ROOT
from atrox.tools import BaseTool, ToolContext, ToolFailure

__all__ = [
    "GOAL_BLOCKED_TOOL",
    "GOAL_COMPLETE_TOOL",
    "GOAL_TOOL_NAMES",
    "JOB_WAKE",
    "SLEEP_TOOL",
    "TIMER_WAKE",
    "WAIT_FOR_JOB_TOOL",
    "GoalBlockedTool",
    "GoalCompleteTool",
    "GoalReport",
    "SleepTool",
    "WaitForJobTool",
    "WakeLimits",
    "goal_tools",
]

GOAL_COMPLETE_TOOL: Final[str] = "goal_complete"
GOAL_BLOCKED_TOOL: Final[str] = "goal_blocked"
SLEEP_TOOL: Final[str] = "sleep"
WAIT_FOR_JOB_TOOL: Final[str] = "wait_for_job"
GOAL_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {GOAL_COMPLETE_TOOL, GOAL_BLOCKED_TOOL, SLEEP_TOOL, WAIT_FOR_JOB_TOOL}
)
TIMER_WAKE: Final[str] = "timer"
"""``WakeRecord.kind`` of a ``sleep``."""
JOB_WAKE: Final[str] = "job"
"""``WakeRecord.kind`` of a ``wait_for_job``."""
_MAX_TEXT: Final[int] = 2000
_MAX_REASON: Final[int] = 500


@dataclass(slots=True)
class GoalReport:
    """What the agent told the supervisor during one work session.

    Attributes:
        claim: The summary of the latest ``goal_complete`` call, if any.
        blocked: The reason of the latest ``goal_blocked`` call, if any.
        wake: What the agent wants to sleep or wait for (the latest ``sleep`` or
            ``wait_for_job`` call).
        calls: Every call, in order, as ``(tool, text)``.
        sandbox: What the session's sandbox start did with a container whose
            mounts were stale, as ``("kept" | "rebuilt", line)`` (#116).
    """

    claim: str | None = None
    blocked: str | None = None
    wake: WakeRecord | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)
    sandbox: list[tuple[str, str]] = field(default_factory=list)


def _text_spec(name: str, description: str, argument: str, what: str) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": {argument: {"type": "string", "description": what}},
            "required": [argument],
            "additionalProperties": False,
        },
    )


_COMPLETE_SPEC: Final[ToolSpec] = _text_spec(
    GOAL_COMPLETE_TOOL,
    "Tell the goal supervisor that every success criterion of the goal is met. Call it "
    "only after you checked the criteria yourself. The supervisor then runs the goal's "
    "verifier; if it fails, the next session starts with its output. End your turn "
    "right after calling this.",
    "summary",
    "What you did and how you checked each criterion, briefly.",
)

_BLOCKED_SPEC: Final[ToolSpec] = _text_spec(
    GOAL_BLOCKED_TOOL,
    "Tell the goal supervisor that you cannot make progress without the user, e.g. a "
    "credential is missing or a decision only they can make. The goal waits until the "
    "user answers. Do not use it for problems you can solve yourself. End your turn "
    "right after calling this.",
    "reason",
    "What you need from the user, specifically.",
)


class _GoalTool(BaseTool):
    def __init__(self, spec: ToolSpec, report: GoalReport, argument: str) -> None:
        super().__init__(spec, read_only=True)
        self._report: Final[GoalReport] = report
        self._argument: Final[str] = argument

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """These tools touch no file."""
        del args, workspace_root
        return []

    def _text(self, args: Mapping[str, Any]) -> str:
        text = str(args.get(self._argument, "")).strip()
        if not text:
            raise ToolFailure(f"{self._argument} must not be empty")
        return text[:_MAX_TEXT]


class GoalCompleteTool(_GoalTool):
    """``goal_complete(summary)``: records a completion claim."""

    def __init__(self, report: GoalReport) -> None:
        """Create the tool; it records into ``report``."""
        super().__init__(_COMPLETE_SPEC, report, "summary")

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        summary = self._text(args)
        self._report.claim = summary
        self._report.calls.append((GOAL_COMPLETE_TOOL, summary))
        return ToolResult.ok(
            "Recorded. The supervisor will run the verifier after this session. "
            "Finish your turn now with a one-line summary."
        )


class GoalBlockedTool(_GoalTool):
    """``goal_blocked(reason)``: records that the agent needs the user."""

    def __init__(self, report: GoalReport) -> None:
        """Create the tool; it records into ``report``."""
        super().__init__(_BLOCKED_SPEC, report, "reason")

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        del ctx
        reason = self._text(args)
        self._report.blocked = reason
        self._report.calls.append((GOAL_BLOCKED_TOOL, reason))
        return ToolResult.ok(
            "Recorded. The goal waits for the user. Finish your turn now with a one-line "
            "summary of what you need."
        )


@dataclass(frozen=True, slots=True)
class WakeLimits:
    """How long a work session may send its goal to sleep or wait.

    Attributes:
        deadline: When the goal's wall-clock budget runs out; no wake is later.
        max_sleep_s: The longest single ``sleep``.
        max_wait_s: The longest single ``wait_for_job``.
        default_wait_s: The timeout of a ``wait_for_job`` that names none.
    """

    deadline: datetime
    max_sleep_s: float
    max_wait_s: float
    default_wait_s: float


_SLEEP_SPEC: Final[ToolSpec] = ToolSpec(
    name=SLEEP_TOOL,
    description=(
        "End this work session and have the goal supervisor wake the goal later, in a "
        "fresh session, without spending anything while it sleeps. Use it when nothing "
        "useful can be done until some time has passed (a rate limit resets, a service "
        "comes up). Give either duration_s or until. To wait for a background job, use "
        "wait_for_job instead. The sleep is cut to the goal's limits. End your turn "
        "right after calling this."
    ),
    parameters={
        "type": "object",
        "properties": {
            "duration_s": {"type": "number", "description": "How many seconds to sleep."},
            "until": {
                "type": "string",
                "description": "When to wake, as an ISO 8601 time with a time zone, e.g. "
                "2026-01-02T06:00:00Z.",
            },
            "reason": {
                "type": "string",
                "description": "Why you sleep and what to do when you wake (the next "
                "session reads it).",
            },
        },
        "required": ["reason"],
        "additionalProperties": False,
    },
)

_WAIT_SPEC: Final[ToolSpec] = ToolSpec(
    name=WAIT_FOR_JOB_TOOL,
    description=(
        "End this work session and have the goal supervisor wake the goal, in a fresh "
        "session, when a background job of this goal finishes (one started with bash and "
        "run_in_background=true in this goal). The next session gets its exit code and "
        "the end of its output. Nothing is spent while it waits. End your turn right "
        "after calling this."
    ),
    parameters={
        "type": "object",
        "properties": {
            "job_id": {"type": "string", "description": "The job, e.g. job-01J..."},
            "timeout_s": {
                "type": "number",
                "description": "Wake up after this many seconds even if the job still "
                "runs (it keeps running). Cut to the goal's limits.",
            },
            "reason": {
                "type": "string",
                "description": "What the job does and what to do with its result.",
            },
        },
        "required": ["job_id"],
        "additionalProperties": False,
    },
)


def _seconds(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolFailure(f"{name} must be a number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ToolFailure(f"{name} must be a positive number of seconds")
    return seconds


def _bounded(now: datetime, wanted: datetime, limit_s: float, deadline: datetime) -> datetime:
    return min(wanted, now + timedelta(seconds=limit_s), deadline)


def _cut_note(wanted: datetime, at: datetime, limits: WakeLimits) -> str:
    if at >= wanted:
        return ""
    if at >= limits.deadline:
        return " (cut to the goal's wall-clock deadline)"
    return " (cut to the longest single wait)"


def _until(text: str) -> datetime:
    try:
        wanted = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        raise ToolFailure("until must be an ISO 8601 time, e.g. 2026-01-02T06:00:00Z") from None
    if wanted.tzinfo is None:
        raise ToolFailure("until needs a time zone, e.g. a trailing Z for UTC")
    return wanted


class SleepTool(_GoalTool):
    """``sleep(duration_s | until, reason)``: records a timer wake."""

    def __init__(self, report: GoalReport, limits: WakeLimits) -> None:
        """Create the tool; it records into ``report`` within ``limits``."""
        super().__init__(_SLEEP_SPEC, report, "reason")
        self._limits: Final[WakeLimits] = limits

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        reason = self._text(args)[:_MAX_REASON]
        now = ctx.clock.now()
        has_duration, has_until = "duration_s" in args, "until" in args
        if has_duration == has_until:
            raise ToolFailure("give exactly one of duration_s and until")
        if has_duration:
            wanted = now + timedelta(seconds=_seconds(args["duration_s"], "duration_s"))
        else:
            wanted = _until(str(args["until"]))
        if wanted <= now:
            raise ToolFailure("the wake time must be in the future")
        limits = self._limits
        if limits.deadline <= now:
            raise ToolFailure("the goal's wall-clock budget is used up; there is no time to sleep")
        at = _bounded(now, wanted, limits.max_sleep_s, limits.deadline)
        self._report.wake = WakeRecord(
            TIMER_WAKE, at=format_ts(at), reason=reason, since=format_ts(now)
        )
        self._report.calls.append((SLEEP_TOOL, reason))
        seconds = max(1, int((at - now).total_seconds()))
        return ToolResult.ok(
            f"Recorded. The goal sleeps until {format_ts(at)} (about "
            f"{format_duration(seconds)}){_cut_note(wanted, at, limits)}; a fresh session "
            "starts then. Finish your turn now with a one-line summary."
        )


class WaitForJobTool(_GoalTool):
    """``wait_for_job(job_id, timeout_s)``: records a wait for one of the goal's jobs."""

    def __init__(self, report: GoalReport, limits: WakeLimits, registry: JobRegistry) -> None:
        """Create the tool; it records into ``report``; only jobs in ``registry`` count."""
        super().__init__(_WAIT_SPEC, report, "job_id")
        self._limits: Final[WakeLimits] = limits
        self._registry: Final[JobRegistry] = registry

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        job_id = self._text(args)
        try:
            owned = await asyncio.to_thread(self._registry.get, job_id)
        except GoalFileError as exc:
            raise ToolFailure(f"the goal's job registry cannot be read: {exc}") from exc
        if owned is None:
            raise ToolFailure(
                f"{job_id} is not a background job of this goal. Only jobs started with "
                "bash and run_in_background=true in this goal's sessions can be waited for."
            )
        limits = self._limits
        now = ctx.clock.now()
        if limits.deadline <= now:
            raise ToolFailure("the goal's wall-clock budget is used up; there is no time to wait")
        timeout = (
            _seconds(args["timeout_s"], "timeout_s")
            if "timeout_s" in args
            else limits.default_wait_s
        )
        wanted = now + timedelta(seconds=timeout)
        at = _bounded(now, wanted, limits.max_wait_s, limits.deadline)
        reason = str(args.get("reason") or "").strip()[:_MAX_REASON] or f"waiting for {job_id}"
        self._report.wake = WakeRecord(
            JOB_WAKE, at=format_ts(at), job_id=job_id, reason=reason, since=format_ts(now)
        )
        self._report.calls.append((WAIT_FOR_JOB_TOOL, job_id))
        return ToolResult.ok(
            f"Recorded. The goal waits for {job_id} (`{owned.command[:120]}`), at most until "
            f"{format_ts(at)}{_cut_note(wanted, at, limits)}; a fresh session starts when it "
            "ends, with its exit code and the end of its output. Finish your turn now with a "
            "one-line summary."
        )


def goal_tools(
    report: GoalReport,
    *,
    limits: WakeLimits | None = None,
    jobs: JobRegistry | None = None,
) -> tuple[BaseTool, ...]:
    """Return the goal tools of one work session, recording into ``report``.

    ``sleep`` comes with ``limits``; ``wait_for_job`` with ``limits`` and ``jobs``
    (the goal's job registry).
    """
    tools: list[BaseTool] = [GoalCompleteTool(report), GoalBlockedTool(report)]
    if limits is not None:
        tools.append(SleepTool(report, limits))
        if jobs is not None:
            tools.append(WaitForJobTool(report, limits, jobs))
    return tuple(tools)
