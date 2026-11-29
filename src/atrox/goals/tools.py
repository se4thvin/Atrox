"""The tools a work session of a goal gets: ``goal_complete`` and ``goal_blocked``.

They change nothing in the workspace (``read_only``; the policy lets them run
without asking, and their output is the harness's own words, so they do not taint).
They only record what the agent says in the session's :class:`GoalReport`, which
the supervisor reads when the session is over:

* ``goal_complete(summary)`` is a **claim**. The supervisor runs the pristine
  ``verify.sh`` after the session; only a pass completes the goal.
* ``goal_blocked(reason)`` says the agent cannot go on without the user (a missing
  credential, a decision only they can make). The goal waits in ``BLOCKED`` until
  the user resumes it, with an answer if they like.

Either way the result tells the model to finish its turn: the session ends there.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core import ToolResult, ToolSpec
from atrox.goals.record import WakeRecord
from atrox.sandbox import WORKSPACE_ROOT
from atrox.tools import BaseTool, ToolContext, ToolFailure

__all__ = [
    "GOAL_BLOCKED_TOOL",
    "GOAL_COMPLETE_TOOL",
    "GOAL_TOOL_NAMES",
    "GoalBlockedTool",
    "GoalCompleteTool",
    "GoalReport",
    "goal_tools",
]

GOAL_COMPLETE_TOOL: Final[str] = "goal_complete"
GOAL_BLOCKED_TOOL: Final[str] = "goal_blocked"
GOAL_TOOL_NAMES: Final[frozenset[str]] = frozenset({GOAL_COMPLETE_TOOL, GOAL_BLOCKED_TOOL})
_MAX_TEXT: Final[int] = 2000


@dataclass(slots=True)
class GoalReport:
    """What the agent told the supervisor during one work session.

    Attributes:
        claim: The summary of the latest ``goal_complete`` call, if any.
        blocked: The reason of the latest ``goal_blocked`` call, if any.
        wake: What the agent wants to sleep or wait for (the ``sleep`` and
            ``wait_for_job`` tools of issue #30 set it).
        calls: Every call, in order, as ``(tool, text)``.
    """

    claim: str | None = None
    blocked: str | None = None
    wake: WakeRecord | None = None
    calls: list[tuple[str, str]] = field(default_factory=list)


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


def goal_tools(report: GoalReport) -> tuple[BaseTool, ...]:
    """Return the goal tools of one work session, recording into ``report``."""
    return (GoalCompleteTool(report), GoalBlockedTool(report))
