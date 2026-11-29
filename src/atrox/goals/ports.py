"""What the supervisor needs from the layers above and below, as protocols.

The supervisor (L5) cannot build sessions or sandboxes itself: only ``atrox.app``
constructs concrete implementations (``docs/ARCHITECTURE.md`` section 2, rule 5).
It receives them through these protocols:

* :class:`WorkRunner` runs one work session (``atrox.app.goalctl`` builds a full
  session through ``build_session``, with the goal tools, the per-session caps, the
  inherited taint and the same guardrails as an interactive session);
* :class:`SandboxOpener` gives the workspace's sandbox, for ``verify.sh``;
* :class:`GoalAudit` writes audit records (the hash-chained log of ``atrox.safety``);
* :class:`ProgressProbe` fingerprints the workspace, to tell sessions that changed
  something from those that did not.

Tests pass fakes (``atrox.goals.testing``).
"""

import asyncio
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Any, Final, Protocol

from atrox.core import GoalId
from atrox.goals.tools import GoalReport
from atrox.sandbox import ExecBackend

__all__ = [
    "GoalAudit",
    "ProgressProbe",
    "SandboxOpener",
    "SessionControls",
    "WorkOutcome",
    "WorkRequest",
    "WorkRunner",
]


@dataclass(frozen=True, slots=True)
class WorkRequest:
    """One work session to run.

    Attributes:
        goal_id: The goal.
        number: The session's number within the goal (1 for the first).
        prompt: The user message the session starts with (the rebuilt context).
        step_cap: Most model requests in the session.
        token_cap: Most tokens the session may use.
        time_cap_s: Longest the session may run.
        report: Where the goal tools record what the agent says.
        taint: The goal's sticky taint (``TaintSource.to_json``), if any: the
            session starts tainted with it.
    """

    goal_id: GoalId
    number: int
    prompt: str
    step_cap: int
    token_cap: int
    time_cap_s: float
    report: GoalReport
    taint: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class WorkOutcome:
    """How a work session ended.

    Attributes:
        session_id: The session.
        ended: How its turn ended (``TurnResult.reason``: ``completed``,
            ``step_limit``, ``interrupted``, ``error`` ...).
        text: The model's last answer.
        steps: Model requests made.
        tokens: Tokens used (prompt plus output).
        taint: The session's taint at the end (``TaintSource.to_json``), if any.
        error: What went wrong, when the session could not run or raised.
    """

    session_id: str
    ended: str
    text: str = ""
    steps: int = 0
    tokens: int = 0
    taint: Mapping[str, Any] | None = None
    error: str | None = None

    @property
    def completed(self) -> bool:
        """Whether the model ended the turn on its own."""
        return self.ended == "completed"


class SessionControls:
    """Lets the supervisor stop a running session it did not build itself.

    The runner calls :meth:`bind` with the session's id once the session has
    started, and stops the session's turn when :meth:`wait` returns (a request may
    come before the turn runs; the runner keeps trying until the turn has ended).
    """

    def __init__(self, *, on_started: Callable[[str], None] | None = None) -> None:
        """Create the controls.

        Args:
            on_started: Told the session id when the runner binds (the supervisor
                records it, so a crash report can name the session).
        """
        self._on_started: Final[Callable[[str], None] | None] = on_started
        self._pending: str | None = None
        self._asked: Final[asyncio.Event] = asyncio.Event()

    @property
    def pending(self) -> str | None:
        """The reason of the interrupt asked for, if any."""
        return self._pending

    def bind(self, session_id: str) -> None:
        """The runner's session has started with ``session_id``."""
        if self._on_started is not None:
            self._on_started(session_id)

    def interrupt(self, reason: str) -> None:
        """Ask for the session's turn to stop cleanly (it ends as ``interrupted``)."""
        if self._pending is None:
            self._pending = reason
        self._asked.set()

    async def wait(self) -> str:
        """Return the reason once an interrupt has been asked for."""
        await self._asked.wait()
        return self._pending or "interrupted"


class WorkRunner(Protocol):
    """Runs one work session of a goal to its end."""

    async def run(self, request: WorkRequest, controls: SessionControls) -> WorkOutcome:
        """Build a fresh session, run ``request.prompt`` as one turn, close it.

        Failures to start or run come back as an outcome with ``ended="error"``.

        Raises:
            asyncio.CancelledError: If the calling task is cancelled; the session
                has then been closed.
        """
        ...


class SandboxOpener(Protocol):
    """Gives the workspace's sandbox for the time of one verifier run."""

    def open(self) -> AbstractAsyncContextManager[ExecBackend]:
        """Return a context manager that yields a started backend.

        Raises:
            SandboxError: (on entering) If the sandbox cannot be started.
        """
        ...


class GoalAudit(Protocol):
    """Writes the goal's records into the audit log (blocking; called in a thread)."""

    def record(
        self,
        action: str,
        goal_id: GoalId,
        details: Mapping[str, Any],
        *,
        by_user: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Append one record.

        Args:
            action: Dotted name, e.g. ``goal.transition`` or ``goal.verified``.
            goal_id: The goal (the record's target).
            details: JSON data.
            by_user: Whether a person did it (otherwise the supervisor).
            session_id: The work session concerned, if any.
        """
        ...


class ProgressProbe(Protocol):
    """Fingerprints the workspace (blocking; called in a thread)."""

    def fingerprint(self) -> str:
        """Return a value that changes when the agent changed the work."""
        ...
