"""What the supervisor needs from the layers above and below, as protocols.

The supervisor (L5) cannot build sessions or sandboxes itself: only ``atrox.app``
constructs concrete implementations (``docs/ARCHITECTURE.md`` section 2, rule 5).
It receives them through these protocols:

* :class:`WorkRunner` runs one work session (``atrox.app.goalctl`` builds a full
  session through ``build_session``, with the goal tools, the per-session caps, the
  inherited taint and the same guardrails as an interactive session);
* :class:`VerifierHost` runs the pristine ``verify.sh`` in isolation (``atrox.app``
  uses a fresh container per run; :class:`~atrox.goals.verify.BackendVerifier` runs it
  in a given sandbox, for the host backend and for tests);
* :class:`HealthCheck` says whether the model server and the sandbox are back
  after an outage;
* :class:`GoalAudit` writes audit records (the hash-chained log of ``atrox.safety``);
* :class:`ProgressProbe` fingerprints the workspace, to tell sessions that changed
  something from those that did not;
* :class:`JobHost` looks at the goal's background jobs in the sandbox while the
  goal waits for one (``atrox.goals.jobs``, ``atrox.goals.wake``);
* :class:`Housekeeper` cleans up old traces, logs and snapshots between sessions
  when that is due (``atrox.app.hygiene``).

The model-server restart command is a :class:`~atrox.goals.watchdog.Restarter`.

Tests pass fakes (``atrox.goals.testing``).
"""

import asyncio
from collections.abc import Callable, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

from atrox.core import GoalId
from atrox.goals.jobs import GoalJobs, JobCheck, JobRegistry, JobsEnded, OwnedJob
from atrox.goals.record import VerifierRun
from atrox.goals.tools import GoalReport, WakeLimits
from atrox.sandbox import ExecBackend, JobId

__all__ = [
    "GoalAudit",
    "HealthCheck",
    "Housekeeper",
    "JobHost",
    "ProgressProbe",
    "SandboxOpener",
    "SessionControls",
    "VerifierHost",
    "VerifyRequest",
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
        limits: How long the session may send the goal to sleep or wait (the
            ``sleep`` and ``wait_for_job`` tools); ``None`` gives it neither.
        jobs: Records the session's background jobs as the goal's own, and says
            which to spare at its end (``atrox.app.parts.JobKeeper``).
        registry: The goal's job registry (``wait_for_job`` checks it).
        permission_mode: The goal file's ``permission_mode``, if it names one: the
            runner may only make the session stricter with it.
        waited: The job the goal was waiting for (``wait_for_job``) when this
            session was started, if it still runs: the only thing that may keep a
            sandbox container whose mounts are stale (``atrox.sandbox.StaleKeep``).
    """

    goal_id: GoalId
    number: int
    prompt: str
    step_cap: int
    token_cap: int
    time_cap_s: float
    report: GoalReport
    taint: Mapping[str, Any] | None = None
    limits: WakeLimits | None = None
    jobs: GoalJobs | None = None
    registry: JobRegistry | None = None
    permission_mode: str | None = None
    waited: OwnedJob | None = None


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
        infrastructure: Whether it failed because the model server or the sandbox
            was not there (an outage: no session is used up, nothing counts as a
            lack of progress, the supervisor waits for it to come back).
        pending_block: With an outage: why the goal must wait for the user once the
            outage is over (an approval request nobody could answer). The
            supervisor waits the outage out first, then blocks the goal.
    """

    session_id: str
    ended: str
    text: str = ""
    steps: int = 0
    tokens: int = 0
    taint: Mapping[str, Any] | None = None
    error: str | None = None
    infrastructure: bool = False
    pending_block: str | None = None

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

    def __init__(
        self,
        *,
        on_started: Callable[[str], None] | None = None,
        on_usage: Callable[[int], None] | None = None,
    ) -> None:
        """Create the controls.

        Args:
            on_started: Told the session id when the runner binds (the supervisor
                records it, so a crash report can name the session).
            on_usage: Told the tokens of every model response as it completes (the
                supervisor adds them to the goal and persists the total at once).
        """
        self._on_started: Final[Callable[[str], None] | None] = on_started
        self._on_usage: Final[Callable[[int], None] | None] = on_usage
        self._charged = 0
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

    @property
    def charged(self) -> int:
        """Tokens reported through :meth:`charge` so far."""
        return self._charged

    def charge(self, tokens: int) -> None:
        """Report the tokens of one model response (turn, subagent, compaction, handoff)."""
        if tokens <= 0:
            return
        self._charged += tokens
        if self._on_usage is not None:
            self._on_usage(tokens)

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


@dataclass(frozen=True, slots=True)
class VerifyRequest:
    """One run of a goal's pristine verifier.

    Attributes:
        goal_id: The goal.
        script: The approved ``verify.sh``.
        sha256: Its hash.
        timeout_s: How long it may run.
        network: Whether it may use the network (off unless the goal says so).
        scratch: A host directory of the goal's own (under the ATROX home) that a
            verifier may use. The Docker verifier does not: it sends the script into
            its container through standard input, since a bind mount of a deep host
            path fails on Docker Desktop for Windows.
    """

    goal_id: GoalId
    script: bytes
    sha256: str
    timeout_s: float
    network: bool
    scratch: Path


class VerifierHost(Protocol):
    """Runs a goal's verifier where nothing of the agent's can interfere."""

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        """Run ``request.script`` against the workspace and return the verdict.

        A failure of the infrastructure comes back as a result with ``error`` set
        (``VerifierResult.infrastructure_error``), never as an exception.
        """
        ...


class HealthCheck(Protocol):
    """Says whether what work sessions need (model server, sandbox) is there."""

    async def check(self, *, model: bool = True) -> str | None:
        """Return ``None`` when everything answers, else what does not (one line).

        Args:
            model: Whether the model server is needed too (not for the verifier).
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


class JobHost(Protocol):
    """Looks at background jobs in the workspace's sandbox (no model involved)."""

    async def check(self, job: OwnedJob) -> JobCheck:
        """Look at ``job`` once (by its recorded identity); a silent sandbox is ``UNREACHABLE``.

        Never raises for a failure of the sandbox.
        """
        ...

    async def end_all(self) -> JobsEnded:
        """Kill every process of the agent's user in the sandbox, sparing nothing.

        Never raises for a failure of the sandbox (``reached`` is then false).
        """
        ...

    async def output_tail(self, job_id: JobId, max_bytes: int) -> bytes:
        """The last ``max_bytes`` of the job's output (empty if there is none).

        Raises:
            SandboxError: If the sandbox does not answer.
        """
        ...


class Housekeeper(Protocol):
    """Cleans up what grows without bound (traces, logs, snapshots) when it is due."""

    async def tidy(self) -> str | None:
        """Clean up if the last clean-up is long enough ago (else do nothing).

        Returns:
            One line saying what was removed, or ``None`` when nothing was due or
            nothing had to go.
        """
        ...
