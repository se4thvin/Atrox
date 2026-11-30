"""The goal supervisor: runs work sessions until the verifier says the goal is done.

One :class:`GoalSupervisor` drives one goal (``atrox goal start|resume``, or the
TUI's ``/goal start``). It holds the goal's run lock, so two supervisors never run
the same goal, and takes up the goal in whatever state the state file has:

``ACTIVE``
    The checkpoint between sessions. Budgets are checked (sessions, tokens,
    wall-clock: any one used up -> ``FAILED``, which ``atrox goal extend`` can
    reopen), then the no-progress counter
    (``no_progress_sessions`` sessions in a row that changed nothing -> ``BLOCKED``),
    then the workspace copy of the definition is compared with the approved one
    (a difference is reported and undone; the pristine copy is what counts). Then
    the next session starts: -> ``WORKING``.
``WORKING``
    A fresh session runs the prompt of :func:`~atrox.goals.prompt.build_prompt`
    through the :class:`~atrox.goals.ports.WorkRunner`, with the goal's step cap
    and what is left of its token and time budgets as the session's caps. When it
    ends, its tokens are added up, its taint is kept (sticky), the workspace is
    fingerprinted, and what the agent said decides the next state:
    ``goal_blocked`` -> ``BLOCKED``; ``goal_complete`` (or a last answer that
    plainly says the goal is complete) -> ``VERIFYING``; ``sleep`` -> ``SLEEPING``,
    ``wait_for_job`` -> ``WAITING_ON_JOB`` (the wake record is persisted with the
    transition); otherwise -> ``ACTIVE``. The session's background jobs are the
    goal's own (``atrox.goals.jobs``): recorded on the host, spared when the
    session ends.
    Found in ``WORKING`` at start-up, the previous process died mid-session: the
    session counts as used, without progress, and the goal goes back to ``ACTIVE``.
``VERIFYING``
    The pristine ``verify.sh`` runs through the :class:`~atrox.goals.ports.
    VerifierHost` (a fresh one-off container; ``atrox.goals.verify``). Pass ->
    ``COMPLETED``. Fail -> ``ACTIVE``, and the next session's prompt carries the
    output. Could not run at all (the sandbox is down) -> an outage, see below.
    A goal without a verifier cannot complete on its own: a claim -> ``BLOCKED``
    until a person confirms (``atrox goal confirm``). Found in ``VERIFYING`` at
    start-up, the verifier simply runs again.
``SLEEPING`` / ``WAITING_ON_JOB``
    The wake condition of the persisted wake record is awaited (``atrox.goals.
    wake``): the timer, or the job polled in the sandbox (done, lost, or the
    wait's timeout). No model request is made meanwhile. Then the wall-clock
    budget is checked (used up -> ``FAILED``) and a fresh session starts
    (-> ``WORKING``) whose prompt says why it was woken, with the job's exit code
    and the end of its output. ``atrox goal wake`` (:meth:`GoalSupervisor.
    request_wake`, or a ``wake`` in ``control.json``) wakes it early. Found in one
    of these states at start-up (a crash, a reboot), the same wait is taken up
    again: a job that still runs is watched on, one whose container is gone
    wakes the goal with a reason that says the job was lost.

**Outages are not the agent's fault.** A session that ends because the model
server or the sandbox is not there (``WorkOutcome.infrastructure``), or a verifier
that cannot start, does not use up a session and does not count as a session
without progress. The goal records the outage (``outage`` in the state file, so a
restart keeps waiting) and the supervisor waits, with exponential back-off
between health checks (:class:`~atrox.goals.ports.HealthCheck`, paced by the
:class:`~atrox.goals.watchdog.Watchdog`), publishing a
``goal.waiting_for_infrastructure`` warning before each wait and
``goal.infrastructure_back`` at the end, until everything answers again or the
wall-clock budget runs out (``FAILED``, which ``atrox goal extend`` can reopen).
A verifier that could not run (Docker, a mount, staging the script: an
infrastructure error, ``VerifierResult.error``) is not a failed verification
either: the goal stays ``VERIFYING`` and the verifier runs again after the wait,
and each further infrastructure error in a row doubles the first wait (up to
``[watchdog] max_wait_s``), so a health check that answers while the verifier
still cannot run never makes it a tight loop. After ``max_verifier_errors`` such
errors in a row (``[watchdog] max_verifier_errors``, 5 by default) the goal is
``BLOCKED`` with the last error, for a person to look at (a workspace uid 1000
cannot read, for instance, which no session can repair). The count is kept in the
state file (``infra_failures``), so a restart does not reset it; a verdict (pass
or fail) and ``atrox goal resume`` do.
With a :class:`~atrox.goals.watchdog.Restarter` (the user's own restart command,
``[watchdog] restart_command``; never by default) a model server that stays away
is restarted after a few failed checks (``goal.model_restart``,
``goal.model_restarted`` / ``goal.model_restart_failed`` / ``goal.model_restart_skipped``).

**The run lock cannot go stale.** It is an operating-system lock
(:class:`~atrox.core.FileLock`), released by the system when the holder dies,
however it dies; a second supervisor fails to take it while the first lives. Next
to it, ``run.owner`` names the holder (process id, host, since when) for ``atrox
goal status``; a ``run.owner`` whose lock nobody holds is left over from a crash and
is replaced (or removed by ``atrox gc``).

**Housekeeping.** With a :class:`~atrox.goals.ports.Housekeeper` the supervisor
asks for the clean-up of old traces, logs and snapshots at every checkpoint (the
housekeeper itself decides whether one is due; ``atrox.app.hygiene``).
Tokens are charged to the goal as each model response completes (the turn's, the
explore helper's, compaction and handoff requests alike) and persisted at once,
so a crash or a hard stop loses none of the spend.

Requests from the user (:meth:`GoalSupervisor.request_pause`,
:meth:`~GoalSupervisor.request_cancel`, or a ``control.json`` left by another
process, checked every couple of seconds) take effect at once: a running session is
interrupted cleanly (its turn ends as ``interrupted``, the handoff is written), a
sleep is cut short, a running verifier is stopped for a cancel; a pause during
verification takes effect when the verifier is done.

**Taint is sticky across the goal's sessions.** Each session starts from a fresh
context, but a session that read untrusted content may have written what it read
into the workspace, which later sessions read as trusted. So once any session of a
goal is tainted, every later session of it starts tainted (gated as usual, memory
writes to the inbox) until the goal ends. Starting a *new* goal starts clean.

Everything that waits uses the :class:`~atrox.core.Clock`, so tests drive hours of
supervision with a ``FakeClock``. Cancelling :meth:`GoalSupervisor.run` (a hard
stop) closes the running session and leaves the state file as it is, which is
exactly the crash case ``resume`` handles.
"""

import asyncio
import contextlib
import hashlib
import re
from collections.abc import Awaitable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from enum import Enum
from types import MappingProxyType
from typing import Any, Final, TypeVar

from atrox.core import AtroxError, Clock, GoalId, StateMachine, run_blocking
from atrox.events import GoalEnded, GoalStarted, GoalVerified, Subscription, format_ts
from atrox.goals.ending import JOB_STOPPING_STATES, stop_goal_jobs
from atrox.goals.errors import GoalBusyError, GoalError, GoalFileError, WorkspaceBusyError
from atrox.goals.jobs import GoalJobs, JobRegistry, JobSeen, OwnedJob
from atrox.goals.keeper import GoalKeeper, parse_ts
from atrox.goals.ports import (
    GoalAudit,
    HealthCheck,
    Housekeeper,
    JobHost,
    ProgressProbe,
    SessionControls,
    VerifierHost,
    VerifyRequest,
    WorkOutcome,
    WorkRequest,
    WorkRunner,
)
from atrox.goals.prompt import BudgetLeft, build_prompt, read_context
from atrox.goals.record import Claim, GoalRecord, SessionEntry, VerifierRun, WakeRecord
from atrox.goals.spec import GoalSpec, definition_digest
from atrox.goals.states import ENDED_STATES, RUNNABLE_STATES, GoalState
from atrox.goals.store import GoalStore, take_lock
from atrox.goals.tools import JOB_WAKE, TIMER_WAKE, GoalReport, WakeLimits
from atrox.goals.wake import ClockWakes, Wake, WakeSettings, WakeSource
from atrox.goals.watchdog import NoticeKind, Restarter, Watchdog, WatchdogNotice, WatchdogSettings
from atrox.memory import AgentDir

__all__ = [
    "CANCEL",
    "CONTROL_REQUEST_TRANSITIONS",
    "PAUSE",
    "WAKE",
    "ControlRequest",
    "GoalSupervisor",
    "SupervisorSettings",
    "claims_completion",
    "new_control_request",
]

PAUSE: Final[str] = "pause"
CANCEL: Final[str] = "cancel"
WAKE: Final[str] = "wake"
_IDLE: Final[frozenset[GoalState]] = frozenset({GoalState.SLEEPING, GoalState.WAITING_ON_JOB})


class ControlRequest(Enum):
    """The user's request waiting for the supervisor to carry it out.

    One at a time, and a cancel wins: a pause asked for while a cancel waits is
    dropped (a cancel is never weakened to a pause), a cancel replaces a waiting
    pause. Carried out, or dropped as moot (the goal ended, or is in the target
    state already), the request is gone again. The values are the request kinds
    of ``control.json`` (:data:`PAUSE`, :data:`CANCEL`).
    """

    NONE = "none"
    """Nothing is asked for."""
    PAUSE = "pause"
    """A pause waits (until the goal can be paused: not while it verifies)."""
    CANCEL = "cancel"
    """A cancel waits; it also stops a running verifier."""


CONTROL_REQUEST_TRANSITIONS: Final[Mapping[ControlRequest, frozenset[ControlRequest]]] = {
    ControlRequest.NONE: frozenset({ControlRequest.PAUSE, ControlRequest.CANCEL}),
    ControlRequest.PAUSE: frozenset({ControlRequest.CANCEL, ControlRequest.NONE}),
    ControlRequest.CANCEL: frozenset({ControlRequest.NONE}),
}
"""Legal moves of :class:`ControlRequest`; a second pause only updates the reason."""


def new_control_request() -> StateMachine[ControlRequest]:
    """A fresh machine for a supervisor's control requests, in ``NONE``."""
    return StateMachine(ControlRequest.NONE, CONTROL_REQUEST_TRANSITIONS, name="goal_control")


_T = TypeVar("_T")
_ERROR_ENDS: Final[frozenset[str]] = frozenset({"error"})
_OUTAGE: Final[str] = "outage"
_COMPLETION: Final[re.Pattern[str]] = re.compile(
    r"\b(?:the\s+)?(?:goal|task|objective)\s+(?:is\s+)?(?:now\s+)?"
    r"(?:complete|completed|done|achieved|accomplished)\b"
    r"|\ball\s+(?:the\s+|of\s+the\s+)?(?:success\s+)?criteria\s+(?:are\s+)?(?:now\s+)?"
    r"(?:met|satisfied|fulfilled)\b",
    re.IGNORECASE,
)
_NEGATED: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|n't|never|almost|nearly|partially|until)\b[^.\n]{0,40}$", re.IGNORECASE
)


def claims_completion(text: str) -> bool:
    """Whether a session's last answer plainly says the goal is complete.

    The end-of-session heuristic for agents that forget ``goal_complete``: a claim
    found here is verified like any other, so a false positive costs one verifier
    run and nothing else.
    """
    for match in _COMPLETION.finditer(text):
        before = text[max(0, match.start() - 60) : match.start()]
        if _NEGATED.search(before) is None:
            return True
    return False


@dataclass(frozen=True, slots=True)
class SupervisorSettings:
    """How the supervisor paces itself.

    Attributes:
        control_poll_s: How often ``control.json`` is checked for a request from
            another process.
        session_grace_s: How long a session may overrun the time left before the
            supervisor interrupts it (the engine's own time cap normally ends it).
        error_backoff_s: Wait after a session that failed, doubled for each further
            failure in a row; also the first wait during an outage of the model
            server or the sandbox (then doubled between health checks).
        max_backoff_s: The longest such wait.
        memory: Whether work sessions have the memory tools (for the prompt).
        max_sleep_s: The longest single ``sleep`` (never past the deadline).
        max_job_wait_s: The longest single ``wait_for_job``.
        job_wait_s: The timeout of a ``wait_for_job`` that names none.
        job_poll_s: Seconds between two looks at a job the goal waits for.
        restart_after: Failed health checks in a row before the model server is
            restarted (only with a restarter).
        max_restarts: Restarts per outage.
        restart_grace_s: The wait after a restart before the next health check.
        max_verifier_errors: Verifier infrastructure errors in a row before the
            goal is blocked.
    """

    control_poll_s: float = 2.0
    session_grace_s: float = 120.0
    error_backoff_s: float = 30.0
    max_backoff_s: float = 600.0
    memory: bool = True
    max_sleep_s: float = 6 * 3600.0
    max_job_wait_s: float = 24 * 3600.0
    job_wait_s: float = 2 * 3600.0
    job_poll_s: float = 15.0
    restart_after: int = 2
    max_restarts: int = 3
    restart_grace_s: float = 30.0
    max_verifier_errors: int = 5

    @property
    def watchdog(self) -> WatchdogSettings:
        """The watchdog's pacing during an outage."""
        return WatchdogSettings(
            first_wait_s=self.error_backoff_s,
            max_wait_s=self.max_backoff_s,
            restart_after=self.restart_after,
            max_restarts=self.max_restarts,
            restart_grace_s=self.restart_grace_s,
        )


class GoalSupervisor:
    """Runs one goal through its state machine; see the module docstring."""

    def __init__(  # noqa: PLR0913 - the collaborators of one supervisor
        self,
        goal_id: GoalId,
        *,
        store: GoalStore,
        runner: WorkRunner,
        verifier: VerifierHost,
        clock: Clock,
        audit: GoalAudit | None = None,
        probe: ProgressProbe | None = None,
        health: HealthCheck | None = None,
        wakes: WakeSource | None = None,
        settings: SupervisorSettings | None = None,
        jobs: JobHost | None = None,
        restarter: Restarter | None = None,
        housekeeper: Housekeeper | None = None,
    ) -> None:
        """Prepare to run ``goal_id``; nothing is read until :meth:`run`.

        Args:
            goal_id: The goal.
            store: Its files.
            runner: Runs work sessions.
            verifier: Runs the pristine ``verify.sh`` in isolation.
            clock: Time and sleep.
            audit: Writes the audit records; ``None`` writes none.
            probe: Fingerprints the workspace; ``None`` counts every session that
                ended on its own as progress.
            health: Says when the model server and the sandbox are back after an
                outage; ``None`` takes them as back after each wait.
            wakes: Wake conditions of sleeping goals; default :class:`ClockWakes`
                over ``jobs``.
            settings: Pacing.
            jobs: Looks at the goal's background jobs in the sandbox; ``None``
                ends a job wait at once (nothing to watch it with).
            restarter: Restarts the model server during an outage; ``None`` (the
                default) only waits.
            housekeeper: Cleans up old traces and logs between sessions; ``None``
                does none.
        """
        self.goal_id: Final[GoalId] = goal_id
        self._store: Final[GoalStore] = store
        self._runner: Final[WorkRunner] = runner
        self._verifier: Final[VerifierHost] = verifier
        self._health: Final[HealthCheck | None] = health
        self._clock: Final[Clock] = clock
        self._audit: Final[GoalAudit | None] = audit
        self._probe: Final[ProgressProbe | None] = probe
        self._settings: Final[SupervisorSettings] = (
            settings if settings is not None else SupervisorSettings()
        )
        self._registry: Final[JobRegistry] = store.job_registry(goal_id)
        self._wakes: Final[WakeSource] = (
            wakes
            if wakes is not None
            else ClockWakes(
                clock,
                jobs=jobs,
                registry=self._registry,
                settings=WakeSettings(poll_s=self._settings.job_poll_s),
            )
        )
        self._woken: Final[asyncio.Event] = asyncio.Event()
        self._wake_reason: str | None = None
        self._jobs: Final[JobHost | None] = jobs
        self._restarter: Final[Restarter | None] = restarter
        self._housekeeper: Final[Housekeeper | None] = housekeeper
        # The pause option: whether the jobs survive the next stop (read when the
        # goal reaches a job-stopping state, then reset).
        self._keep_jobs = False
        self._keeper: GoalKeeper | None = None
        # The waiting request (its phase) and why it was asked for (data).
        self._request: Final[StateMachine[ControlRequest]] = new_control_request()
        self._request_reason = ""
        # Wakes `_until_request` when a request arrives.
        self._signal: Final[asyncio.Event] = asyncio.Event()
        self._controls: SessionControls | None = None

    # --- inspection and requests --------------------------------------------------------

    @property
    def state(self) -> GoalState | None:
        """The goal's state while :meth:`run` runs (``None`` before)."""
        return self._keeper.state if self._keeper is not None else None

    @property
    def keeper(self) -> GoalKeeper | None:
        """The goal's keeper while :meth:`run` runs."""
        return self._keeper

    def subscribe(self, *, name: str = "goal watcher") -> Subscription:
        """Subscribe to the goal's event stream (only while :meth:`run` runs).

        Raises:
            GoalError: If the supervisor has not started yet.
        """
        if self._keeper is None:
            raise GoalError("the supervisor has not started")
        return self._keeper.bus.subscribe(name=name)

    def request_pause(self, reason: str = "paused by the user", *, keep_jobs: bool = False) -> None:
        """Pause the goal as soon as possible (a running session is interrupted).

        The goal's background jobs are stopped, unless ``keep_jobs``.
        """
        if self._request.state is not ControlRequest.CANCEL:
            self._keep_jobs = keep_jobs
        self._ask(PAUSE, reason)

    def request_cancel(self, reason: str = "cancelled by the user") -> None:
        """Cancel the goal as soon as possible (a running session is interrupted)."""
        self._ask(CANCEL, reason)

    def request_wake(self, reason: str = "woken early by the user") -> bool:
        """Cut a sleep or a wait for a job short: a fresh session starts at once.

        Returns:
            Whether the goal was sleeping or waiting (otherwise nothing happens).
        """
        if self.state not in _IDLE:
            return False
        self._wake_reason = reason
        self._woken.set()
        return True

    def _ask(self, kind: str, reason: str) -> None:
        if self._request.state is ControlRequest.CANCEL:
            return  # a cancel is not weakened to a pause
        wanted = ControlRequest.CANCEL if kind == CANCEL else ControlRequest.PAUSE
        if self._request.state is not wanted:
            self._request.transition(wanted, reason=reason)
        self._request_reason = reason
        self._signal.set()
        controls = self._controls
        if controls is not None:
            controls.interrupt(reason)

    # --- running ------------------------------------------------------------------------

    async def run(self) -> GoalState:
        """Run the goal until it completes, fails, is blocked, paused or cancelled.

        Returns:
            The state the goal is left in.

        Raises:
            GoalBusyError: If another supervisor runs the goal.
            GoalNotFoundError: If the goal has no state file.
            GoalFileError: If its files are damaged.
            GoalError: If the goal is still a draft (approve and start it first).
        """
        lock = self._store.run_lock(self.goal_id)
        if not await take_lock(lock):
            raise GoalBusyError(f"{self.goal_id} is already running in another process")
        workspace = self._store.workspace_lock()
        if not await take_lock(workspace):
            lock.release()
            other = self._store.active_goal() or "another goal"
            raise WorkspaceBusyError(
                f"{other} is running in this workspace: one goal at a time (pause it first)"
            )
        try:
            await run_blocking(self._claim)
            record = self._store.load_record(self.goal_id)
            spec, _ = self._store.pristine(self.goal_id)
            keeper = GoalKeeper(self._store, record, spec, clock=self._clock, audit=self._audit)
            if keeper.state is GoalState.DRAFT:
                raise GoalError(f"{self.goal_id} is a draft: start it with `atrox goal start`")
            self._keeper = keeper
            # A request left for a supervisor that has gone since is stale.
            await run_blocking(self._store.clear_request, self.goal_id)
            keeper.publish(
                GoalStarted(goal_id=self.goal_id, objective=spec.title, status=keeper.state.value)
            )
            poller = asyncio.create_task(self._poll_control(), name=f"goal-control-{self.goal_id}")
            try:
                await self._loop(keeper)
            finally:
                poller.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await poller
                if keeper.state in RUNNABLE_STATES:
                    keeper.publish(
                        GoalEnded(
                            goal_id=self.goal_id,
                            outcome="stopped",
                            detail="the supervisor stopped; `atrox goal resume` carries on",
                        )
                    )
                elif keeper.state not in ENDED_STATES:
                    keeper.publish(
                        GoalEnded(
                            goal_id=self.goal_id,
                            outcome=keeper.state.value,
                            detail=keeper.record.reason,
                        )
                    )
                await keeper.flush()
                keeper.close()
            return keeper.state
        finally:
            self._store.clear_owner(self.goal_id)
            workspace.release()
            lock.release()

    def _claim(self) -> None:
        """Say that this supervisor runs the goal: ``active``, ``run.owner``, ``workspace.json``."""
        self._store.mark_active(self.goal_id)
        with contextlib.suppress(OSError):
            self._store.write_owner(self.goal_id, format_ts(self._clock.now()))
            self._store.remember_workspace()

    async def _loop(self, keeper: GoalKeeper) -> None:
        seen = keeper.state
        while True:
            state = keeper.state
            if state is not seen:
                seen = state
                await self._jobs_stop(keeper)
            if await self._apply_request(keeper):
                continue
            if state not in RUNNABLE_STATES:
                return
            if state is GoalState.ACTIVE:
                await self._checkpoint(keeper)
            elif state is GoalState.WORKING:
                await self._recover_session(keeper)
            elif state is GoalState.VERIFYING:
                await self._verify(keeper)
            else:
                await self._sleep(keeper)

    async def _age_out(self, keeper: GoalKeeper, *, keep: str | None) -> None:
        """Drop the jobs whose leader is gone from the registry (``keep``: being waited for)."""
        host = self._jobs
        if host is None:
            return
        try:
            owned = await asyncio.to_thread(self._registry.running)
        except GoalFileError:
            return
        for job in owned:
            if job.job_id == keep:
                continue
            check = await host.check(job)
            if check.seen in (JobSeen.DONE, JobSeen.LOST):
                with contextlib.suppress(GoalFileError, OSError):
                    await asyncio.to_thread(self._registry.remove, job.job_id)

    async def _jobs_stop(self, keeper: GoalKeeper) -> None:
        """The goal just stopped: end its background jobs (a pause may keep them)."""
        state = keeper.state
        if state not in JOB_STOPPING_STATES:
            return
        keep = state is GoalState.PAUSED and self._keep_jobs
        self._keep_jobs = False
        if not keep:
            await stop_goal_jobs(keeper, self._registry, self._jobs)

    async def _apply_request(self, keeper: GoalKeeper) -> bool:
        """Carry out a waiting request if the goal can take it now; return if it moved."""
        kind, reason = self._request.state, self._request_reason
        if kind is ControlRequest.NONE:
            return False
        target = GoalState.CANCELLED if kind is ControlRequest.CANCEL else GoalState.PAUSED
        if keeper.state in ENDED_STATES or keeper.state is target:
            self._request.transition(ControlRequest.NONE, reason="moot")
            return False
        if not keeper.machine.can(target):
            return False  # e.g. a pause while verifying: applied after the verifier
        self._request.transition(ControlRequest.NONE, reason="carried out")
        self._signal.clear()
        if keeper.state is GoalState.WORKING and keeper.record.current_session is not None:
            keeper.record.add_session(
                SessionEntry(
                    keeper.record.current_session,
                    "interrupted",
                    tokens=keeper.record.current_tokens,
                )
            )
            keeper.record.current_session = None
            keeper.record.current_tokens = 0
        keeper.record.wake = None if target is GoalState.CANCELLED else keeper.record.wake
        await keeper.move(target, reason, by_user=True)
        return True

    # --- ACTIVE: the checkpoint between sessions ----------------------------------------

    async def _checkpoint(self, keeper: GoalKeeper) -> None:
        record, budgets = keeper.record, keeper.spec.budgets
        exhausted = self._exhausted(keeper)
        if exhausted is not None:
            record.failure = "budget"
            await keeper.move(GoalState.FAILED, exhausted)
            return
        if record.outage is not None:
            await self._wait_for_infrastructure(keeper, model=True)
            return  # the loop checks the budgets (and requests) again
        if record.pending_block is not None:
            # A request nobody could answer, in the session an outage cut short:
            # the outage is over, now the goal waits for the user.
            reason = record.pending_block
            record.pending_block = None
            record.blocked_reason = reason
            await keeper.move(GoalState.BLOCKED, f"the agent needs the user: {reason}")
            return
        if record.no_progress >= budgets.no_progress_sessions:
            reason = (
                f"{record.no_progress} sessions in a row made no progress; "
                "resume the goal with a hint (`atrox goal resume ID --message ...`)"
            )
            record.blocked_reason = reason
            await keeper.move(GoalState.BLOCKED, reason)
            return
        await self._backoff(keeper)
        if self._request.state is not ControlRequest.NONE:
            return
        await self._tidy(keeper)
        await self._work(keeper, wake=None)

    async def _tidy(self, keeper: GoalKeeper) -> None:
        """Let the housekeeper clean up if it is due (never fails the goal)."""
        housekeeper = self._housekeeper
        if housekeeper is None:
            return
        try:
            done = await housekeeper.tidy()
        except (AtroxError, OSError) as exc:
            keeper.warn("goal.housekeeping_failed", f"the clean-up failed: {exc}")
            return
        if done:
            keeper.warn("goal.housekeeping", done)

    async def _wait_for_infrastructure(
        self, keeper: GoalKeeper, *, model: bool, first_wait_s: float | None = None
    ) -> None:
        """Wait with back-off and health checks until the outage is over.

        Returns early on a request, or when the wall-clock budget runs out (the
        caller's next budget check then fails the goal). Nothing counts against
        the session budget or as a lack of progress while it waits.
        ``first_wait_s`` replaces the watchdog's first wait.
        """
        record = keeper.record
        if record.outage is None:
            return

        def checked(answer: str | None) -> None:
            record.outage = answer
            keeper.save()

        async def wait(seconds: float) -> bool:
            return await self._until_request(self._pause_for(seconds)) is not None

        watchdog = Watchdog(
            self._health,
            self._clock,
            restarter=self._restarter,
            settings=self._settings.watchdog,
            notify=lambda notice: _tell(keeper, notice),
        )
        await watchdog.recover(
            record.outage,
            model=model,
            remaining=lambda: float(self._seconds_left(keeper)),
            wait=wait,
            checked=checked,
            first_wait_s=first_wait_s,
        )

    async def _pause_for(self, seconds: float) -> bool:
        await self._clock.sleep(seconds)
        return True

    def _exhausted(self, keeper: GoalKeeper) -> str | None:
        record, budgets = keeper.record, keeper.spec.budgets
        if record.sessions >= budgets.max_sessions:
            return f"the session budget is used up ({record.sessions} of {budgets.max_sessions})"
        if record.tokens >= budgets.tokens:
            return f"the token budget is used up ({record.tokens} of {budgets.tokens})"
        if self._seconds_left(keeper) <= 0:
            return "the wall-clock budget is used up"
        return None

    def _seconds_left(self, keeper: GoalKeeper) -> int:
        deadline = keeper.record.deadline
        if deadline is None:
            return keeper.spec.budgets.wall_clock_s
        return int((parse_ts(deadline) - self._clock.now()).total_seconds())

    async def _backoff(self, keeper: GoalKeeper) -> None:
        """Wait before the next session if the last ones failed (server away ...)."""
        failures = 0
        for entry in reversed(keeper.record.history):
            if entry.ended not in _ERROR_ENDS:
                break
            failures += 1
        if failures == 0:
            return
        delay = min(
            self._settings.error_backoff_s * 2 ** (failures - 1),
            self._settings.max_backoff_s,
            max(0, self._seconds_left(keeper)),  # never past the deadline
        )
        keeper.warn(
            "goal.backoff",
            f"the last {failures} session(s) failed; waiting {delay:g}s before the next",
            failures=failures,
        )
        await self._until_request(self._clock.sleep(delay))

    # --- WORKING: one session -----------------------------------------------------------

    def _limits(self, keeper: GoalKeeper) -> WakeLimits:
        deadline = keeper.record.deadline
        settings = self._settings
        return WakeLimits(
            deadline=(
                parse_ts(deadline)
                if deadline is not None
                else self._clock.now() + timedelta(seconds=keeper.spec.budgets.wall_clock_s)
            ),
            max_sleep_s=settings.max_sleep_s,
            max_wait_s=settings.max_job_wait_s,
            default_wait_s=settings.job_wait_s,
        )

    async def _work(
        self, keeper: GoalKeeper, *, wake: Wake | None, waited: str | None = None
    ) -> None:
        record, spec = keeper.record, keeper.spec
        waited_job = await self._still_running(waited)
        await self._check_definition(keeper)
        number = record.sessions + 1
        left = BudgetLeft(
            sessions=max(0, spec.budgets.max_sessions - number),
            tokens=max(0, spec.budgets.tokens - record.tokens),
            seconds=max(0, self._seconds_left(keeper)),
        )
        context = await asyncio.to_thread(read_context, AgentDir(self._store.workspace))
        prompt = build_prompt(
            spec,
            record,
            context,
            left,
            session_number=number,
            memory=self._settings.memory,
            tainted=record.taint is not None,
            wake=wake,
            sleep=True,
        )
        record.sessions = number
        record.claim = None
        record.wake = None
        record.current_session = None
        record.current_tokens = 0
        await keeper.move(GoalState.WORKING, f"session {number} starting")
        report = GoalReport()
        request = WorkRequest(
            goal_id=self.goal_id,
            number=number,
            prompt=prompt,
            step_cap=spec.budgets.session_steps,
            token_cap=max(1, left.tokens),
            time_cap_s=float(max(1, left.seconds)),
            report=report,
            taint=record.taint,
            limits=self._limits(keeper),
            jobs=GoalJobs(self._registry, self._clock, session=number),
            registry=self._registry,
            permission_mode=spec.permission_mode,
            waited=waited_job,
        )
        outcome = await self._run_session(keeper, request)
        record.user_note = None
        await self._after_session(keeper, request, outcome)

    async def _still_running(self, job_id: str | None) -> OwnedJob | None:
        """The goal's record of ``job_id`` if the job still runs (by its leader)."""
        host = self._jobs
        if job_id is None or host is None:
            return None
        try:
            owned = await asyncio.to_thread(self._registry.get, job_id)
        except GoalFileError:
            return None
        if owned is None or not owned.running:
            return None
        check = await host.check(owned)
        return owned if check.seen is JobSeen.RUNNING else None

    async def _sandbox_notes(self, keeper: GoalKeeper, report: GoalReport) -> None:
        """Record what the session's start did with a stale sandbox container (#116)."""
        for kind, line in report.sandbox:
            code = f"goal.sandbox_{kind}"
            keeper.record.sandbox_note = line
            keeper.warn(code, line)
            await keeper.audit(code, {"line": line})

    async def _run_session(self, keeper: GoalKeeper, request: WorkRequest) -> WorkOutcome:
        def started(session_id: str) -> None:
            keeper.record.current_session = session_id
            keeper.save()

        def used(tokens: int) -> None:
            # Persisted at once: a crash or a hard stop loses none of the spend, and
            # the session's own share is shown even if it is cut off (#119).
            keeper.record.tokens += tokens
            keeper.record.current_tokens += tokens
            keeper.save()

        controls = SessionControls(on_started=started, on_usage=used)
        self._controls = controls
        if self._request.state is not ControlRequest.NONE:
            controls.interrupt(self._request_reason)
        task = asyncio.create_task(self._runner.run(request, controls))
        watchdog = asyncio.create_task(
            self._watchdog(controls, request.time_cap_s + self._settings.session_grace_s)
        )
        try:
            outcome = await asyncio.shield(task)
        except (AtroxError, OSError) as exc:
            # The runner reports failures as outcomes; this is the backstop.
            outcome = WorkOutcome(
                session_id="", ended="error", error=f"{type(exc).__name__}: {exc}"
            )
        except asyncio.CancelledError:
            # A hard stop: the runner closes its session; the state stays WORKING.
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, AtroxError):
                await task
            raise
        finally:
            self._controls = None
            watchdog.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watchdog
        # A runner that did not report usage as it went: charge what it says now.
        unreported = outcome.tokens - controls.charged
        if unreported > 0:
            used(unreported)
        return outcome

    async def _watchdog(self, controls: SessionControls, seconds: float) -> None:
        await self._clock.sleep(seconds)
        controls.interrupt("the goal's time budget is used up")

    async def _after_session(
        self, keeper: GoalKeeper, request: WorkRequest, outcome: WorkOutcome
    ) -> None:
        record, report = keeper.record, request.report
        await self._sandbox_notes(keeper, report)
        if outcome.taint and record.taint is None:
            record.taint = dict(outcome.taint)
        if outcome.infrastructure and report.claim is None and report.blocked is None:
            if outcome.pending_block is not None:
                # Blocked once the outage is over (`_wait_out_outage`), not before.
                record.pending_block = outcome.pending_block
            await self._outage(keeper, request, outcome)
            return
        progress = await self._progressed(keeper, outcome)
        record.no_progress = 0 if progress else record.no_progress + 1
        record.add_session(
            SessionEntry(
                outcome.session_id,
                outcome.ended,
                tokens=outcome.tokens,
                steps=outcome.steps,
                progress=progress,
            )
        )
        record.current_session = None
        record.current_tokens = 0
        session = outcome.session_id or None
        if outcome.error:
            keeper.warn("goal.session_failed", outcome.error, session=outcome.session_id)
        waited = report.wake.job_id if report.wake is not None else None
        await self._age_out(keeper, keep=waited)
        if await self._apply_request(keeper):
            return
        if report.blocked is not None:
            record.blocked_reason = report.blocked
            await keeper.move(
                GoalState.BLOCKED, f"the agent needs the user: {report.blocked}", session_id=session
            )
            return
        if report.claim is not None or (outcome.completed and claims_completion(outcome.text)):
            source = "tool" if report.claim is not None else "heuristic"
            summary = report.claim if report.claim is not None else outcome.text.strip()[:2000]
            record.claim = Claim(summary, outcome.session_id, source)
            await keeper.move(
                GoalState.VERIFYING,
                f"session {request.number} claims completion",
                session_id=session,
            )
            return
        if report.wake is not None:
            record.wake = report.wake
            target = (
                GoalState.WAITING_ON_JOB if report.wake.kind == JOB_WAKE else GoalState.SLEEPING
            )
            until = f" until {report.wake.at}" if report.wake.at else ""
            what = f"for {report.wake.job_id}" if report.wake.kind == JOB_WAKE else "sleeping"
            await keeper.move(
                target,
                f"session {request.number} ended {what}{until}: {report.wake.reason}",
                session_id=session,
            )
            return
        await keeper.move(
            GoalState.ACTIVE,
            f"session {request.number} ended ({outcome.ended})",
            session_id=session,
        )

    async def _outage(self, keeper: GoalKeeper, request: WorkRequest, outcome: WorkOutcome) -> None:
        """The model server or the sandbox was not there: give the session back, wait."""
        record = keeper.record
        problem = outcome.error or f"the session ended with {outcome.ended}"
        record.sessions = max(0, record.sessions - 1)
        record.outage = problem
        record.current_session = None
        record.current_tokens = 0
        record.add_session(
            SessionEntry(
                outcome.session_id or "?", _OUTAGE, tokens=outcome.tokens, steps=outcome.steps
            )
        )
        if await self._apply_request(keeper):
            return
        await keeper.move(
            GoalState.ACTIVE,
            f"session {request.number} hit an outage; waiting for it to end: {problem}",
            session_id=outcome.session_id or None,
        )

    async def _progressed(self, keeper: GoalKeeper, outcome: WorkOutcome) -> bool:
        """Whether the session changed the work (the workspace fingerprint moved)."""
        if outcome.ended in _ERROR_ENDS:
            return False
        if self._probe is None:
            return outcome.completed
        fingerprint = await self._fingerprint()
        if fingerprint is None:
            return outcome.completed
        changed = fingerprint != keeper.record.fingerprint
        keeper.record.fingerprint = fingerprint
        return changed

    async def _fingerprint(self) -> str | None:
        probe = self._probe
        if probe is None:
            return None
        try:
            return await asyncio.to_thread(probe.fingerprint)
        except OSError:
            return None

    async def _recover_session(self, keeper: GoalKeeper) -> None:
        """The process died while a session ran: count it as used and carry on."""
        record = keeper.record
        cut = record.current_session or "?"
        record.add_session(SessionEntry(cut, "crashed", tokens=record.current_tokens))
        record.current_session = None
        record.current_tokens = 0
        record.no_progress += 1
        await keeper.move(
            GoalState.ACTIVE,
            f"recovered after a crash: session {record.sessions} ({cut}) was cut off",
        )

    # --- VERIFYING ----------------------------------------------------------------------

    async def _verify(self, keeper: GoalKeeper) -> None:
        record = keeper.record
        spec, script = self._store.pristine(self.goal_id)
        keeper.spec = spec
        if script is None:
            reason = (
                "completion claimed, but this goal has no verifier: confirm it with "
                f"`atrox goal confirm {self.goal_id}` or resume it with a message"
            )
            record.blocked_reason = reason
            await keeper.move(GoalState.BLOCKED, reason)
            return
        digest = definition_digest(spec, script)
        if record.approved_digest and digest != record.approved_digest:
            reason = (
                "the approved copy of the goal under the ATROX home changed outside ATROX; "
                "check it and approve the goal again (`atrox goal approve`)"
            )
            record.blocked_reason = reason
            await keeper.move(GoalState.BLOCKED, reason)
            return
        await self._check_definition(keeper)
        if record.outage is not None:
            await self._wait_for_infrastructure(
                keeper, model=False, first_wait_s=self._verifier_wait_s(record)
            )
            if record.outage is not None:
                if self._seconds_left(keeper) <= 0:
                    record.failure = "budget"
                    await keeper.move(
                        GoalState.FAILED,
                        "the wall-clock budget ran out while the verifier could not run: "
                        f"{record.outage}",
                    )
                return
        run = await self._until_request(self._run_verifier(spec, script))
        if run is None:
            return  # cancelled: the loop applies the request
        result = run.result
        # What the verifier wrote (caches, reports) is not the agent's progress.
        after = await self._fingerprint()
        if after is not None:
            record.fingerprint = after
        log = await run_blocking(
            self._store.write_verify_log, self.goal_id, record.sessions, run.full_output
        )
        keeper.publish(
            GoalVerified(
                goal_id=self.goal_id,
                passed=result.passed,
                exit_code=result.exit_code,
                duration_ms=result.duration_ms,
                timed_out=result.timed_out,
                output=result.output,
                error=result.error,
                sha256=result.sha256,
            )
        )
        await keeper.audit(
            "goal.verified",
            {
                "passed": result.passed,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "error": result.error,
                "sha256": result.sha256,
                "claim": record.claim.source if record.claim is not None else None,
                "log": str(log),
            },
        )
        record.last_verify = result
        if result.passed:
            record.infra_failures = 0
            await keeper.move(GoalState.COMPLETED, "verify.sh passed")
            return
        if result.infrastructure_error:
            await self._verifier_did_not_run(keeper, result.error or "unknown error")
            return
        record.infra_failures = 0
        record.verify_failures += 1
        record.claim = None
        how = "timed out" if result.timed_out else f"exit {result.exit_code}"
        await keeper.move(GoalState.ACTIVE, f"verify.sh failed ({how})")

    async def _verifier_did_not_run(self, keeper: GoalKeeper, error: str) -> None:
        """Not a verdict: no session, no failed verification; wait and run it again.

        After ``max_verifier_errors`` in a row the goal is blocked instead.
        """
        record = keeper.record
        record.infra_failures += 1
        if record.infra_failures < self._settings.max_verifier_errors:
            record.outage = f"the verifier could not run: {error}"
            await keeper.persist()
            return  # the loop runs it again once the outage is over
        record.outage = None
        reason = (
            f"the verifier could not start {record.infra_failures} times in a row: {error}. "
            "No session can fix that: check that the sandbox image exists and the "
            "workspace can be read (its permissions, and on Docker Desktop its depth), "
            f"then `atrox goal resume {self.goal_id}`"
        )
        record.blocked_reason = reason
        await keeper.move(GoalState.BLOCKED, reason)

    def _verifier_wait_s(self, record: GoalRecord) -> float | None:
        """The first wait after the verifier could not run, doubled for each time in a row."""
        outages = record.infra_failures
        if outages <= 1:
            return None  # the watchdog's own first wait
        pacing = self._settings.watchdog
        return float(min(pacing.first_wait_s * 2.0 ** (outages - 1), pacing.max_wait_s))

    async def _run_verifier(self, spec: GoalSpec, script: bytes) -> VerifierRun:
        request = VerifyRequest(
            goal_id=self.goal_id,
            script=script,
            sha256=hashlib.sha256(script).hexdigest(),
            timeout_s=float(spec.budgets.verify_timeout_s),
            network=spec.verify_network,
            scratch=self._store.home(self.goal_id) / "verify",
        )
        return await self._verifier.verify(request)

    # --- SLEEPING / WAITING_ON_JOB ------------------------------------------------------

    async def _sleep(self, keeper: GoalKeeper) -> None:
        wake = keeper.record.wake
        if wake is None:
            wake = WakeRecord(TIMER_WAKE, at=format_ts(self._clock.now()), reason="no wake record")
        woke: Wake | None
        if wake.forced:
            woke = Wake(f"{wake.forced} before the {_waited_for(wake)} was over")
        else:
            woke = await self._until_request(self._await_wake(keeper, wake))
        if woke is None:
            return
        await keeper.audit(
            "goal.woken",
            {"kind": wake.kind, "job_id": wake.job_id, "reason": woke.reason, "ended": woke.ended},
        )
        if woke.ended == "running":
            # The wait timed out: nobody watches the job any more.
            await stop_goal_jobs(
                keeper, self._registry, self._jobs, why=f"the wait for {wake.job_id} timed out"
            )
        exhausted = self._exhausted(keeper)
        if exhausted is not None:
            keeper.record.failure = "budget"
            await keeper.move(GoalState.FAILED, exhausted)
            return
        # The job the goal waited for, if a person or a timer woke it early.
        waited = wake.job_id if wake.kind == JOB_WAKE and woke.ended != "running" else None
        await self._work(keeper, wake=woke, waited=waited)

    async def _await_wake(self, keeper: GoalKeeper, wake: WakeRecord) -> Wake:
        """The wake condition, unless a person wakes the goal first."""
        condition = self._wakes.condition(wake, keeper.warn)
        waiting: asyncio.Future[Wake] = asyncio.ensure_future(condition.wait())
        early = asyncio.ensure_future(self._woken.wait())
        try:
            pending: list[asyncio.Future[Any]] = [waiting, early]
            await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (waiting, early):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
        self._woken.clear()
        if waiting.done() and not waiting.cancelled():
            return waiting.result()
        reason = self._wake_reason or "woken early by the user"
        return Wake(f"{reason} before the {_waited_for(wake)} was over")

    # --- helpers ------------------------------------------------------------------------

    async def _until_request(self, awaitable: Awaitable[_T]) -> _T | None:
        """Await ``awaitable`` unless a request arrives first (then cancel it, ``None``).

        A pause request does not stop a running verifier (``VERIFYING`` cannot be
        paused); only a cancel does.
        """
        task: asyncio.Future[_T] = asyncio.ensure_future(awaitable)
        try:
            while True:
                if self._interrupts(self._request.state):
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                    return None
                waiter = asyncio.ensure_future(self._signal.wait())
                try:
                    pending: list[asyncio.Future[Any]] = [task, waiter]
                    await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    waiter.cancel()
                if task.done():
                    return task.result()
                self._signal.clear()
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    def _interrupts(self, kind: ControlRequest) -> bool:
        """Whether the waiting request ``kind`` cuts the current wait short."""
        if kind is ControlRequest.NONE:
            return False
        keeper = self._keeper
        if keeper is None:
            return True
        if keeper.state is GoalState.VERIFYING:
            return kind is ControlRequest.CANCEL
        return True

    async def _check_definition(self, keeper: GoalKeeper) -> None:
        """Report (once per change) and undo a workspace copy that is not the approved one."""
        record = keeper.record
        digest = await asyncio.to_thread(self._store.workspace_digest, self.goal_id)
        if digest == record.approved_digest:
            if record.tamper_reported is not None:
                record.tamper_reported = None
                await keeper.persist()
            return
        if digest != record.tamper_reported:
            record.tamper_reported = digest
            await keeper.persist()
            keeper.warn(
                "goal.definition_changed",
                "the goal's files in the workspace (.agent/goals) differ from the approved "
                "definition; the approved copy is used and the workspace copy is restored. "
                "To change the goal, pause it, edit the files and run `atrox goal approve`.",
                goal_id=self.goal_id,
            )
            await keeper.audit(
                "goal.tampered", {"workspace_digest": digest, "approved": record.approved_digest}
            )
        spec, script = self._store.pristine(self.goal_id)
        try:
            await run_blocking(self._restore_definition, spec, keeper.state.value, script)
        except (GoalFileError, OSError) as exc:
            keeper.warn("goal.mirror_failed", f"could not restore the goal files: {exc}")

    def _restore_definition(self, spec: GoalSpec, status: str, script: bytes | None) -> None:
        """Write the approved ``goal.md`` (with ``status``) and ``verify.sh`` back (blocking)."""
        self._store.write_status(spec, status)
        if script is not None:
            self._store.restore_script(self.goal_id, script)

    async def _poll_control(self) -> None:
        """Pick up requests other processes leave in ``control.json``."""
        while True:
            await self._clock.sleep(self._settings.control_poll_s)
            try:
                found = await asyncio.to_thread(self._store.take_request, self.goal_id)
            except OSError:
                continue
            if found is not None:
                kind, reason, keep = found
                if kind == WAKE:
                    self.request_wake(reason or "woken early by the user")
                elif kind == PAUSE:
                    self.request_pause(reason or "pause requested", keep_jobs=keep)
                else:
                    self._ask(kind, reason or f"{kind} requested")


_NOTICE_CODES: Final[Mapping[NoticeKind, str]] = MappingProxyType(
    {
        NoticeKind.WAITING: "goal.waiting_for_infrastructure",
        NoticeKind.BACK: "goal.infrastructure_back",
        NoticeKind.RESTARTING: "goal.model_restart",
        NoticeKind.RESTARTED: "goal.model_restarted",
        NoticeKind.RESTART_FAILED: "goal.model_restart_failed",
        NoticeKind.RESTART_SKIPPED: "goal.model_restart_skipped",
        NoticeKind.GAVE_UP: "goal.infrastructure_gave_up",
    }
)


def _tell(keeper: GoalKeeper, notice: WatchdogNotice) -> None:
    """Publish a watchdog step as a ``warning`` of the goal's stream."""
    keeper.warn(
        _NOTICE_CODES[notice.kind],
        notice.message,
        attempt=notice.attempt,
        problem=notice.problem,
        wait_s=notice.wait_s,
    )


def _waited_for(wake: WakeRecord) -> str:
    return f"wait for {wake.job_id}" if wake.kind == JOB_WAKE else "sleep"
