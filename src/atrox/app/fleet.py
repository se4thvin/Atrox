"""Every runnable goal of one or more workspaces, each under its own supervisor.

``atrox goal resume --all`` (by hand, or by the login service after a crash or a
reboot) runs a :class:`GoalFleet`. It looks at the state file of every goal and
starts a supervisor, in this process, for each goal that

* is in a runnable state (``ACTIVE``, ``WORKING``, ``SLEEPING``, ``WAITING_ON_JOB``,
  ``VERIFYING``): goals a person paused or that are blocked on a person stay as they
  are, and drafts and ended goals are never touched;
* and is not run by a supervisor already (its run lock is free);
* and whose workspace runs no other goal: one goal at a time per workspace (its
  sessions write the workspace; ``WorkspaceBusyError``). The others of the workspace
  wait their turn and start when it ends.

The run lock is what makes this safe: it is an operating-system lock, released
when its holder dies however it dies, and a supervisor that cannot take it does not
run (``GoalBusyError``). Two fleets started at once (a service and a person) each
run what the other did not take, never a goal twice; a lock file whose holder died
is simply free again, and its ``run.owner`` note is replaced. A goal that cannot be
read (a damaged state file) is reported and skipped; the others run.

With ``rescan_s`` the fleet never ends: every ``rescan_s`` it looks again, so a goal
whose foreground supervisor was stopped (Ctrl+C twice, a closed terminal) or that
the user resumed after a block is picked up. That is the mode for the service. A
goal whose supervisor fails (it raised: a damaged file, a bug) is tried again only
after a back-off, 1 minute doubling to an hour, so it does not fail every rescan.
"""

import asyncio
import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol

from atrox.core import AtroxError, Clock, GoalId, SystemClock
from atrox.goals import RUNNABLE_STATES, GoalBusyError, GoalState, GoalStore, GoalSupervisor

__all__ = ["FleetEvent", "FleetNotice", "FleetWorkspace", "GoalFleet"]

_RETRY_FIRST_S: Final[float] = 60.0
_RETRY_MAX_S: Final[float] = 3600.0


class FleetWorkspace(Protocol):
    """The goals of one workspace, as the fleet needs them (``atrox.app.goalctl.Goals``)."""

    @property
    def store(self) -> GoalStore:
        """The workspace's goal files."""
        ...

    @property
    def clock(self) -> Clock:
        """The time source."""
        ...

    def supervisor(self, goal_id: GoalId) -> GoalSupervisor:
        """A supervisor for ``goal_id`` (not started)."""
        ...


class FleetEvent(Enum):
    """What happened to one goal of the fleet."""

    STARTED = "started"
    SKIPPED = "skipped"
    ENDED = "ended"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class FleetNotice:
    """One goal's news.

    Attributes:
        event: What happened.
        goal_id: The goal.
        workspace: Its workspace.
        detail: One line: the state it was left in, or why it was skipped.
        state: The state the supervisor left it in (``ENDED``).
    """

    event: FleetEvent
    goal_id: GoalId
    workspace: str
    detail: str
    state: GoalState | None = None


def _ignore(notice: FleetNotice) -> None:
    del notice


class GoalFleet:
    """Runs the runnable goals of some workspaces; see the module docstring."""

    def __init__(
        self,
        workspaces: Sequence[FleetWorkspace],
        *,
        notify: Callable[[FleetNotice], None] = _ignore,
    ) -> None:
        """Prepare the fleet (nothing runs until :meth:`run`).

        Args:
            workspaces: The goals of each workspace (``Goals`` of ``atrox.app.goalctl``).
            notify: Told when a goal's supervisor starts or ends, or a goal is skipped.
        """
        self._workspaces: Final[tuple[FleetWorkspace, ...]] = tuple(workspaces)
        self._notify: Final[Callable[[FleetNotice], None]] = notify
        self._tasks: Final[dict[GoalId, asyncio.Task[GoalState]]] = {}
        self._told: Final[set[tuple[GoalId, str]]] = set()
        self._results: Final[dict[GoalId, GoalState | None]] = {}
        self._attempted: Final[set[GoalId]] = set()
        self._failures: Final[dict[GoalId, int]] = {}
        self._retry_at: Final[dict[GoalId, float]] = {}

    @property
    def running(self) -> tuple[GoalId, ...]:
        """The goals this fleet supervises right now."""
        return tuple(goal for goal, task in self._tasks.items() if not task.done())

    @property
    def results(self) -> dict[GoalId, GoalState | None]:
        """Each goal's state when its supervisor ended (``None``: it failed to run)."""
        return dict(self._results)

    def scan(self, *, once: bool = False) -> int:
        """Start a supervisor for every runnable goal nobody runs; return how many started.

        Args:
            once: Skip the goals this fleet started before (a supervisor that ended
                left its goal waiting for a person, or failed).
        """
        started = 0
        for goals in self._workspaces:
            store = goals.store
            workspace = str(store.workspace)
            busy = any(not self._tasks[goal].done() for goal in store.ids() if goal in self._tasks)
            for goal_id in store.ids():
                if goal_id in self._tasks and not self._tasks[goal_id].done():
                    continue
                if once and goal_id in self._attempted:
                    continue
                if self._retry_at.get(goal_id, 0.0) > self._now():
                    continue  # its supervisor failed a moment ago: back-off
                try:
                    record = store.load_record(goal_id)
                except AtroxError as exc:
                    self._tell_once(FleetEvent.FAILED, goal_id, workspace, str(exc))
                    continue
                if record.state not in RUNNABLE_STATES:
                    continue
                if store.running(goal_id):
                    self._tell_once(
                        FleetEvent.SKIPPED, goal_id, workspace, "already running in another process"
                    )
                    continue
                if busy:
                    continue  # its turn comes when the workspace's running goal ends
                other = store.active_goal()
                if other is not None:
                    self._tell_once(
                        FleetEvent.SKIPPED,
                        goal_id,
                        workspace,
                        f"{other} runs in this workspace (one goal at a time)",
                    )
                    continue
                store.clear_stale_owner(goal_id)
                self._start(goals, goal_id, workspace, record.state)
                self._attempted.add(goal_id)
                busy = True
                started += 1
        return started

    async def run(self, *, rescan_s: float | None = None) -> dict[GoalId, GoalState | None]:
        """Run the fleet: until every supervisor ended, or for ever with ``rescan_s``.

        Cancelling it stops every supervisor at once (a hard stop: each goal keeps
        its state and is taken up by the next ``resume``).

        Returns:
            :attr:`results`.
        """
        try:
            if rescan_s is None:
                while True:
                    self.scan(once=True)
                    pending = [task for task in self._tasks.values() if not task.done()]
                    if not pending:
                        return self.results
                    # One ended: the next goal of its workspace may start now.
                    await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            clock = self._workspaces[0].clock if self._workspaces else SystemClock()
            while True:
                self.scan()
                await clock.sleep(rescan_s)
        finally:
            await self._stop_all()

    def _start(
        self, goals: FleetWorkspace, goal_id: GoalId, workspace: str, state: GoalState
    ) -> None:
        supervisor = goals.supervisor(goal_id)
        task = asyncio.ensure_future(supervisor.run())
        self._tasks[goal_id] = task
        self._told.discard((goal_id, FleetEvent.SKIPPED.value))
        self._notify(FleetNotice(FleetEvent.STARTED, goal_id, workspace, state.value))

        def ended(done: "asyncio.Task[GoalState]") -> None:
            if done.cancelled():
                return
            error = done.exception()
            if isinstance(error, GoalBusyError):
                self._notify(FleetNotice(FleetEvent.SKIPPED, goal_id, workspace, str(error)))
                return
            if error is not None:
                self._results[goal_id] = None
                failures = self._failures.get(goal_id, 0) + 1
                self._failures[goal_id] = failures
                delay = min(_RETRY_FIRST_S * 2 ** (failures - 1), _RETRY_MAX_S)
                self._retry_at[goal_id] = self._now() + delay
                self._notify(
                    FleetNotice(
                        FleetEvent.FAILED, goal_id, workspace, f"{type(error).__name__}: {error}"
                    )
                )
                return
            final = done.result()
            self._failures.pop(goal_id, None)
            self._retry_at.pop(goal_id, None)
            self._results[goal_id] = final
            self._notify(FleetNotice(FleetEvent.ENDED, goal_id, workspace, final.value, final))

        task.add_done_callback(ended)

    def _now(self) -> float:
        clock = self._workspaces[0].clock if self._workspaces else SystemClock()
        return clock.monotonic()

    def _tell_once(self, event: FleetEvent, goal_id: GoalId, workspace: str, detail: str) -> None:
        key = (goal_id, event.value)
        if key in self._told:
            return
        self._told.add(key)
        self._notify(FleetNotice(event, goal_id, workspace, detail))

    async def _stop_all(self) -> None:
        pending = [task for task in self._tasks.values() if not task.done()]
        for task in pending:
            task.cancel()
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, AtroxError, OSError):
                await task
