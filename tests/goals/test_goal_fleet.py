"""``GoalFleet``: every runnable goal nobody runs gets one supervisor, never two."""

import asyncio
import contextlib
from dataclasses import dataclass, field
from pathlib import Path

from goals_fixtures import Rig, drive, make_rig, wait_until

from atrox.app.fleet import FleetEvent, FleetNotice, GoalFleet
from atrox.core import Clock, FileLock, GoalId
from atrox.goals import GoalState, GoalStore, GoalSupervisor
from atrox.goals.testing import FakeVerifier, ScriptedSession, ScriptedWorkRunner

CLAIM = ScriptedSession(claim="done", tokens=100)


@dataclass
class RigWorkspace:
    """A ``FleetWorkspace`` over the rigs of one store."""

    rig: Rig
    sessions: list[ScriptedSession] = field(default_factory=lambda: [CLAIM])
    built: list[GoalId] = field(default_factory=list)

    @property
    def store(self) -> GoalStore:
        return self.rig.store

    @property
    def clock(self) -> Clock:
        return self.rig.clock

    def supervisor(self, goal_id: GoalId) -> GoalSupervisor:
        self.built.append(goal_id)
        runner = ScriptedWorkRunner(list(self.sessions), clock=self.rig.clock)
        return GoalSupervisor(
            goal_id,
            store=self.rig.store,
            runner=runner,
            verifier=FakeVerifier([0]),
            clock=self.rig.clock,
            probe=runner,
        )


async def test_runnable_goals_run_and_the_others_are_left_alone(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    draft = await make_rig(tmp_path, activate=False)
    paused = await make_rig(tmp_path)
    await paused.control.pause(paused.goal_id)
    notices: list[FleetNotice] = []
    workspace = RigWorkspace(rig)
    fleet = GoalFleet([workspace], notify=notices.append)
    results = await drive(rig.clock, fleet.run())
    assert results == {rig.goal_id: GoalState.COMPLETED}
    assert workspace.built == [rig.goal_id]
    assert draft.state() is GoalState.DRAFT
    assert paused.state() is GoalState.PAUSED
    assert [n.event for n in notices] == [FleetEvent.STARTED, FleetEvent.ENDED]


async def test_a_goal_another_process_runs_is_skipped(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    notices: list[FleetNotice] = []
    fleet = GoalFleet([RigWorkspace(rig)], notify=notices.append)
    with FileLock(rig.store.home(rig.goal_id) / "run.lock"):
        assert await fleet.run() == {}
    assert notices[0].event is FleetEvent.SKIPPED
    assert rig.state() is GoalState.ACTIVE


async def test_two_fleets_never_run_one_goal_twice(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    slow = [ScriptedSession(seconds=500, tokens=10), CLAIM]
    first, second = RigWorkspace(rig, slow), RigWorkspace(rig, slow)
    one = asyncio.ensure_future(GoalFleet([first]).run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    other: list[FleetNotice] = []
    assert await GoalFleet([second], notify=other.append).run() == {}
    assert [n.event for n in other] == [FleetEvent.SKIPPED]
    assert second.built == []
    assert (await drive(rig.clock, one))[rig.goal_id] is GoalState.COMPLETED


async def test_a_damaged_goal_is_reported_and_the_rest_run(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    broken = await make_rig(tmp_path)
    (broken.store.home(broken.goal_id) / "state.json").write_text("{torn")
    notices: list[FleetNotice] = []
    fleet = GoalFleet([RigWorkspace(rig)], notify=notices.append)
    results = await drive(rig.clock, fleet.run())
    assert results[rig.goal_id] is GoalState.COMPLETED
    failed = [n for n in notices if n.event is FleetEvent.FAILED]
    assert [n.goal_id for n in failed] == [broken.goal_id]


async def test_with_rescans_a_stopped_goal_is_taken_up_again(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    workspace = RigWorkspace(rig, [ScriptedSession(seconds=50, tokens=10), CLAIM])
    fleet = GoalFleet([workspace])
    task = asyncio.ensure_future(fleet.run(rescan_s=60))
    await wait_until(rig.clock, lambda: rig.state() is GoalState.COMPLETED)
    later = await make_rig(tmp_path)  # a goal resumed by a person meanwhile
    await wait_until(rig.clock, lambda: later.state() is GoalState.COMPLETED, step=5)
    assert workspace.built == [rig.goal_id, later.goal_id]
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
    assert fleet.running == ()


async def test_goals_of_one_workspace_take_turns(tmp_path: Path) -> None:
    first = await make_rig(tmp_path)
    second = await make_rig(tmp_path)  # same workspace and store
    notices: list[FleetNotice] = []
    workspace = RigWorkspace(first)
    results = await drive(first.clock, GoalFleet([workspace], notify=notices.append).run())
    assert results == {first.goal_id: GoalState.COMPLETED, second.goal_id: GoalState.COMPLETED}
    assert workspace.built == [first.goal_id, second.goal_id]
    started = [n.goal_id for n in notices if n.event is FleetEvent.STARTED]
    ended = [n.goal_id for n in notices if n.event is FleetEvent.ENDED]
    assert started == ended == [first.goal_id, second.goal_id]


@dataclass
class FailingWorkspace(RigWorkspace):
    """A workspace whose supervisors raise (a damaged pristine copy, say)."""

    def supervisor(self, goal_id: GoalId) -> GoalSupervisor:
        (self.rig.store.home(goal_id) / "goal.md").unlink(missing_ok=True)
        return super().supervisor(goal_id)


async def test_a_failing_supervisor_is_retried_with_back_off(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    workspace = FailingWorkspace(rig)
    seen: list[FleetNotice] = []
    fleet = GoalFleet([workspace], notify=seen.append)
    task = asyncio.ensure_future(fleet.run(rescan_s=5))
    await wait_until(rig.clock, lambda: len(workspace.built) >= 1, step=1)
    await rig.clock.run_for(50)  # ten rescans within the first minute's back-off
    for _ in range(20):
        await asyncio.sleep(0.005)
    assert len(workspace.built) == 1, seen
    await wait_until(rig.clock, lambda: len(workspace.built) >= 2, step=5)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task
