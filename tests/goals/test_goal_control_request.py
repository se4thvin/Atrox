"""The supervisor's control requests (issue #91): one waiting request, and a cancel wins.

``GoalSupervisor`` keeps the user's pause or cancel in the ``goal_control`` state
machine until the goal can take it. These tests pin the precedence and the reason
that reaches the state file, through the public request methods only.
"""

import asyncio
from pathlib import Path

from goals_fixtures import drive, make_rig, wait_until

from atrox.core.testing import assert_transition_table
from atrox.goals import GoalState
from atrox.goals.supervisor import (
    CANCEL,
    CONTROL_REQUEST_TRANSITIONS,
    PAUSE,
    ControlRequest,
    new_control_request,
)
from atrox.goals.testing import ScriptedSession

LONG = ScriptedSession(seconds=1000)


def test_control_request_transitions() -> None:
    assert_transition_table(new_control_request, CONTROL_REQUEST_TRANSITIONS)


def test_the_states_are_the_control_file_kinds() -> None:
    assert ControlRequest.PAUSE.value == PAUSE
    assert ControlRequest.CANCEL.value == CANCEL


async def test_a_pause_after_a_cancel_does_not_weaken_it(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    supervisor = rig.supervisor(rig.runner(LONG))
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    supervisor.request_cancel("stop it")
    supervisor.request_pause("only a pause", keep_jobs=True)
    final = await drive(rig.clock, task)
    assert final is GoalState.CANCELLED
    assert rig.store.load_record(rig.goal_id).reason == "stop it"


async def test_a_cancel_replaces_a_waiting_pause(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    supervisor = rig.supervisor(rig.runner(LONG))
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    supervisor.request_pause("lunch")
    supervisor.request_cancel("never mind")
    final = await drive(rig.clock, task)
    assert final is GoalState.CANCELLED
    assert rig.store.load_record(rig.goal_id).reason == "never mind"


async def test_a_second_pause_updates_the_reason(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    supervisor = rig.supervisor(rig.runner(LONG))
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    supervisor.request_pause("lunch")
    supervisor.request_pause("a meeting")
    final = await drive(rig.clock, task)
    assert final is GoalState.PAUSED
    assert rig.store.load_record(rig.goal_id).reason == "a meeting"


async def test_a_pause_asked_before_the_run_is_applied_before_any_session(
    tmp_path: Path,
) -> None:
    rig = await make_rig(tmp_path)
    runner = rig.runner(LONG)
    supervisor = rig.supervisor(runner)
    supervisor.request_pause("not today")
    final = await drive(rig.clock, supervisor.run())
    assert final is GoalState.PAUSED
    assert runner.requests == []
    assert rig.store.load_record(rig.goal_id).reason == "not today"


async def test_a_carried_out_request_is_gone_for_the_next_run(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    runner = rig.runner(LONG, ScriptedSession(claim="pytest passes now", tokens=500))
    supervisor = rig.supervisor(runner)
    supervisor.request_pause("lunch")
    assert await drive(rig.clock, supervisor.run()) is GoalState.PAUSED
    await rig.control.unhold(rig.goal_id)
    # The same supervisor runs again: the pause it carried out does not stop it twice.
    task = asyncio.ensure_future(supervisor.run())
    await wait_until(rig.clock, lambda: rig.state() is GoalState.WORKING)
    assert not task.done()
    supervisor.request_cancel()
    assert await drive(rig.clock, task) is GoalState.CANCELLED
