"""One active goal per workspace, and locks that a probe cannot make fail (#73)."""

import asyncio
from pathlib import Path

import pytest
from goals_fixtures import make_rig, new_spec

from atrox.goals import GoalState, GoalSupervisor, WorkspaceBusyError
from atrox.goals.store import take_lock
from atrox.goals.testing import FakeVerifier, ScriptedSession


async def test_a_second_goal_of_the_workspace_does_not_start(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    other = new_spec(has_verifier=False)
    await rig.control.create(other, None)
    await rig.control.activate(other.goal_id)
    holder = rig.store.workspace_lock()
    holder.acquire()  # the first goal's supervisor, in another process
    rig.store.mark_active(rig.goal_id)
    try:
        assert rig.store.active_goal() == rig.goal_id
        second = GoalSupervisor(
            other.goal_id,
            store=rig.store,
            runner=rig.runner(ScriptedSession()),
            verifier=FakeVerifier(),
            clock=rig.clock,
        )
        with pytest.raises(WorkspaceBusyError, match=rig.goal_id):
            await second.run()
        # The goal's own run lock was given back.
        assert not rig.store.running(other.goal_id)
        assert rig.store.load_record(other.goal_id).state is GoalState.ACTIVE
    finally:
        holder.release()
    assert rig.store.active_goal() is None


async def test_a_lock_held_by_a_probe_for_an_instant_is_still_taken(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    probe = rig.store.run_lock(rig.goal_id)
    probe.acquire()
    asyncio.get_running_loop().call_later(0.1, probe.release)
    lock = rig.store.run_lock(rig.goal_id)
    assert await take_lock(lock)
    lock.release()


async def test_a_lock_held_for_good_is_not_taken(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    holder = rig.store.run_lock(rig.goal_id)
    holder.acquire()
    try:
        assert not await take_lock(rig.store.run_lock(rig.goal_id))
    finally:
        holder.release()
