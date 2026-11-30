"""A goal's transitions with a slow disk: the loop keeps running, the order holds (#107)."""

import asyncio
import itertools
import json
import threading
import time
from pathlib import Path

import pytest
from goals_fixtures import make_rig

from atrox.core.testing import FsyncProbe
from atrox.goals import GoalKeeper, GoalState

SLOW_S = 0.3


async def _heartbeat(ticks: list[float]) -> None:
    while True:
        ticks.append(time.perf_counter())
        await asyncio.sleep(0.01)


def _largest_gap(ticks: list[float]) -> float:
    return max((b - a for a, b in itertools.pairwise(ticks)), default=0.0)


def _event_types(path: Path) -> list[str]:
    return [json.loads(line)["type"] for line in path.read_text().splitlines() if line]


async def test_a_move_on_a_slow_disk_keeps_the_loop_running_and_persists_first(
    tmp_path: Path,
) -> None:
    rig = await make_rig(tmp_path)
    keeper = GoalKeeper(rig.store, rig.store.load_record(rig.goal_id), rig.spec, clock=rig.clock)
    append = rig.store.append_event
    states_when_told: list[str] = []

    def appending(goal_id: str, line: str, *, sync: bool = True) -> None:
        if json.loads(line)["type"] in ("state.changed", "goal.progress"):
            states_when_told.append(rig.store.load_record(rig.goal_id).state.value)
        append(goal_id, line, sync=sync)  # type: ignore[arg-type]

    rig.store.append_event = appending  # type: ignore[method-assign]
    ticks: list[float] = []
    beat = asyncio.ensure_future(_heartbeat(ticks))
    try:
        with FsyncProbe(delay_s=SLOW_S) as probe:
            started = time.perf_counter()
            await keeper.move(GoalState.PAUSED, "test")
            took = time.perf_counter() - started
    finally:
        beat.cancel()
    # The move waited for the disk (state file, goal.md, the event stream) ...
    assert took >= 2 * SLOW_S
    assert len(probe.calls) >= 2
    # ... but never on the loop's thread: the heartbeat kept ticking meanwhile.
    assert probe.on_loop == ()
    assert _largest_gap(ticks) < SLOW_S / 2
    # No event told of the new state before the state file held it.
    assert states_when_told == ["paused", "paused"]
    assert rig.store.load_record(rig.goal_id).state is GoalState.PAUSED


async def test_the_events_of_a_move_are_flushed_once_not_once_per_line(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    keeper = GoalKeeper(rig.store, rig.store.load_record(rig.goal_id), rig.spec, clock=rig.clock)
    flushed: list[int] = []
    sync_events = rig.store.sync_events

    def syncing(goal_id: str) -> None:
        flushed.append(len(_event_types(rig.store.events_path(rig.goal_id))))
        sync_events(goal_id)  # type: ignore[arg-type]

    rig.store.sync_events = syncing  # type: ignore[method-assign]
    await keeper.move(GoalState.PAUSED, "test")
    lines = _event_types(rig.store.events_path(rig.goal_id))
    assert lines[-2:] == ["state.changed", "goal.progress"]
    # One flush, after both lines had been appended.
    assert flushed == [len(lines)]


async def test_a_move_cancelled_while_the_disk_is_slow_still_commits_all_of_it(
    tmp_path: Path,
) -> None:
    rig = await make_rig(tmp_path)
    keeper = GoalKeeper(
        rig.store,
        rig.store.load_record(rig.goal_id),
        rig.spec,
        clock=rig.clock,
        audit=rig.audit,
    )
    events = rig.store.events_path(rig.goal_id)
    audited = len(rig.audit.records)
    writing = threading.Event()
    write_record = rig.store.write_record

    def slow_write(goal_id: str, data: bytes) -> None:
        writing.set()
        time.sleep(SLOW_S)
        write_record(goal_id, data)  # type: ignore[arg-type]

    rig.store.write_record = slow_write  # type: ignore[method-assign]
    task = asyncio.ensure_future(keeper.move(GoalState.CANCELLED, "test"))
    await asyncio.to_thread(writing.wait)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()  # a second cancellation does not cut the commit short either
    with pytest.raises(asyncio.CancelledError):
        await task
    # The cancellation came through only after the whole transition was committed:
    # the state file ...
    assert keeper.state is GoalState.CANCELLED
    assert rig.store.load_record(rig.goal_id).state is GoalState.CANCELLED
    # ... its events, `goal.ended` included ...
    assert _event_types(events)[-3:] == ["state.changed", "goal.progress", "goal.ended"]
    # ... the goal.md mirror ...
    assert "cancelled" in rig.store.workspace_file(rig.goal_id, "goal.md").read_text()
    # ... and the audit record.
    transitions = [r for r in rig.audit.records[audited:] if r[0] == "goal.transition"]
    assert [r[2]["to"] for r in transitions] == ["cancelled"]


async def test_an_older_snapshot_never_lands_after_a_newer_one(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    keeper = GoalKeeper(rig.store, rig.store.load_record(rig.goal_id), rig.spec, clock=rig.clock)
    written: list[int] = []
    write_record = rig.store.write_record

    def recording(goal_id: str, data: bytes) -> None:
        written.append(json.loads(data)["revision"])
        write_record(goal_id, data)  # type: ignore[arg-type]

    rig.store.write_record = recording  # type: ignore[method-assign]
    with FsyncProbe(delay_s=0.1):
        keeper.record.tokens = 1
        first = asyncio.ensure_future(keeper.persist())  # snapshot taken, write pending
        await asyncio.sleep(0)
        keeper.record.tokens = 2
        keeper.save()  # a newer snapshot, written at once on the loop
        await first
    # The threaded write of the older snapshot found a newer one saved and was dropped.
    assert written == sorted(written)
    assert rig.store.load_record(rig.goal_id).tokens == 2
