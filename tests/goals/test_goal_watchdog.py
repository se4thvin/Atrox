"""The model-server watchdog, the run lock's owner note and the files of long runs."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from goals_fixtures import drive, make_rig

from atrox.core import FakeClock, GoalId
from atrox.goals import (
    MODEL_DOWN,
    GoalState,
    GoalStore,
    GoalSupervisor,
    NoticeKind,
    RestartOutcome,
    RestartResult,
    SupervisorSettings,
    Watchdog,
    WatchdogNotice,
    WatchdogSettings,
    is_model_problem,
    known_workspaces,
)
from atrox.goals.store import rotate_events
from atrox.goals.testing import FakeVerifier, ScriptedHealth, ScriptedSession

DOWN = f"{MODEL_DOWN}: connection refused"
CLAIM = ScriptedSession(claim="done", tokens=500)
OUTAGE = ScriptedSession(error=DOWN, infrastructure=True)


@dataclass
class FakeRestarter:
    """Answers restarts from a list (the last one repeats) and counts them."""

    answers: list[RestartResult] = field(
        default_factory=lambda: [RestartResult(RestartOutcome.RESTARTED, "exit 0")]
    )
    calls: list[str] = field(default_factory=list)

    async def restart(self, problem: str) -> RestartResult:
        self.calls.append(problem)
        return self.answers[min(len(self.calls) - 1, len(self.answers) - 1)]


@dataclass
class Recorder:
    """Keeps the notices and the waits."""

    notices: list[WatchdogNotice] = field(default_factory=list)

    def __call__(self, notice: WatchdogNotice) -> None:
        self.notices.append(notice)

    def kinds(self) -> list[NoticeKind]:
        return [notice.kind for notice in self.notices]

    def waits(self) -> list[float]:
        return [n.wait_s for n in self.notices if n.kind is NoticeKind.WAITING]


async def recover(  # noqa: PLR0913 - the options of one recovery
    clock: FakeClock,
    watchdog: Watchdog,
    problem: str = DOWN,
    *,
    step: float = 5.0,
    model: bool = True,
    remaining: Callable[[], float] | None = None,
    checked: Callable[[str | None], None] | None = None,
) -> str | None:
    coroutine = watchdog.recover(problem, model=model, remaining=remaining, checked=checked)
    return await drive(clock, coroutine, step=step)


def test_model_problems_are_told_from_others() -> None:
    assert is_model_problem(DOWN)
    assert not is_model_problem("Docker is not running")


async def test_waits_double_up_to_the_cap() -> None:
    clock = FakeClock()
    health = ScriptedHealth([DOWN] * 6 + [None])
    notes = Recorder()
    settings = WatchdogSettings(first_wait_s=10, max_wait_s=60)
    watchdog = Watchdog(health, clock, settings=settings, notify=notes)
    assert await recover(clock, watchdog) is None
    assert notes.waits() == [10, 20, 40, 60, 60, 60, 60]
    assert notes.kinds()[-1] is NoticeKind.BACK
    assert health.checks == 7


async def test_no_restart_without_a_restarter_and_never_for_the_sandbox() -> None:
    clock = FakeClock()
    restarter = FakeRestarter()
    health = ScriptedHealth([DOWN, DOWN, DOWN, None])
    watchdog = Watchdog(
        health, clock, restarter=restarter, settings=WatchdogSettings(first_wait_s=1)
    )
    assert await recover(clock, watchdog, model=False) is None
    assert restarter.calls == []
    docker = ScriptedHealth(["Docker is not running"] * 5 + [None])
    watchdog = Watchdog(
        docker, clock, restarter=restarter, settings=WatchdogSettings(first_wait_s=1)
    )
    assert await recover(clock, watchdog) is None
    assert restarter.calls == []


async def test_restart_after_failed_checks_then_a_grace_period() -> None:
    clock = FakeClock()
    restarter = FakeRestarter()
    notes = Recorder()
    health = ScriptedHealth([DOWN, DOWN, None])
    settings = WatchdogSettings(first_wait_s=10, restart_after=2, restart_grace_s=45)
    watchdog = Watchdog(health, clock, restarter=restarter, settings=settings, notify=notes)
    assert await recover(clock, watchdog) is None
    assert len(restarter.calls) == 1
    assert NoticeKind.RESTARTING in notes.kinds()
    assert NoticeKind.RESTARTED in notes.kinds()
    assert notes.waits() == [10, 20, 45]  # the grace period, not the doubled wait


async def test_restarts_are_capped_per_outage_and_a_declined_one_does_not_count() -> None:
    clock = FakeClock()
    restarter = FakeRestarter(
        [
            RestartResult(RestartOutcome.DECLINED, "restarted 10s ago"),
            RestartResult(RestartOutcome.FAILED, "exit 1"),
        ]
    )
    notes = Recorder()
    health = ScriptedHealth([DOWN] * 12 + [None])
    settings = WatchdogSettings(first_wait_s=1, max_wait_s=4, restart_after=2, max_restarts=3)
    watchdog = Watchdog(health, clock, restarter=restarter, settings=settings, notify=notes)
    assert await recover(clock, watchdog, step=1.0) is None
    # The declined one does not count: three commands ran, as the cap says.
    assert len(restarter.calls) == 4
    kinds = notes.kinds()
    assert kinds.count(NoticeKind.RESTART_SKIPPED) == 1
    assert kinds.count(NoticeKind.RESTART_FAILED) == 3


async def test_gives_up_at_the_deadline_and_when_the_wait_is_cut_short() -> None:
    clock = FakeClock()
    notes = Recorder()
    watchdog = Watchdog(
        ScriptedHealth([DOWN]), clock, settings=WatchdogSettings(first_wait_s=10), notify=notes
    )
    start = clock.monotonic()
    left = await recover(clock, watchdog, remaining=lambda: 100 - (clock.monotonic() - start))
    assert left == DOWN
    assert notes.kinds()[-1] is NoticeKind.GAVE_UP
    assert clock.monotonic() - start <= 105

    async def refuse(seconds: float) -> bool:
        del seconds
        return False

    assert await watchdog.recover(DOWN, wait=refuse) == DOWN


async def test_a_wait_cut_by_the_deadline_is_shown_in_whole_seconds() -> None:
    """#131: the second wait of a capped run said ``checking again in 12.9312s``."""
    clock = FakeClock()
    notes = Recorder()
    watchdog = Watchdog(
        ScriptedHealth([DOWN]), clock, settings=WatchdogSettings(first_wait_s=30), notify=notes
    )
    start = clock.monotonic()
    left = await recover(
        clock, watchdog, step=1.0, remaining=lambda: 42.9312 - (clock.monotonic() - start)
    )
    assert left == DOWN
    waiting = [n for n in notes.notices if n.kind is NoticeKind.WAITING]
    assert waiting[0].message.endswith("checking again in 30s")
    assert waiting[1].wait_s == pytest.approx(12.9312)
    assert waiting[1].message.endswith("checking again in 13s")


async def test_every_answer_is_handed_to_the_caller() -> None:
    clock = FakeClock()
    seen: list[str | None] = []
    watchdog = Watchdog(
        ScriptedHealth(["a", "b", None]), clock, settings=WatchdogSettings(first_wait_s=1)
    )
    assert await recover(clock, watchdog, "x", checked=seen.append) is None
    assert seen == ["a", "b", None]


async def test_the_supervisor_restarts_a_model_server_that_stays_away(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    restarter = FakeRestarter()
    health = ScriptedHealth([DOWN, DOWN, None])
    supervisor = GoalSupervisor(
        rig.goal_id,
        store=rig.store,
        runner=rig.runner(OUTAGE, CLAIM),
        verifier=FakeVerifier([0]),
        clock=rig.clock,
        audit=rig.audit,
        health=health,
        settings=SupervisorSettings(error_backoff_s=10, restart_after=2, restart_grace_s=20),
        restarter=restarter,
    )
    final = await drive(rig.clock, supervisor.run(), step=5.0)
    assert final is GoalState.COMPLETED
    assert len(restarter.calls) == 1
    codes = [
        e.get("code")
        for e in map(json.loads, rig.store.events_path(rig.goal_id).read_text().splitlines())
        if e["type"] == "warning"
    ]
    assert "goal.model_restart" in codes
    assert "goal.model_restarted" in codes
    assert "goal.infrastructure_back" in codes
    record = rig.store.load_record(rig.goal_id)
    assert record.sessions == 1
    assert record.outage is None


@dataclass
class CountingHousekeeper:
    calls: int = 0
    answer: str | None = "removed 3 trace"

    async def tidy(self) -> str | None:
        self.calls += 1
        return self.answer


async def test_the_housekeeper_is_asked_at_every_checkpoint(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    keeper = CountingHousekeeper()
    supervisor = GoalSupervisor(
        rig.goal_id,
        store=rig.store,
        runner=rig.runner(ScriptedSession(tokens=10), CLAIM),
        verifier=FakeVerifier([0]),
        clock=rig.clock,
        housekeeper=keeper,
    )
    assert await drive(rig.clock, supervisor.run()) is GoalState.COMPLETED
    assert keeper.calls == 2
    text = rig.store.events_path(rig.goal_id).read_text()
    assert "goal.housekeeping" in text


async def test_the_owner_note_names_a_live_supervisor_only(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    store = rig.store
    supervisor = rig.supervisor(rig.runner(ScriptedSession(seconds=100), CLAIM))
    task = asyncio.ensure_future(supervisor.run())
    # The note is written (in a worker thread) right after the lock is taken.
    for _ in range(200):
        await asyncio.sleep(0.005)
        if store.running(rig.goal_id) and (store.owner(rig.goal_id) or {}).get("pid"):
            break
    owner = store.owner(rig.goal_id)
    assert owner is not None
    assert isinstance(owner.get("pid"), int)
    # A live supervisor's note cannot be removed: its lock cannot be taken.
    assert not store.clear_stale_owner(rig.goal_id)
    assert (store.home(rig.goal_id) / "run.owner").exists()
    await drive(rig.clock, task)
    assert store.owner(rig.goal_id) is None
    assert not (store.home(rig.goal_id) / "run.owner").exists()
    # A note left by a supervisor that died (lock free) is stale and goes.
    store.write_owner(rig.goal_id, "2026-01-01T00:00:00Z")
    assert store.owner(rig.goal_id) is None
    assert store.clear_stale_owner(rig.goal_id)


async def test_goal_roots_remember_their_workspace(tmp_path: Path) -> None:
    rig = await make_rig(tmp_path)
    found = known_workspaces(rig.store.root.parent)
    assert found == ((rig.store.root, rig.workspace),)
    (rig.store.root.parent / "other").mkdir()
    (rig.store.root.parent / "broken").mkdir()
    (rig.store.root.parent / "broken" / "workspace.json").write_text("{not json")
    assert known_workspaces(rig.store.root.parent) == found
    assert known_workspaces(tmp_path / "nowhere") == ()


def test_event_streams_rotate_and_readers_start_again(tmp_path: Path) -> None:
    store = GoalStore(tmp_path / "root", tmp_path / "ws", max_event_bytes=100)
    goal = GoalId("goal_01JDV5Q8K0000000000000000A")
    path = store.events_path(goal)
    for number in range(10):
        store.append_event(goal, json.dumps({"seq": number, "pad": "x" * 20}))
    assert path.stat().st_size <= 100 + 60
    assert path.with_name("events.1.jsonl").is_file()
    lines, offset = store.read_events(goal, 10_000)
    assert lines  # the stream is shorter than the offset: read from its start
    assert offset == path.stat().st_size
    assert not rotate_events(path, 10_000)
    assert not rotate_events(tmp_path / "missing.jsonl", 1)


async def test_a_server_that_always_times_out_stops_the_goal_by_its_budget(
    tmp_path: Path,
) -> None:
    # #31 review: a read timeout comes after the server read the prompt, so it is
    # charged; a goal whose requests always time out (while GET /models answers)
    # must run out of tokens, not loop for free until the wall clock ends it.
    rig = await make_rig(tmp_path, tokens=20_000, wall_clock_s=30 * 86_400)
    timing_out = ScriptedSession(
        error=f"{MODEL_DOWN}: timed out (ReadTimeout)",
        infrastructure=True,
        tokens=4_000,
        charge_failure=True,
    )
    supervisor = GoalSupervisor(
        rig.goal_id,
        store=rig.store,
        runner=rig.runner(timing_out),
        verifier=FakeVerifier([0]),
        clock=rig.clock,
        health=ScriptedHealth([None]),
        settings=SupervisorSettings(error_backoff_s=5),
    )
    started = rig.clock.now()
    final = await drive(rig.clock, supervisor.run(), step=5.0)
    assert final is GoalState.FAILED
    record = rig.store.load_record(rig.goal_id)
    assert "token budget" in (record.reason or "")
    assert (rig.clock.now() - started).total_seconds() < 86_400


def test_a_follower_loses_nothing_when_the_stream_rotates(tmp_path: Path) -> None:
    # #31 review: after a rotation the new stream can grow past the follower's old
    # offset before it reads again; it must still see every event once, in order.
    store = GoalStore(tmp_path / "root", tmp_path / "ws", max_event_bytes=400)
    goal = GoalId("goal_01JDV5Q8K0000000000000000A")
    seen: list[int] = []
    cursor = store.events_cursor(goal)
    for number in range(1, 61):
        store.append_event(goal, json.dumps({"seq": number, "pad": "y" * 30}))
        if number % 5 == 0:  # the stream grows past the old offset between reads
            lines, cursor = store.follow_events(goal, cursor)
            seen += [json.loads(line)["seq"] for line in lines]
    lines, cursor = store.follow_events(goal, cursor)
    seen += [json.loads(line)["seq"] for line in lines]
    assert seen == list(range(1, 61))
    assert store.events_path(goal).with_name("events.1.jsonl").is_file()
    assert store.follow_events(goal, cursor)[0] == []


async def test_a_pending_denial_blocks_the_goal_only_after_the_outage(tmp_path: Path) -> None:
    # Review of PR #114: a request nobody could answer, then the model server went
    # away. The outage is waited out first (no BLOCKED before it), then the goal
    # waits for the user, and no further session runs.
    rig = await make_rig(tmp_path)
    denied = "an action needs your approval and nobody could be asked: write (...)"
    outage = ScriptedSession(error=DOWN, infrastructure=True, pending_block=denied)
    runner = rig.runner(outage, CLAIM)
    health = ScriptedHealth([DOWN, DOWN, None])
    supervisor = GoalSupervisor(
        rig.goal_id,
        store=rig.store,
        runner=runner,
        verifier=FakeVerifier([0]),
        clock=rig.clock,
        health=health,
    )
    final = await drive(rig.clock, supervisor.run(), step=5.0)
    assert final is GoalState.BLOCKED
    assert health.checks == 3  # waited until the server answered again
    assert len(runner.requests) == 1
    record = rig.store.load_record(rig.goal_id)
    assert record.outage is None
    assert record.pending_block is None
    assert record.blocked_reason == denied
    assert record.sessions == 0  # the outage gave the session back
