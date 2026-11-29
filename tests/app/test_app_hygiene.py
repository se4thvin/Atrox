"""``atrox gc``: old files go, nothing a running session or supervisor holds does."""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from app_fixtures import make_config, make_workspace

from atrox.app.hygiene import AutoHousekeeper, Hygiene, HygieneReport
from atrox.core import AtroxConfig, FakeClock, FileLock, GoalId, IdGenerator
from atrox.goals import GoalStore
from atrox.safety import Actor, AuditLog, Quarantine

DAY = 86_400.0


def clock() -> FakeClock:
    return FakeClock(datetime.now(UTC).replace(microsecond=0))


def aged(path: Path, days: float, *, data: bytes = b"x", now: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    stamp = (now if now is not None else datetime.now(UTC).timestamp()) - days * DAY
    os.utime(path, (stamp, stamp))
    return path


def session_id(days_ago: float = 0.0) -> str:
    ms = int((datetime.now(UTC).timestamp() - days_ago * DAY) * 1000)
    return f"ses_{IdGenerator(time_ms=lambda: ms).ulid()}"


def config(tmp_path: Path, **hygiene: object) -> AtroxConfig:
    return make_config(tmp_path, hygiene=dict(hygiene))


async def collect(cfg: AtroxConfig, *workspaces: Path, dry_run: bool = False) -> HygieneReport:
    return await Hygiene(cfg, clock=clock(), workspaces=workspaces, dry_run=dry_run).collect()


async def test_old_traces_go_but_a_live_one_stays(tmp_path: Path) -> None:
    cfg = config(tmp_path, traces_max_age_days=7)
    traces = tmp_path / "home" / "traces"
    old, live, new = session_id(30), session_id(20), session_id(0)
    for sid, days in ((old, 30), (live, 20), (new, 0)):
        aged(traces / f"{sid}.jsonl", days)
        aged(traces / f"{sid}.metrics.jsonl", days)
    with FileLock(traces / f"{live}.jsonl.lock"):
        report = await Hygiene(cfg, clock=clock()).collect()
    gone = {Path(item.path).name for item in report.removed}
    assert gone == {f"{old}.jsonl", f"{old}.metrics.jsonl"}
    assert (traces / f"{live}.jsonl").exists()
    assert str(traces / f"{live}.jsonl") in report.live
    assert (traces / f"{new}.jsonl").exists()


async def test_traces_over_the_size_cap_go_oldest_first(tmp_path: Path) -> None:
    cfg = config(tmp_path, traces_max_bytes=2500, traces_max_age_days=0)
    traces = tmp_path / "home" / "traces"
    ids = [session_id(days) for days in (5, 4, 3, 2)]
    for index, sid in enumerate(ids):
        aged(traces / f"{sid}.jsonl", 5 - index, data=b"x" * 1000)
    report = await Hygiene(cfg, clock=clock()).collect()
    assert sorted(Path(r.path).name for r in report.removed) == sorted(
        [f"{ids[0]}.jsonl", f"{ids[1]}.jsonl"]
    )
    assert all(item.why == "size" for item in report.removed)


async def test_old_sessions_go_unless_open_or_named_by_a_goal(tmp_path: Path) -> None:
    cfg = config(tmp_path, sessions_max_age_days=30)
    sessions = tmp_path / "home" / "sessions"
    old, open_one, recent = session_id(60), session_id(50), session_id(1)
    for sid, days in ((old, 60), (open_one, 50), (recent, 1)):
        aged(sessions / f"{sid}.jsonl", days)
    with FileLock(sessions / f"{open_one}.jsonl.lock"):
        report = await Hygiene(cfg, clock=clock()).collect()
    assert [Path(item.path).name for item in report.removed] == [f"{old}.jsonl"]
    assert (sessions / f"{open_one}.jsonl").exists()
    assert (sessions / f"{recent}.jsonl").exists()


async def test_spilled_output_newer_than_a_live_session_is_kept(tmp_path: Path) -> None:
    cfg = config(tmp_path, spill_max_age_days=7)
    workspace = make_workspace(tmp_path)
    out = workspace / ".agent" / "logs" / "out"
    ancient = aged(out / "out_a.log", 40)
    old = aged(out / "out_b.log", 20)
    fresh = aged(out / "out_c.log", 1)
    aged(out / "notes.txt", 40)  # not spilled output
    sessions = tmp_path / "home" / "sessions"
    running = session_id(30)  # started 30 days ago and still running
    aged(sessions / f"{running}.jsonl", 0)
    with FileLock(sessions / f"{running}.jsonl.lock"):
        report = await collect(cfg, workspace)
    assert [Path(r.path).name for r in report.removed] == ["out_a.log"]
    assert not ancient.exists()
    assert old.exists()  # the running session may point at it
    assert fresh.exists()
    assert (out / "notes.txt").exists()
    report = await collect(cfg, workspace)  # nothing runs now
    assert [Path(r.path).name for r in report.removed] == ["out_b.log"]


async def test_spilled_output_over_the_cap_goes_oldest_first(tmp_path: Path) -> None:
    cfg = config(tmp_path, spill_max_age_days=0, spill_max_bytes=2048)
    workspace = make_workspace(tmp_path)
    out = workspace / ".agent" / "logs" / "out"
    for index in range(4):
        aged(out / f"out_{index}.log", 4 - index, data=b"y" * 1024)
    report = await collect(cfg, workspace)
    assert sorted(Path(r.path).name for r in report.removed) == ["out_0.log", "out_1.log"]
    assert sum(p.stat().st_size for p in out.iterdir()) <= 2048


async def test_a_dry_run_changes_nothing(tmp_path: Path) -> None:
    cfg = config(tmp_path, traces_max_age_days=1)
    path = aged(tmp_path / "home" / "traces" / f"{session_id(9)}.jsonl", 9)
    report = await Hygiene(cfg, clock=clock(), dry_run=True).collect()
    assert report.removed
    assert path.exists()
    assert report.summary().startswith("would remove 1 trace")


async def test_goal_files_of_a_running_goal_are_left_to_its_supervisor(tmp_path: Path) -> None:
    cfg = config(tmp_path, verify_logs_kept=2, goal_events_max_bytes=1024)
    workspace = make_workspace(tmp_path)
    store = GoalStore(tmp_path / "home" / "goals" / "ws1", workspace)
    store.remember_workspace()
    idle, busy = (GoalId(f"goal_{IdGenerator().ulid()}") for _ in range(2))
    for goal in (idle, busy):
        home = store.home(goal)
        for number in range(5):
            aged(home / "verify" / f"{number:04d}.log", 1)
        aged(home / "events.jsonl", 1, data=b'{"seq":1}\n' * 200)
        aged(home / "run.owner", 1, data=b'{"pid":1}')
    with FileLock(store.home(busy) / "run.lock"):
        report = await Hygiene(cfg, clock=clock()).collect()
    assert sorted(p.name for p in (store.home(idle) / "verify").iterdir()) == [
        "0003.log",
        "0004.log",
    ]
    assert not (store.home(idle) / "run.owner").exists()
    assert (store.home(idle) / "events.1.jsonl").exists()
    assert str(store.home(idle) / "events.jsonl") in report.rotated
    assert len(list((store.home(busy) / "verify").iterdir())) == 5
    assert (store.home(busy) / "run.owner").exists()


async def test_old_quarantined_versions_and_leftover_temp_files_go(tmp_path: Path) -> None:
    cfg = config(tmp_path, quarantine_max_age_days=30, temp_max_age_s=60)
    now = clock()
    directory = tmp_path / "home" / "integrity" / "ws1" / "quarantine"
    then = now.now().timestamp() - 40 * DAY
    old = Quarantine(directory, now=lambda: then)
    old.keep(".git/hooks/pre-commit", b"old")
    Quarantine(directory).keep(".vscode/tasks.json", b"new")
    temp = aged(tmp_path / "home" / "goals" / "ws1" / ".state.json.0123456789abcdef.tmp", 1)
    report = await Hygiene(cfg, clock=now).collect()
    kinds = report.counts()
    assert kinds == {"quarantine": 1, "temp": 1}
    listing = Quarantine(directory).listing()
    assert [f.path for f in listing.files] == [".vscode/tasks.json"]
    assert listing.dropped == 1
    assert not temp.exists()


async def test_the_audit_log_is_archived_never_deleted(tmp_path: Path) -> None:
    cfg = config(tmp_path, audit_archive_bytes=2048)
    now = clock()
    log = AuditLog(tmp_path / "home" / "audit", clock=now)
    for number in range(40):
        log.append(actor=Actor.USER, action="test.note", details={"n": number, "pad": "z" * 40})
    report = await Hygiene(cfg, clock=now).collect()
    assert report.archived
    assert (tmp_path / "home" / "audit" / "archive").is_dir()
    verified = AuditLog(tmp_path / "home" / "audit", clock=now).verify()
    assert verified.ok
    assert verified.records >= 40


async def test_the_automatic_clean_up_runs_once_per_interval(tmp_path: Path) -> None:
    cfg = config(tmp_path, traces_max_age_days=1, auto_interval_s=3600)
    now = clock()
    traces = tmp_path / "home" / "traces"
    aged(traces / f"{session_id(5)}.jsonl", 5)
    housekeeper = AutoHousekeeper(cfg, now)
    first = await housekeeper.tidy()
    assert first is not None
    assert "1 trace" in first
    aged(traces / f"{session_id(5)}.jsonl", 5)
    assert await housekeeper.tidy() is None  # not due yet
    now.advance(3601)
    assert await housekeeper.tidy() is not None
    stamp = json.loads((tmp_path / "home" / "hygiene" / "last_run.json").read_text())
    assert "at" in stamp
    off = AutoHousekeeper(config(tmp_path, auto=False), now)
    assert not off.due()
    with FileLock(tmp_path / "home" / "hygiene" / "gc.lock"):
        now.advance(7200)
        assert await housekeeper.tidy() is None  # another process cleans up


async def test_lock_files_go_with_their_files_and_orphans_go_too(tmp_path: Path) -> None:
    cfg = config(tmp_path, traces_max_age_days=1, sessions_max_age_days=1)
    traces, sessions = tmp_path / "home" / "traces", tmp_path / "home" / "sessions"
    old, orphan, live = session_id(5), session_id(4), session_id(3)
    aged(traces / f"{old}.jsonl", 5)
    aged(traces / f"{old}.jsonl.lock", 5, data=b"")
    aged(traces / f"{orphan}.jsonl.lock", 4, data=b"")  # its trace is long gone
    aged(sessions / f"{old}.jsonl", 5)
    aged(sessions / f"{old}.jsonl.lock", 5, data=b"")
    aged(sessions / f"{live}.jsonl", 0)
    with FileLock(sessions / f"{live}.jsonl.lock"):
        report = await Hygiene(cfg, clock=clock()).collect()
        assert (sessions / f"{live}.jsonl.lock").exists()
    assert sorted(p.name for p in traces.iterdir()) == []
    assert sorted(p.name for p in sessions.iterdir()) == [f"{live}.jsonl", f"{live}.jsonl.lock"]
    assert report.locks == 3
    assert "lock" not in report.counts()


async def test_sessions_over_the_size_cap_go_oldest_first(tmp_path: Path) -> None:
    cfg = config(tmp_path, sessions_max_age_days=0, sessions_max_bytes=2048)
    sessions = tmp_path / "home" / "sessions"
    ids = [session_id(days) for days in (4, 3, 2, 1)]
    for index, sid in enumerate(ids):
        aged(sessions / f"{sid}.jsonl", 4 - index, data=b"s" * 1024)
    report = await Hygiene(cfg, clock=clock()).collect()
    assert sorted(Path(r.path).name for r in report.removed) == sorted(
        [f"{ids[0]}.jsonl", f"{ids[1]}.jsonl"]
    )


def test_a_summary_names_what_was_done() -> None:
    assert HygieneReport().summary() == "nothing to clean up"
    packed = HygieneReport(snapshots=[("ws", 0, 4096)])
    assert packed.summary() == "packed the snapshot store; 4.0 KiB freed"
    assert packed.did_anything
    assert not HygieneReport(live=["x"]).did_anything
