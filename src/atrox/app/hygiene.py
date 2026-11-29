"""Disk and log hygiene: ``atrox gc`` and the clean-up goal supervisors run on their own.

An agent that works for days writes a lot: a trace and a session file per session,
spilled tool output in the workspace, snapshots before every write step, an audit
record for every decision, goal event streams and verifier logs. Each of them is
capped or rotated where it is written (traces at ``tracing.max_bytes``, audit
segments, the quarantine, goal event streams at ``hygiene.goal_events_max_bytes``),
but the *number* of files only grows. :class:`Hygiene` removes what is old, by the
limits of ``[hygiene]``:

========================  ==========================================================
traces                    ``<home>/traces``: older than ``traces_max_age_days``, then
                          the oldest while all of them are over ``traces_max_bytes``
sessions                  ``<home>/sessions``: not written for
                          ``sessions_max_age_days``
spilled output            ``<workspace>/.agent/logs/out``: older than
                          ``spill_max_age_days``, then the oldest while over
                          ``spill_max_bytes``
goal files                event streams over the cap are rotated, verifier logs past
                          the newest ``verify_logs_kept`` removed, a ``run.owner``
                          left by a dead supervisor removed
snapshots                 ``SnapshotStore.gc`` per known workspace (age, per session)
audit log                 **archived**, never deleted (``AuditLog.archive``) once over
                          ``audit_archive_bytes``
quarantine                versions older than ``quarantine_max_age_days``
temporary files           ``.<name>.<hex>.tmp`` of an interrupted atomic write, older
                          than ``temp_max_age_s``
========================  ==========================================================

**Nothing a running session needs is removed.** Session and trace files are removed
only while holding their lock (the lock their writer holds for as long as it runs:
a live session's files cannot be taken); goal files only while holding the goal's
run lock, except the rotation a supervisor does itself; spilled output newer than
the oldest live session is kept, since that session's history may point at it. On
Windows a file that is open cannot be deleted at all, which is a second guard.

Known workspaces are the current one and every workspace that has goals
(``<home>/goals/*/workspace.json``).

:class:`AutoHousekeeper` is the supervisor's :class:`~atrox.goals.ports.Housekeeper`:
at most once per ``auto_interval_s`` for the whole home (a lock and a time stamp
under ``<home>/hygiene``), it runs the same clean-up.
"""

import asyncio
import contextlib
import functools
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

from atrox.app.paths import AppPaths
from atrox.app.safetyctl import open_snapshot_store
from atrox.core import (
    AtroxConfig,
    AtroxError,
    Clock,
    FileLock,
    FileLockedError,
    HygieneConfig,
    atomic_write_bytes,
    canonical_json,
)
from atrox.events import format_ts
from atrox.goals import GOALS_DIR, GoalStore, known_workspaces
from atrox.goals.keeper import parse_ts
from atrox.goals.store import rotate_events
from atrox.memory import AgentDir, MemoryStoreError
from atrox.safety import ArchivePolicy, AuditLog, Quarantine, RetentionPolicy, store_dir_for
from atrox.sandbox import ProcessRunner

__all__ = ["AutoHousekeeper", "Hygiene", "HygieneReport", "Removed"]

_DAY_S: Final[float] = 86_400.0
_KIB: Final[int] = 1024
_TEMP: Final[re.Pattern[str]] = re.compile(r"^\..+\.[0-9a-f]{16}\.tmp$")
_SPILL: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}\.log$")
_SESSION: Final[re.Pattern[str]] = re.compile(r"^(ses_[0-9A-HJKMNP-TV-Z]{26})\.jsonl$")
_TRACE: Final[re.Pattern[str]] = re.compile(
    r"^(ses_[0-9A-HJKMNP-TV-Z]{26})\.(?:jsonl|metrics\.jsonl)$"
)
_GOAL: Final[re.Pattern[str]] = re.compile(r"^goal_[0-9A-HJKMNP-TV-Z]{26}$")
_CROCKFORD: Final[str] = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_ULID_TIME_CHARS: Final[int] = 10
_SPILL_DIR: Final[str] = "logs/out"
_STAMP: Final[str] = "last_run.json"
_LOCK: Final[str] = "gc.lock"
_SKIP_TEMP_DIRS: Final[frozenset[str]] = frozenset({"snapshots"})


@dataclass(frozen=True, slots=True)
class Removed:
    """One file (or a set of files of one session) removed.

    Attributes:
        kind: ``trace``, ``session``, ``spill``, ``verify_log``, ``owner``, ``temp``,
            ``quarantine``.
        path: What was removed.
        size: Its bytes.
        why: ``age`` or ``size`` (over the cap), or ``stale``.
    """

    kind: str
    path: str
    size: int
    why: str


@dataclass(slots=True)
class HygieneReport:
    """What a clean-up did (or, with ``dry_run``, would do).

    Attributes:
        dry_run: Nothing was changed.
        removed: The files removed.
        live: Files kept because a running session or supervisor holds them.
        rotated: Goal event streams rotated.
        archived: Audit segments moved to ``archive/``.
        snapshots: Per workspace, the snapshots dropped and the bytes freed.
        errors: What could not be done (one line each); the rest still was.
        locks: Empty lock files removed with their files (or left without one).
        skipped: What a dry run did not look at (one line each).
    """

    dry_run: bool = False
    removed: list[Removed] = field(default_factory=list)
    live: list[str] = field(default_factory=list)
    rotated: list[str] = field(default_factory=list)
    archived: list[str] = field(default_factory=list)
    snapshots: list[tuple[str, int, int]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    locks: int = 0
    skipped: list[str] = field(default_factory=list)

    @property
    def freed(self) -> int:
        """Bytes freed (removed files and snapshot stores)."""
        return sum(item.size for item in self.removed) + sum(
            freed for _, _, freed in self.snapshots
        )

    def counts(self) -> dict[str, int]:
        """Removed files by kind."""
        counts: dict[str, int] = {}
        for item in self.removed:
            counts[item.kind] = counts.get(item.kind, 0) + 1
        return counts

    def summary(self) -> str:
        """One line for a person."""
        verb = "would remove" if self.dry_run else "removed"
        counts = self.counts()
        parts = [f"{count} {kind}" for kind, count in sorted(counts.items())]
        dropped = sum(count for _, count, _ in self.snapshots)
        if dropped:
            parts.append(f"{dropped} snapshot(s)")
        if self.rotated:
            parts.append(f"rotated {len(self.rotated)} goal event stream(s)")
        if self.archived:
            parts.append(f"archived {len(self.archived)} audit segment(s)")
        if parts:
            return f"{verb} {', '.join(parts)}; {_size(self.freed)} freed"
        if self.snapshots:
            return f"packed the snapshot store; {_size(self.freed)} freed"
        return "nothing to clean up"

    @property
    def did_anything(self) -> bool:
        """Whether anything was (or would be) removed, rotated, archived or packed."""
        return bool(self.removed or self.rotated or self.archived or self.snapshots)

    def to_json(self) -> dict[str, Any]:
        """The JSON form (``atrox gc --json``)."""
        return {
            "dry_run": self.dry_run,
            "freed_bytes": self.freed,
            "removed": [
                {"kind": r.kind, "path": r.path, "size": r.size, "why": r.why} for r in self.removed
            ],
            "live": list(self.live),
            "rotated": list(self.rotated),
            "archived": list(self.archived),
            "snapshots": [
                {"workspace": ws, "removed": count, "freed_bytes": freed}
                for ws, count, freed in self.snapshots
            ],
            "errors": list(self.errors),
            "locks_removed": self.locks,
            "skipped": list(self.skipped),
        }


def _ulid_ms(text: str) -> int | None:
    """The millisecond time stamp of the ULID after an id's prefix."""
    _, _, ulid = text.partition("_")
    head = ulid[:_ULID_TIME_CHARS].upper()
    if len(head) != _ULID_TIME_CHARS:
        return None
    value = 0
    for char in head:
        digit = _CROCKFORD.find(char)
        if digit < 0:
            return None
        value = value * 32 + digit
    return value


def _size(count: int) -> str:
    value = float(count)
    for unit in ("B", "KiB", "MiB"):
        if value < _KIB:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= _KIB
    return f"{value:.1f} GiB"


def _held(lock_path: Path) -> FileLock | None:
    """Take the lock at ``lock_path`` if nobody holds it (``None`` if somebody does)."""
    lock = FileLock(lock_path)
    try:
        lock.acquire()
    except (FileLockedError, OSError):
        return None
    return lock


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.lstat()
    except OSError:
        return None


class Hygiene:
    """Removes what is old by the limits of ``[hygiene]``; see the module docstring."""

    def __init__(  # noqa: PLR0913 - the inputs of one clean-up
        self,
        config: AtroxConfig,
        *,
        clock: Clock,
        workspaces: Sequence[Path] = (),
        env: Mapping[str, str] | None = None,
        runner: ProcessRunner | None = None,
        dry_run: bool = False,
    ) -> None:
        """Prepare a clean-up.

        Args:
            config: The configuration (``paths.home``, ``[hygiene]``).
            clock: Time source (ages).
            workspaces: Workspaces whose spilled output and snapshots are looked at,
                besides those that have goals.
            env: Environment git inherits ``PATH`` from (snapshots).
            runner: Runs git (snapshots); the real process runner by default.
            dry_run: Only report what would go.
        """
        self._config: Final[AtroxConfig] = config
        self._policy: Final[HygieneConfig] = config.hygiene
        self._paths: Final[AppPaths] = AppPaths.from_config(config)
        self._clock: Final[Clock] = clock
        self._env: Final[Mapping[str, str] | None] = env
        self._runner: Final[ProcessRunner | None] = runner
        self._dry: Final[bool] = dry_run
        self._extra: Final[tuple[Path, ...]] = tuple(workspaces)

    def workspaces(self) -> tuple[Path, ...]:
        """The workspaces looked at: those given and those that have goals."""
        seen: dict[str, Path] = {}
        known = [ws for _, ws in known_workspaces(self._paths.home / GOALS_DIR)]
        for workspace in (*self._extra, *known):
            with contextlib.suppress(OSError):
                resolved = workspace.resolve()
                seen.setdefault(os.path.normcase(str(resolved)), resolved)
        return tuple(seen.values())

    async def collect(self) -> HygieneReport:
        """Clean up (or say what would go); never raises for one thing that fails."""
        report = HygieneReport(dry_run=self._dry)
        workspaces = await asyncio.to_thread(self.workspaces)
        await asyncio.to_thread(self._files, report, workspaces)
        await self._snapshots(report, workspaces)
        return report

    # --- files --------------------------------------------------------------------------

    def _files(self, report: HygieneReport, workspaces: Sequence[Path]) -> None:
        now_s = self._clock.now().timestamp()
        live_since = self._live_sessions(report)
        steps: list[Callable[[], None]] = [
            lambda: self._traces(report, now_s),
            lambda: self._sessions(report, now_s),
            lambda: self._goals(report),
            lambda: self._quarantine(report, now_s),
            lambda: self._temporaries(report, now_s),
            lambda: self._audit(report),
        ]
        steps.extend(
            functools.partial(self._spill, report, workspace, now_s, live_since)
            for workspace in workspaces
        )
        for step in steps:
            try:
                step()
            except (AtroxError, OSError) as exc:
                report.errors.append(f"{type(exc).__name__}: {exc}")

    def _live_sessions(self, report: HygieneReport) -> float | None:
        """The start (seconds) of the oldest session that runs now, if any runs."""
        directory = self._paths.sessions
        oldest: float | None = None
        if not directory.is_dir():
            return None
        for entry in directory.iterdir():
            match = _SESSION.match(entry.name)
            if match is None:
                continue
            lock = _held(entry.with_name(entry.name + ".lock"))
            if lock is not None:
                lock.release()
                continue
            report.live.append(str(entry))
            started = _ulid_ms(match.group(1))
            if started is not None:
                seconds = started / 1000
                oldest = seconds if oldest is None else min(oldest, seconds)
        return oldest

    def _remove(self, report: HygieneReport, kind: str, path: Path, size: int, why: str) -> None:
        if not self._dry:
            try:
                path.unlink()
            except FileNotFoundError:
                return
            except OSError as exc:
                report.errors.append(f"cannot remove {path}: {exc}")
                return
        report.removed.append(Removed(kind, str(path), size, why))

    def _drop(
        self,
        report: HygieneReport,
        kind: str,
        files: Sequence[tuple[Path, int]],
        why: str,
        lock: FileLock,
    ) -> None:
        """Remove ``files`` and then their lock file (``lock`` is held on entry, released)."""
        try:
            for path, size in files:
                self._remove(report, kind, path, size, why)
        finally:
            self._drop_lock(report, lock)

    def _drop_lock(self, report: HygieneReport, lock: FileLock) -> None:
        """Release ``lock`` and remove its file.

        Removed while still held where the system allows it (POSIX), so a process
        that opens the path afterwards gets a new file. A process that opened the old
        file before the removal and locks it after the release holds a lock nobody
        else sees; that is harmless here, since the files removed belong to sessions
        that are over and session ids are never reused. Windows refuses to remove an
        open file, so there it goes after the release, and only if nobody has it open.
        """
        path = lock.path
        if self._dry:
            lock.release()
            report.locks += 1
            return
        try:
            path.unlink()
            gone = True
        except OSError:
            gone = False
        lock.release()
        if not gone:
            try:
                path.unlink()
                gone = True
            except OSError:
                gone = False
        if gone:
            report.locks += 1

    def _orphan_locks(self, report: HygieneReport, directory: Path) -> None:
        """Lock files whose data file is gone (removed by an older ATROX, by hand)."""
        for entry in sorted(directory.glob("*.jsonl.lock")):
            if entry.with_name(entry.name.removesuffix(".lock")).exists():
                continue
            lock = _held(entry)
            if lock is not None:
                self._drop_lock(report, lock)

    def _traces(self, report: HygieneReport, now_s: float) -> None:
        directory = self._paths.traces
        if not directory.is_dir():
            return
        groups: dict[str, list[tuple[Path, int, float]]] = {}
        for entry in directory.iterdir():
            match = _TRACE.match(entry.name)
            info = _stat(entry) if match is not None else None
            if match is not None and info is not None:
                groups.setdefault(match.group(1), []).append((entry, info.st_size, info.st_mtime))
        policy = self._policy
        cutoff = now_s - policy.traces_max_age_days * _DAY_S
        total = sum(size for files in groups.values() for _, size, _ in files)
        # Oldest first: by the newest write of each session's files.
        ordered = sorted(groups.items(), key=lambda item: max(f[2] for f in item[1]))
        for session_id, files in ordered:
            newest = max(mtime for _, _, mtime in files)
            size = sum(size for _, size, _ in files)
            if policy.traces_max_age_days and newest < cutoff:
                why = "age"
            elif total > policy.traces_max_bytes:
                why = "size"
            else:
                continue
            lock = _held(directory / f"{session_id}.jsonl.lock")
            if lock is None:
                report.live.append(str(directory / f"{session_id}.jsonl"))
                continue
            self._drop(report, "trace", [(path, size) for path, size, _ in files], why, lock)
            total -= size
        self._orphan_locks(report, directory)

    def _sessions(self, report: HygieneReport, now_s: float) -> None:
        directory = self._paths.sessions
        if not directory.is_dir():
            return
        policy = self._policy
        cutoff = now_s - policy.sessions_max_age_days * _DAY_S
        needed = self._goal_sessions()
        files: list[tuple[Path, int, float, str]] = []
        for entry in directory.iterdir():
            match = _SESSION.match(entry.name)
            info = _stat(entry) if match is not None else None
            if match is not None and info is not None:
                files.append((entry, info.st_size, info.st_mtime, match.group(1)))
        files.sort(key=lambda item: item[2])
        total = sum(size for _, size, _, _ in files)
        for entry, size, mtime, session_id in files:
            if policy.sessions_max_age_days and mtime < cutoff:
                why = "age"
            elif total > policy.sessions_max_bytes:
                why = "size"
            else:
                continue
            if session_id in needed:
                continue
            lock = _held(entry.with_name(entry.name + ".lock"))
            if lock is None:
                report.live.append(str(entry))
                continue
            self._drop(report, "session", [(entry, size)], why, lock)
            total -= size
        self._orphan_locks(report, directory)

    def _goal_sessions(self) -> set[str]:
        """Sessions a goal still names as running (a crash's; kept for the report)."""
        needed: set[str] = set()
        for store in self._goal_stores():
            for record in store.iter_records():
                if record.current_session:
                    needed.add(record.current_session)
        return needed

    def _goal_stores(self) -> Iterable[GoalStore]:
        goals_dir = self._paths.home / GOALS_DIR
        if not goals_dir.is_dir():
            return
        named = dict(known_workspaces(goals_dir))
        for root in sorted(goals_dir.iterdir()):
            if root.is_dir():
                yield GoalStore(root, named.get(root, root))

    def _goals(self, report: HygieneReport) -> None:
        policy = self._policy
        for store in self._goal_stores():
            for goal_dir in sorted(store.root.iterdir()):
                if not _GOAL.match(goal_dir.name) or not goal_dir.is_dir():
                    continue
                lock = _held(goal_dir / "run.lock")
                if lock is None:
                    continue  # its supervisor rotates and owns these files
                try:
                    owner = goal_dir / "run.owner"
                    info = _stat(owner)
                    if info is not None:
                        self._remove(report, "owner", owner, info.st_size, "stale")
                    taken = goal_dir / "control.json.taken"
                    info = _stat(taken)
                    if info is not None:
                        self._remove(report, "owner", taken, info.st_size, "stale")
                    events = goal_dir / "events.jsonl"
                    info = _stat(events)
                    if info is not None and info.st_size > policy.goal_events_max_bytes:
                        if not self._dry:
                            rotate_events(events, policy.goal_events_max_bytes)
                        report.rotated.append(str(events))
                    self._verify_logs(report, goal_dir / "verify")
                finally:
                    lock.release()

    def _verify_logs(self, report: HygieneReport, directory: Path) -> None:
        if not directory.is_dir():
            return
        logs = sorted(p for p in directory.iterdir() if p.suffix == ".log" and p.is_file())
        for path in logs[: max(0, len(logs) - self._policy.verify_logs_kept)]:
            info = _stat(path)
            if info is not None:
                self._remove(report, "verify_log", path, info.st_size, "size")

    def _spill(
        self, report: HygieneReport, workspace: Path, now_s: float, live_since: float | None
    ) -> None:
        try:
            directory = AgentDir(workspace).path(_SPILL_DIR)
        except MemoryStoreError:
            return  # a link on the way: not ours to clean
        if not directory.is_dir() or directory.is_symlink():
            return
        policy = self._policy
        files: list[tuple[Path, os.stat_result]] = []
        for entry in directory.iterdir():
            info = _stat(entry) if _SPILL.match(entry.name) else None
            if info is not None and entry.is_file() and not entry.is_symlink():
                files.append((entry, info))
        files.sort(key=lambda item: item[1].st_mtime)
        cutoff = now_s - policy.spill_max_age_days * _DAY_S
        total = sum(info.st_size for _, info in files)
        for path, info in files:
            if live_since is not None and info.st_mtime >= live_since:
                break  # a running session may point at this one and every newer one
            if policy.spill_max_age_days and info.st_mtime < cutoff:
                why = "age"
            elif total > policy.spill_max_bytes:
                why = "size"
            else:
                break
            self._remove(report, "spill", path, info.st_size, why)
            total -= info.st_size

    def _quarantine(self, report: HygieneReport, now_s: float) -> None:
        days = self._policy.quarantine_max_age_days
        base = self._paths.integrity
        if not days or not base.is_dir():
            return
        before_ms = int((now_s - days * _DAY_S) * 1000)
        for workspace_dir in sorted(base.iterdir()):
            directory = workspace_dir / "quarantine"
            if not (directory / "index.json").is_file():
                continue
            quarantine = Quarantine(directory)
            if self._dry:
                gone = tuple(f for f in quarantine.listing().files if f.kept_at_ms < before_ms)
            else:
                gone = quarantine.expire(before_ms)
            for record in gone:
                report.removed.append(
                    Removed("quarantine", f"{directory}:{record.id}", record.size, "age")
                )

    def _temporaries(self, report: HygieneReport, now_s: float) -> None:
        home = self._paths.home
        if not home.is_dir():
            return
        cutoff = now_s - self._policy.temp_max_age_s
        for directory, dirs, files in os.walk(home):
            if Path(directory) == home:
                dirs[:] = [d for d in dirs if d not in _SKIP_TEMP_DIRS]
            for name in files:
                if not _TEMP.match(name):
                    continue
                path = Path(directory) / name
                info = _stat(path)
                if info is not None and info.st_mtime < cutoff:
                    self._remove(report, "temp", path, info.st_size, "stale")

    def _audit(self, report: HygieneReport) -> None:
        directory = self._paths.audit
        if not directory.is_dir():
            return
        live = sorted(directory.glob("audit-*.jsonl"))
        size = sum(info.st_size for info in (_stat(p) for p in live) if info is not None)
        limit = self._policy.audit_archive_bytes
        if size <= limit:
            return
        if self._dry:
            report.archived.extend(p.name for p in live)
            return
        log = AuditLog(directory, clock=self._clock)
        done = log.archive(ArchivePolicy(max_bytes=limit))
        report.archived.extend(done.files)

    # --- snapshots ----------------------------------------------------------------------

    async def _snapshots(self, report: HygieneReport, workspaces: Sequence[Path]) -> None:
        policy = self._policy
        rules = RetentionPolicy(
            keep_last_per_session=policy.snapshots_per_session,
            max_age=timedelta(days=policy.snapshots_max_age_days),
        )
        for workspace in workspaces:
            store_dir = store_dir_for(self._paths.home, workspace)
            if not (store_dir / "git").is_dir():
                continue
            if self._dry:
                report.skipped.append(f"snapshots of {workspace} (a dry run does not run git gc)")
                continue
            try:
                store = open_snapshot_store(
                    self._config, workspace, clock=self._clock, runner=self._runner, env=self._env
                )
                done = await store.gc(rules)
            except (AtroxError, OSError) as exc:
                report.errors.append(f"snapshots of {workspace}: {exc}")
                continue
            freed = max(0, done.bytes_before - done.bytes_after)
            if done.removed or freed:
                report.snapshots.append((str(workspace), len(done.removed), freed))


@dataclass(frozen=True, slots=True)
class AutoHousekeeper:
    """Runs :class:`Hygiene` when it is due (``[hygiene] auto``); a ``Housekeeper``.

    Attributes:
        config: The configuration.
        clock: Time source.
        workspaces: Workspaces looked at besides those that have goals.
        env: Environment for git (snapshots).
        runner: Runs git.
    """

    config: AtroxConfig
    clock: Clock
    workspaces: tuple[Path, ...] = ()
    env: Mapping[str, str] | None = None
    runner: ProcessRunner | None = None

    @property
    def directory(self) -> Path:
        """``<home>/hygiene``: the lock and the time stamp."""
        return AppPaths.from_config(self.config).home / "hygiene"

    def due(self) -> bool:
        """Whether the last clean-up is at least ``auto_interval_s`` ago."""
        if not self.config.hygiene.auto:
            return False
        try:
            data = json.loads((self.directory / _STAMP).read_bytes())
            last = parse_ts(str(data["at"]))
        except (OSError, ValueError, KeyError, TypeError):
            return True
        age = (self.clock.now() - last).total_seconds()
        return age >= self.config.hygiene.auto_interval_s or age < 0

    async def tidy(self) -> str | None:
        """Clean up if due and no other process does; return the summary if it removed any."""
        if not await asyncio.to_thread(self.due):
            return None
        lock = FileLock(self.directory / _LOCK)
        try:
            lock.acquire()
        except (FileLockedError, OSError):
            return None
        try:
            # Stamped first: a clean-up that crashes is not retried in a loop.
            stamp = canonical_json({"at": format_ts(self.clock.now())}).encode("utf-8")
            await asyncio.to_thread(atomic_write_bytes, self.directory / _STAMP, stamp)
            hygiene = Hygiene(
                self.config,
                clock=self.clock,
                workspaces=self.workspaces,
                env=self.env,
                runner=self.runner,
            )
            report = await hygiene.collect()
        finally:
            lock.release()
        if not report.did_anything:
            return None
        return report.summary()
