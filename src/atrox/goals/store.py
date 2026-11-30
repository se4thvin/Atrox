"""Where a goal's files live: the workspace copy, and the pristine copy on the host.

Two places, on purpose::

    <workspace>/.agent/goals/<id>/goal.md      what the user (and the agent) reads;
    <workspace>/.agent/goals/<id>/verify.sh    the status line is a mirror

    <root>/<id>/goal.md                        the approved definition (pristine)
    <root>/<id>/verify.sh                      the approved verifier (pristine)
    <root>/<id>/state.json                     the supervisor's state (atomic)
    <root>/<id>/events.jsonl                   the goal's event stream (watch)
    <root>/<id>/control.json                   a pause/cancel/wake request from another process
    <root>/<id>/jobs.json                      the goal's own background jobs (atrox.goals.jobs)
    <root>/<id>/run.lock                       held while a supervisor runs the goal
    <root>/<id>/run.owner                      who holds it (pid, host, since; informational)
    <root>/<id>/verify/<n>.log                 the full output of each verifier run
    <root>/workspace.json                      the workspace these goals belong to

``workspace.json`` lets ``atrox goal resume --all --all-workspaces`` (run at login)
find every workspace that has goals; it is written whenever a goal is created or a
supervisor starts.

``<root>`` is ``<home>/goals/<workspace key>`` (``atrox.app`` computes it): under
the ATROX home, never mounted into the sandbox. The workspace copy is the one the
user authors and the agent can read; ``.agent/goals`` is protected like the memory
files (read-only in the container, writes by tools denied, foreign changes undone by
the integrity manifest), and on top of that **the supervisor never runs or trusts
the workspace copy**: it builds prompts from the pristine definition and runs the
pristine ``verify.sh``. A workspace copy that differs from it is reported
(:meth:`GoalStore.workspace_digest`) and only becomes the definition when the user
approves it again (``atrox goal approve``).

Every write into the workspace goes through :class:`~atrox.memory.AgentDir`, which
refuses paths that run through a link, and is reported to the integrity witness so
the manifest knows the exact bytes (``atrox.safety.integrity``).
"""

import asyncio
import contextlib
import json
import os
import shutil
import socket
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.core import FileLock, FileLockedError, GoalId, atomic_write_bytes, canonical_json
from atrox.core.fsutil import FileWitness, read_replaced_bytes, truncate_torn_line
from atrox.goals.errors import GoalFileError, GoalNotFoundError
from atrox.goals.jobs import JOBS_FILE, JobRegistry
from atrox.goals.record import GoalRecord
from atrox.goals.spec import (
    GOAL_FILE,
    GOAL_ID_PATTERN,
    VERIFY_FILE,
    GoalSpec,
    definition_digest,
    parse_goal,
    render_goal,
)
from atrox.memory import AgentDir, MemoryStoreError

__all__ = [
    "GOALS_DIR",
    "MAX_SCRIPT_BYTES",
    "WORKSPACE_FILE",
    "EventCursor",
    "GoalStore",
    "WitnessFactory",
    "known_workspaces",
    "rotate_events",
]

GOALS_DIR: Final[str] = "goals"
"""The directory of goals under ``.agent/``."""

MAX_SCRIPT_BYTES: Final[int] = 256 * 1024
_STATE: Final[str] = "state.json"
_EVENTS: Final[str] = "events.jsonl"
_CONTROL: Final[str] = "control.json"
_LOCK: Final[str] = "run.lock"
_WORKSPACE_LOCK: Final[str] = "supervisor.lock"
_ACTIVE: Final[str] = "active"
_PROBE_RETRY_S: Final[float] = 0.02
_PROBE_ATTEMPTS: Final[int] = 100
"""Taking a lock retries this often (two seconds in all): a probe such as
:meth:`GoalStore.running` holds it for an instant, which must not make a supervisor
or a user's operation fail."""
_OWNER: Final[str] = "run.owner"
_ROTATED: Final[str] = "events.1.jsonl"
WORKSPACE_FILE: Final[str] = "workspace.json"
"""The file under a workspace's goals root that names the workspace."""
_VERIFY_LOGS: Final[str] = "verify"
_CONTROL_REQUESTS: Final[frozenset[str]] = frozenset({"pause", "cancel", "wake"})
_WAKE: Final[str] = "wake"

WitnessFactory = Callable[[], FileWitness | None]
"""Returns the integrity witness to tell about a workspace write (opened fresh)."""


def _no_witness() -> FileWitness | None:
    return None


class GoalStore:
    """Reads and writes the files of the goals of one workspace.

    Attributes:
        root: The host directory of this workspace's goals.
        workspace: The workspace on the host.
    """

    def __init__(
        self,
        root: Path,
        workspace: Path,
        *,
        witness: WitnessFactory = _no_witness,
        max_event_bytes: int | None = None,
    ) -> None:
        """Create the store; nothing is touched on disk.

        Args:
            root: ``<home>/goals/<workspace key>``.
            workspace: The workspace on the host.
            witness: Gives the integrity witness for each workspace write.
            max_event_bytes: A goal's event stream larger than this is rotated
                before the next line is appended (:func:`rotate_events`); ``None``
                lets it grow.
        """
        self.root: Final[Path] = root
        self.workspace: Final[Path] = workspace
        self._witness: Final[WitnessFactory] = witness
        self._max_event_bytes: Final[int | None] = max_event_bytes
        self._agent: Final[AgentDir] = AgentDir(workspace)

    # --- paths ------------------------------------------------------------------------

    def home(self, goal_id: GoalId) -> Path:
        """The host directory of ``goal_id``."""
        return self.root / goal_id

    def events_path(self, goal_id: GoalId) -> Path:
        """The goal's event stream."""
        return self.home(goal_id) / _EVENTS

    def job_registry(self, goal_id: GoalId) -> JobRegistry:
        """The goal's own background jobs (``jobs.json`` in its host directory)."""
        return JobRegistry(self.home(goal_id) / JOBS_FILE)

    def workspace_file(self, goal_id: GoalId, name: str) -> Path:
        """The host path of ``.agent/goals/<id>/<name>``.

        Raises:
            GoalFileError: If the path runs through a link.
        """
        try:
            return self._agent.path(f"{GOALS_DIR}/{goal_id}/{name}")
        except MemoryStoreError as exc:
            raise GoalFileError(str(exc)) from exc

    def run_lock(self, goal_id: GoalId) -> FileLock:
        """The lock a running supervisor holds (not acquired)."""
        return FileLock(self.home(goal_id) / _LOCK)

    def workspace_lock(self) -> FileLock:
        """The lock the one running supervisor of the workspace holds (not acquired).

        One active goal per workspace: two goals' sessions would both write it.
        """
        return FileLock(self.root / _WORKSPACE_LOCK)

    def mark_active(self, goal_id: GoalId) -> None:
        """Record which goal holds the workspace lock (its holder calls this).

        Not flushed to disk: it is read only while the lock is held, and a power
        cut releases the lock too.
        """
        atomic_write_bytes(
            self.root / _ACTIVE, goal_id.encode("ascii", errors="replace"), sync=False
        )

    def active_goal(self) -> GoalId | None:
        """The goal a supervisor runs in this workspace right now, if any.

        Probes the workspace lock for an instant (supervisors retry, see
        :func:`take_lock`). A holder whose goal cannot be read is reported as ``?``.
        """
        lock = self.workspace_lock()
        try:
            lock.acquire()
        except (FileLockedError, OSError):
            try:
                text = (self.root / _ACTIVE).read_text(encoding="ascii", errors="replace").strip()
            except OSError:
                text = ""
            return GoalId(text or "?")
        lock.release()
        return None

    def running(self, goal_id: GoalId) -> bool:
        """Whether a supervisor holds the goal's run lock right now."""
        lock = self.run_lock(goal_id)
        try:
            lock.acquire()
        except (FileLockedError, OSError):
            return True
        lock.release()
        return False

    def write_owner(self, goal_id: GoalId, since: str) -> None:
        """Say who holds the run lock (call only while holding it).

        Not flushed to disk, as :meth:`mark_active`: it means nothing once the lock is gone.
        """
        document = {"pid": os.getpid(), "host": socket.gethostname(), "since": since}
        atomic_write_bytes(
            self.home(goal_id) / _OWNER, canonical_json(document).encode("utf-8"), sync=False
        )

    def clear_owner(self, goal_id: GoalId) -> None:
        """Remove ``run.owner`` (the holder is about to release the lock)."""
        with contextlib.suppress(OSError):
            (self.home(goal_id) / _OWNER).unlink()

    def owner(self, goal_id: GoalId) -> dict[str, object] | None:
        """Who holds the run lock, if anybody does (``pid``, ``host``, ``since``).

        A ``run.owner`` whose lock nobody holds is a crash's leftover: ``None``.
        """
        if not self.running(goal_id):
            return None
        try:
            data = json.loads((self.home(goal_id) / _OWNER).read_bytes())
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def clear_stale_owner(self, goal_id: GoalId) -> bool:
        """Remove a ``run.owner`` left by a supervisor that died; return whether one was.

        The run lock is tried first and held while the file goes, so a live
        supervisor's owner file is never touched (its lock cannot be taken).
        """
        path = self.home(goal_id) / _OWNER
        if not path.exists():
            return False
        lock = self.run_lock(goal_id)
        try:
            lock.acquire()
        except (FileLockedError, OSError):
            return False
        try:
            path.unlink()
        except OSError:
            return False
        finally:
            lock.release()
        return True

    def remember_workspace(self) -> None:
        """Write ``workspace.json`` (where these goals' workspace is), if it changed."""
        document = canonical_json({"workspace": str(self.workspace)}).encode("utf-8")
        path = self.root / WORKSPACE_FILE
        with contextlib.suppress(OSError):
            if path.read_bytes() == document:
                return
        atomic_write_bytes(path, document)

    # --- listing ----------------------------------------------------------------------

    def ids(self) -> tuple[GoalId, ...]:
        """Every goal with a state file, oldest first (ids sort by creation time)."""
        if not self.root.is_dir():
            return ()
        return tuple(
            GoalId(entry.name)
            for entry in sorted(self.root.iterdir())
            if GOAL_ID_PATTERN.fullmatch(entry.name) and (entry / _STATE).is_file()
        )

    def unapproved(self) -> tuple[GoalId, ...]:
        """Goal directories in the workspace that have no state file yet (written by hand)."""
        try:
            base = self._agent.path(GOALS_DIR)
        except MemoryStoreError:
            return ()
        if not base.is_dir():
            return ()
        known = set(self.ids())
        return tuple(
            GoalId(entry.name)
            for entry in sorted(base.iterdir())
            if GOAL_ID_PATTERN.fullmatch(entry.name) and entry.name not in known
        )

    def find(self, text: str) -> GoalId:
        """Return the goal whose id is ``text`` or starts with it (``goal_01JD``, ``01JD``).

        Raises:
            GoalNotFoundError: If none or several match.
        """
        wanted = text.strip()
        if not wanted.startswith("goal_"):
            wanted = f"goal_{wanted}"
        candidates = (*self.ids(), *self.unapproved())
        exact = [goal for goal in candidates if goal == wanted]
        if exact:
            return exact[0]
        matches = sorted({goal for goal in candidates if goal.startswith(wanted)})
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise GoalNotFoundError(f"no goal {text!r} in this workspace (`atrox goal list`)")
        raise GoalNotFoundError(f"{text!r} matches several goals: {', '.join(matches)}")

    # --- the state file ---------------------------------------------------------------

    def load_record(self, goal_id: GoalId) -> GoalRecord:
        """Read the state file.

        Raises:
            GoalNotFoundError: If the goal has none.
            GoalFileError: If it is damaged.
        """
        path = self.home(goal_id) / _STATE
        try:
            # The supervisor may be replacing it from a worker thread right now.
            data = json.loads(read_replaced_bytes(path))
        except FileNotFoundError:
            raise GoalNotFoundError(f"no goal {goal_id} in this workspace") from None
        except (OSError, ValueError) as exc:
            raise GoalFileError(f"the state file {path} cannot be read: {exc}") from exc
        record = GoalRecord.from_json(data)
        if record.goal_id != goal_id:
            raise GoalFileError(f"the state file {path} belongs to {record.goal_id}")
        return record

    def save_record(self, record: GoalRecord) -> None:
        """Write the state file atomically (``revision`` is bumped)."""
        self.write_record(record.goal_id, self.encode_record(record))

    def encode_record(self, record: GoalRecord) -> bytes:
        """Bump ``revision`` and return the state file's bytes (for :meth:`write_record`).

        Taken on the caller's thread, so a write in a worker thread saves the record
        as it was at this moment, whatever changes it meanwhile.
        """
        record.revision += 1
        return canonical_json(record.to_json()).encode("utf-8") + b"\n"

    def write_record(self, goal_id: GoalId, data: bytes) -> None:
        """Write state file bytes from :meth:`encode_record`, atomically and durably."""
        atomic_write_bytes(self.home(goal_id) / _STATE, data)

    # --- definitions ------------------------------------------------------------------

    def pristine(self, goal_id: GoalId) -> tuple[GoalSpec, bytes | None]:
        """The approved definition and verifier.

        Raises:
            GoalFileError: If the pristine copy is missing or damaged.
        """
        home = self.home(goal_id)
        try:
            spec = parse_goal((home / GOAL_FILE).read_text(encoding="utf-8"))
        except OSError as exc:
            raise GoalFileError(f"the approved definition of {goal_id} is missing: {exc}") from exc
        script: bytes | None = None
        if spec.has_verifier:
            try:
                script = (home / VERIFY_FILE).read_bytes()
            except OSError as exc:
                raise GoalFileError(
                    f"the approved verify.sh of {goal_id} is missing: {exc}"
                ) from exc
        return spec, script

    def read_workspace(self, goal_id: GoalId) -> tuple[GoalSpec, bytes | None]:
        """The definition as the workspace holds it now.

        Raises:
            GoalFileError: If ``goal.md`` is missing or invalid, or ``verify.sh`` is
                missing although the file asks for it, or too big.
        """
        path = self.workspace_file(goal_id, GOAL_FILE)
        try:
            spec = parse_goal(path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise GoalFileError(f"cannot read {path}: {exc}") from exc
        if spec.goal_id != goal_id:
            raise GoalFileError(f"{path} names the goal {spec.goal_id}, not {goal_id}")
        script: bytes | None = None
        if spec.has_verifier:
            script_path = self.workspace_file(goal_id, VERIFY_FILE)
            try:
                if script_path.stat().st_size > MAX_SCRIPT_BYTES:
                    raise GoalFileError(f"{script_path} is larger than {MAX_SCRIPT_BYTES} bytes")
                script = script_path.read_bytes()
            except OSError as exc:
                raise GoalFileError(
                    f"the goal says `verify: verify.sh` but {script_path} cannot be read: {exc}"
                ) from exc
        return spec, script

    def workspace_digest(self, goal_id: GoalId) -> str:
        """The definition digest of the workspace copy; ``invalid:<reason>`` if it has none."""
        try:
            spec, script = self.read_workspace(goal_id)
        except GoalFileError as exc:
            return f"invalid:{exc}"
        return definition_digest(spec, script)

    def approve(self, spec: GoalSpec, script: bytes | None) -> str:
        """Make ``spec`` and ``script`` the pristine definition; return its digest."""
        home = self.home(spec.goal_id)
        home.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(home / GOAL_FILE, render_goal(spec).encode("utf-8"))
        if script is not None:
            atomic_write_bytes(home / VERIFY_FILE, script)
        else:
            with contextlib.suppress(FileNotFoundError):
                (home / VERIFY_FILE).unlink()
        return definition_digest(spec, script)

    # --- the workspace mirror ---------------------------------------------------------

    def write_workspace(self, spec: GoalSpec, script: bytes | None, *, status: str) -> None:
        """Write ``goal.md`` (with ``status``) and ``verify.sh`` into the workspace.

        Raises:
            GoalFileError: If a path runs through a link.
            OSError: If a file cannot be written.
        """
        self._write(spec.goal_id, GOAL_FILE, render_goal(spec, status=status).encode("utf-8"))
        if script is not None:
            self._write(spec.goal_id, VERIFY_FILE, script)

    def write_status(self, spec: GoalSpec, status: str) -> None:
        """Rewrite the workspace ``goal.md`` from the pristine ``spec`` with ``status``."""
        self._write(spec.goal_id, GOAL_FILE, render_goal(spec, status=status).encode("utf-8"))

    def restore_script(self, goal_id: GoalId, script: bytes) -> None:
        """Put the pristine ``verify.sh`` back into the workspace."""
        self._write(goal_id, VERIFY_FILE, script)

    def _write(self, goal_id: GoalId, name: str, data: bytes) -> None:
        path = self.workspace_file(goal_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The directory may have been created just now: check the links again.
        path = self.workspace_file(goal_id, name)
        if path.is_symlink():
            raise GoalFileError(f"{path} is a link; refusing to write through it")
        witness = self._witness()
        if witness is None:
            atomic_write_bytes(path, data)
        else:
            witness.write(path, data, lambda: atomic_write_bytes(path, data))

    # --- events, control, verifier logs -----------------------------------------------

    def append_event(self, goal_id: GoalId, line: str, *, sync: bool = True) -> None:
        """Append one JSONL line to the goal's event stream (a torn tail is cut first).

        Only the holder of the goal's run lock (or ``GoalControl`` while nobody
        holds it) appends, so the rotation here never races another writer.

        The line reaches the operating system before this returns: a reader in
        another process sees it, and a crash of this process keeps it. With
        ``sync=False`` the flush to disk is left to a later :meth:`sync_events`
        (group commit: the keeper flushes once per transition and on close).
        """
        path = self.events_path(goal_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self._max_event_bytes is not None:
            rotate_events(path, self._max_event_bytes)
        truncate_torn_line(path)
        with open(path, "ab") as handle:
            handle.write(line.encode("utf-8") + b"\n")
            handle.flush()
            if sync:
                os.fsync(handle.fileno())

    def sync_events(self, goal_id: GoalId) -> None:
        """Flush the goal's event stream to disk (blocking ``fsync``); a missing one is fine."""
        try:
            handle = open(self.events_path(goal_id), "rb+")  # noqa: SIM115 - closed below
        except FileNotFoundError:
            return
        with handle:
            os.fsync(handle.fileno())

    def read_events(self, goal_id: GoalId, offset: int = 0) -> tuple[list[str], int]:
        """Return the complete lines from byte ``offset`` on, and the offset after them.

        A stream shorter than ``offset`` was rotated (``atrox gc``): reading starts
        again from its beginning.
        """
        path = self.events_path(goal_id)
        try:
            with open(path, "rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                if size < offset:
                    offset = 0
                handle.seek(offset)
                data = handle.read()
        except FileNotFoundError:
            return [], offset
        end = data.rfind(b"\n")
        if end < 0:
            return [], offset
        chunk = data[: end + 1]
        lines = [line.decode("utf-8", errors="replace") for line in chunk.splitlines() if line]
        return lines, offset + len(chunk)

    def events_cursor(self, goal_id: GoalId) -> "EventCursor":
        """Where the goal's event stream ends now: new events are those after it."""
        path = self.events_path(goal_id)
        identity, size = _identity(path)
        return EventCursor(identity, size, _last_seq_in(path))

    def follow_events(
        self, goal_id: GoalId, cursor: "EventCursor"
    ) -> tuple[list[str], "EventCursor"]:
        """The complete lines written after ``cursor``, and the cursor after them.

        Survives rotation: when the stream is another file now, the rest of the file
        the cursor was in is read from ``events.1.jsonl`` (where rotation moved it),
        then the new stream from its start; lines whose ``seq`` was seen already are
        skipped, so nothing is shown twice and nothing in between is lost.
        """
        path = self.events_path(goal_id)
        identity, size = _identity(path)
        lines: list[str] = []
        offset = cursor.offset
        if cursor.identity is not None and identity != cursor.identity:
            rotated = path.with_name(_ROTATED)
            if _identity(rotated)[0] == cursor.identity:
                lines += _complete_lines(rotated, cursor.offset)[0]
            offset = 0
        elif size < offset:
            offset = 0
        new, end = _complete_lines(path, offset)
        lines += new
        fresh: list[str] = []
        last = cursor.seq
        for line in lines:
            seq = _seq(line)
            if seq is None or seq > last:
                fresh.append(line)
                last = seq if seq is not None else last
        return fresh, EventCursor(identity, end, last)

    def request(
        self, goal_id: GoalId, request: str, reason: str, *, keep_jobs: bool = False
    ) -> None:
        """Leave a ``pause``, ``cancel`` or ``wake`` request for the running supervisor.

        A ``wake`` does not replace a pause or cancel that is still waiting.
        ``keep_jobs`` (a pause only) leaves the goal's background jobs running.

        Raises:
            ValueError: If ``request`` is none of them.
        """
        if request not in _CONTROL_REQUESTS:
            raise ValueError(f"unknown goal request {request!r}")
        if request == _WAKE:
            try:
                waiting = json.loads((self.home(goal_id) / _CONTROL).read_bytes())
            except (OSError, ValueError):
                waiting = None
            if isinstance(waiting, dict) and waiting.get("request") in ("pause", "cancel"):
                return
        document = {"request": request, "reason": reason, "keep_jobs": keep_jobs}
        atomic_write_bytes(self.home(goal_id) / _CONTROL, canonical_json(document).encode("utf-8"))

    def clear_request(self, goal_id: GoalId) -> None:
        """Drop a waiting request (a stale one, left for a supervisor that has gone)."""
        with contextlib.suppress(FileNotFoundError):
            (self.home(goal_id) / _CONTROL).unlink()

    def take_request(self, goal_id: GoalId) -> tuple[str, str, bool] | None:
        """Remove and return the waiting request, if there is a valid one.

        The file is moved aside before it is read, so a request written meanwhile
        is a new file and is not lost.
        """
        path = self.home(goal_id) / _CONTROL
        taken = path.with_name(_CONTROL + ".taken")
        try:
            os.replace(path, taken)
        except FileNotFoundError:
            return None
        try:
            data = json.loads(taken.read_bytes())
        except (OSError, ValueError):
            data = None
        with contextlib.suppress(FileNotFoundError):
            taken.unlink()
        if not isinstance(data, dict) or data.get("request") not in _CONTROL_REQUESTS:
            return None
        return (
            str(data["request"]),
            str(data.get("reason") or ""),
            data.get("keep_jobs") is True,
        )

    def write_verify_log(self, goal_id: GoalId, number: int, text: str) -> Path:
        """Keep the full output of verifier run ``number``; return its path."""
        path = self.home(goal_id) / _VERIFY_LOGS / f"{number:04d}.log"
        atomic_write_bytes(path, text.encode("utf-8"))
        return path

    def delete_home(self, goal_id: GoalId) -> None:
        """Remove the host directory of a goal that was never approved (``new`` failed)."""
        shutil.rmtree(self.home(goal_id), ignore_errors=True)

    def iter_records(self) -> Iterator[GoalRecord]:
        """Every readable state file, oldest goal first; damaged ones are skipped."""
        for goal_id in self.ids():
            with contextlib.suppress(GoalFileError, GoalNotFoundError):
                yield self.load_record(goal_id)


async def take_lock(lock: FileLock) -> bool:
    """Take ``lock``, retrying for a moment while a probe holds it; ``False`` if it stays held.

    Waits on the event loop (never blocks it); the probes of :meth:`GoalStore.running`
    and :meth:`GoalStore.active_goal` hold a lock only for an instant.
    """
    for attempt in range(_PROBE_ATTEMPTS):
        try:
            lock.acquire()
        except FileLockedError:
            if attempt + 1 == _PROBE_ATTEMPTS:
                return False
            await asyncio.sleep(_PROBE_RETRY_S)
        else:
            return True
    return False


@dataclass(frozen=True, slots=True)
class EventCursor:
    """A reader's place in a goal's event stream (``GoalStore.follow_events``).

    Attributes:
        identity: The file it points into (device, inode); ``None`` before there is one.
        offset: The byte after the last complete line read.
        seq: The highest ``seq`` read.
    """

    identity: tuple[int, int] | None = None
    offset: int = 0
    seq: int = 0


def _identity(path: Path) -> tuple[tuple[int, int] | None, int]:
    try:
        info = path.stat()
    except OSError:
        return None, 0
    return (info.st_dev, info.st_ino), info.st_size


def _complete_lines(path: Path, offset: int) -> tuple[list[str], int]:
    """The complete lines of ``path`` from byte ``offset``, and the offset after them."""
    try:
        with open(path, "rb") as handle:
            handle.seek(offset)
            data = handle.read()
    except OSError:
        return [], offset
    end = data.rfind(b"\n")
    if end < 0:
        return [], offset
    chunk = data[: end + 1]
    return [line.decode("utf-8", errors="replace") for line in chunk.splitlines() if line], (
        offset + len(chunk)
    )


def _seq(line: str) -> int | None:
    try:
        value = json.loads(line).get("seq")
    except (ValueError, AttributeError):
        return None
    return value if isinstance(value, int) else None


def _last_seq_in(path: Path) -> int:
    lines, _ = _complete_lines(path, max(0, _identity(path)[1] - 64 * 1024))
    for line in reversed(lines):
        seq = _seq(line)
        if seq is not None:
            return seq
    return 0


def rotate_events(path: Path, max_bytes: int) -> bool:
    """Move an event stream over ``max_bytes`` to ``<name>.1.jsonl``; return whether it was.

    The previous rotated file is replaced. Call it only as the stream's one writer
    (holding the goal's run lock). Readers that kept an offset start again from the
    beginning of the new stream (``GoalStore.read_events``); ``seq`` goes on, since
    the state file keeps the next one.
    """
    try:
        if path.stat().st_size <= max_bytes:
            return False
    except OSError:
        return False
    os.replace(path, path.with_name(_ROTATED))
    return True


def known_workspaces(goals_dir: Path) -> tuple[tuple[Path, Path], ...]:
    """Every ``(goals root, workspace)`` under ``<home>/goals`` that names its workspace.

    Roots without a readable ``workspace.json`` (goals from before it existed) are
    left out; running any ``atrox goal`` command in that workspace writes it.
    """
    if not goals_dir.is_dir():
        return ()
    found: list[tuple[Path, Path]] = []
    for root in sorted(goals_dir.iterdir()):
        try:
            data = json.loads((root / WORKSPACE_FILE).read_bytes())
        except (OSError, ValueError):
            continue
        workspace = data.get("workspace") if isinstance(data, dict) else None
        if isinstance(workspace, str) and workspace:
            found.append((root, Path(workspace)))
    return tuple(found)
