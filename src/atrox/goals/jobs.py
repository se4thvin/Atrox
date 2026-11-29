"""A goal's own background jobs: the harness's record of them, and how they are watched.

A work session of a goal may start long commands as background jobs
(``bash(..., run_in_background=true)``) and end with ``wait_for_job``: the goal then
waits, without a model request, until the job is done. Such a job belongs to the
goal. Three things follow from that, and each rests on a record **the harness keeps
on the host**, never on the job files under ``/workspace/.agent/jobs/<id>/``, which
the agent (and the job itself) can write:

* :class:`JobRegistry` (``<home>/goals/<workspace>/<goal>/jobs.json``, written
  atomically) lists the goal's jobs. A job gets in only through
  :class:`GoalJobs`, which the work session's ``bash`` tool tells about every job
  it started (the id comes from the backend's ``start_job``). ``wait_for_job``
  refuses an id that is not in it.
* At the end of the work session, the jobs in the registry are **spared** by the
  kill of everything the agent left running (``atrox.app.session``); every other
  process of the agent is killed. A spared job counts as still running, so its
  writes to protected files stay foreign unless a person approves them
  (``atrox.safety.integrity``).
* While the goal waits, the supervisor asks a :class:`~atrox.goals.ports.JobHost`
  about the job. :class:`BackendJobHost` reads the backend's job status and, when
  a :class:`JobLiveness` is given, checks against the processes themselves: a job
  whose files say it ended (an ``exit_code`` written early) or whose directory was
  removed, while a process with its marker still runs, is still running. The
  exit code and the output are read from the job's files; they are reported as
  what the sandbox says, never as verified facts.

What the supervisor last saw of each job (state, exit code, the last lines of
output) is kept in the registry too, for ``atrox goal status``.
"""

import asyncio
import contextlib
import json
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

from atrox.core import AtroxError, Clock, atomic_write_bytes, canonical_json
from atrox.events import format_ts
from atrox.goals.errors import GoalFileError
from atrox.sandbox import ExecBackend, JobId, JobNotFound, JobState

__all__ = [
    "JOBS_FILE",
    "BackendJobHost",
    "GoalJobs",
    "JobCheck",
    "JobLiveness",
    "JobRegistry",
    "JobSeen",
    "JobStopper",
    "OwnedJob",
    "observed",
    "tail_lines",
]

JOBS_FILE: Final[str] = "jobs.json"
"""The registry's file name in the goal's host directory."""

_FORMAT: Final[int] = 1
_KEPT_JOBS: Final[int] = 50
_MAX_COMMAND: Final[int] = 500
_TAIL_LINES: Final[int] = 5
_TAIL_LINE_CHARS: Final[int] = 200
_RUNNING: Final[str] = "running"


@dataclass(frozen=True, slots=True)
class OwnedJob:
    """One background job of a goal, as the harness recorded and last saw it.

    Attributes:
        job_id: The job's id in the sandbox.
        command: The command line it runs (cut to a few hundred characters).
        started_at: When it was started.
        session: The number of the work session that started it.
        state: What the supervisor last saw: ``running``, ``exited``,
            ``killed`` or ``lost``.
        exit_code: The exit code the sandbox reported, once it ended.
        output_bytes: Size of its output when last seen.
        tail: The last lines of its output when last seen (for status displays).
        checked_at: When the supervisor last looked.
    """

    job_id: JobId
    command: str
    started_at: str
    session: int = 0
    state: str = _RUNNING
    exit_code: int | None = None
    output_bytes: int = 0
    tail: tuple[str, ...] = ()
    checked_at: str | None = None

    @property
    def running(self) -> bool:
        """Whether it was running when last seen."""
        return self.state == _RUNNING

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "job_id": self.job_id,
            "command": self.command,
            "started_at": self.started_at,
            "session": self.session,
            "state": self.state,
            "exit_code": self.exit_code,
            "output_bytes": self.output_bytes,
            "tail": list(self.tail),
            "checked_at": self.checked_at,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "OwnedJob":
        """Read the JSON form."""
        code = data.get("exit_code")
        checked = data.get("checked_at")
        return cls(
            job_id=JobId(str(data["job_id"])),
            command=str(data.get("command", "")),
            started_at=str(data.get("started_at", "")),
            session=int(data.get("session", 0)),
            state=str(data.get("state", _RUNNING)),
            exit_code=code if isinstance(code, int) else None,
            output_bytes=int(data.get("output_bytes", 0)),
            tail=tuple(str(line) for line in data.get("tail", ())),
            checked_at=str(checked) if checked is not None else None,
        )


class JobRegistry:
    """The goal's own jobs, in a file under the ATROX home (see the module docstring).

    Every change is a read-modify-write of the whole (small) file, written
    atomically, under a lock: one registry object serves the supervisor and the
    work session's ``bash`` tool, which may call from a worker thread.
    """

    def __init__(self, path: Path) -> None:
        """Use the registry file at ``path`` (created on the first job)."""
        self.path: Final[Path] = path
        self._lock: Final[threading.Lock] = threading.Lock()

    def jobs(self) -> tuple[OwnedJob, ...]:
        """Every recorded job, oldest first (blocking).

        Raises:
            GoalFileError: If the file is damaged.
        """
        with self._lock:
            return self._read()

    def get(self, job_id: str) -> OwnedJob | None:
        """The recorded job ``job_id``, if the goal owns it (blocking).

        Raises:
            GoalFileError: If the file is damaged.
        """
        return next((job for job in self.jobs() if job.job_id == job_id), None)

    def running(self) -> frozenset[JobId]:
        """The jobs not yet seen to end (blocking); a damaged file gives none."""
        try:
            return frozenset(job.job_id for job in self.jobs() if job.running)
        except GoalFileError:
            return frozenset()

    def put(self, job: OwnedJob) -> None:
        """Add ``job``, or replace the record with its id (blocking).

        Raises:
            GoalFileError: If the file is damaged.
            OSError: If it cannot be written.
        """
        with self._lock:
            jobs = [known for known in self._read() if known.job_id != job.job_id]
            jobs.append(job)
            # The oldest ended jobs go first; running ones are always kept.
            while len(jobs) > _KEPT_JOBS:
                ended = next((known for known in jobs if not known.running), None)
                jobs.remove(ended if ended is not None else jobs[0])
            document = {"format": _FORMAT, "jobs": [known.to_json() for known in jobs]}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_bytes(self.path, canonical_json(document).encode("utf-8") + b"\n")

    def remove(self, job_id: str) -> None:
        """Drop the record of ``job_id`` (blocking); the goal no longer owns it.

        Raises:
            GoalFileError: If the file is damaged.
            OSError: If it cannot be written.
        """
        with self._lock:
            jobs = self._read()
            kept = [known for known in jobs if known.job_id != job_id]
            if len(kept) == len(jobs):
                return
            document = {"format": _FORMAT, "jobs": [known.to_json() for known in kept]}
            atomic_write_bytes(self.path, canonical_json(document).encode("utf-8") + b"\n")

    def _read(self) -> tuple[OwnedJob, ...]:
        try:
            data = json.loads(self.path.read_bytes())
        except FileNotFoundError:
            return ()
        except (OSError, ValueError) as exc:
            raise GoalFileError(
                f"the goal's job registry {self.path} cannot be read: {exc}"
            ) from exc
        if not isinstance(data, dict) or data.get("format") != _FORMAT:
            raise GoalFileError(f"{self.path} is not a job registry of a known format")
        try:
            return tuple(OwnedJob.from_json(item) for item in data.get("jobs", ()))
        except (KeyError, TypeError, ValueError) as exc:
            raise GoalFileError(f"the goal's job registry {self.path} is damaged: {exc}") from exc


def tail_lines(text: str) -> tuple[str, ...]:
    """The last few non-empty lines of ``text``, each cut to a readable length."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    return tuple(line[:_TAIL_LINE_CHARS] for line in lines[-_TAIL_LINES:])


class GoalJobs:
    """What a goal's work session tells about its background jobs (``JobKeeper``).

    ``atrox.app`` hands it to the session: ``bash`` reports each job it starts
    (:meth:`started`), and the session's end asks which jobs to spare
    (:meth:`spared`).
    """

    def __init__(self, registry: JobRegistry, clock: Clock, *, session: int) -> None:
        """Record into ``registry`` for work session number ``session``."""
        self._registry: Final[JobRegistry] = registry
        self._clock: Final[Clock] = clock
        self._session: Final[int] = session

    async def started(self, job_id: JobId, command: str) -> str | None:
        """Record ``job_id`` as the goal's own; return a line for the model."""
        job = OwnedJob(
            job_id=job_id,
            command=command.strip()[:_MAX_COMMAND],
            started_at=format_ts(self._clock.now()),
            session=self._session,
        )
        try:
            await asyncio.to_thread(self._registry.put, job)
        except (GoalFileError, OSError) as exc:
            return (
                f"[The goal could not record this job as its own ({exc}); it is stopped "
                "when this session ends.]"
            )
        return (
            "This job belongs to the goal: it keeps running after this session ends. To "
            f'have the goal woken when it finishes, call wait_for_job(job_id="{job_id}") '
            "and end your turn."
        )

    def spared(self) -> frozenset[JobId]:
        """The goal's jobs that may outlive the session."""
        return self._registry.running()


class JobSeen(Enum):
    """What a look at a job found."""

    RUNNING = "running"
    DONE = "done"
    """It ended; ``exit_code`` is what the sandbox reports."""
    LOST = "lost"
    """It is gone without an exit code (the sandbox restarted, its files went)."""
    UNREACHABLE = "unreachable"
    """The sandbox did not answer; nothing is known."""


@dataclass(frozen=True, slots=True)
class JobCheck:
    """One look at a job.

    Attributes:
        seen: What was found.
        exit_code: The exit code, for a job that ended.
        killed: Whether it was killed (``kill_job``) rather than exiting.
        output_bytes: Size of its output.
        detail: Why it is lost or unreachable, or what about its files does not
            add up (they say it ended while it still runs).
    """

    seen: JobSeen
    exit_code: int | None = None
    killed: bool = False
    output_bytes: int = 0
    detail: str = ""


class JobStopper(Protocol):
    """Kills a job in the sandbox (a goal that stops ends its jobs)."""

    async def kill(self, job_id: JobId) -> JobCheck:
        """Kill ``job_id`` and everything it started; a job that ended is left alone.

        Returns:
            What became of it; ``UNREACHABLE`` if the sandbox did not answer.
        """
        ...


class JobLiveness(Protocol):
    """Says from the processes themselves whether a job still runs (Docker: ``/proc``)."""

    async def alive(self, job_id: JobId) -> bool:
        """Whether a process of ``job_id`` runs.

        Raises:
            SandboxError: If the sandbox does not answer.
        """
        ...


@dataclass(frozen=True, slots=True)
class _Alive:
    """A :class:`JobLiveness` from a function (the Docker backend's ``job_alive``)."""

    check: Callable[[JobId], Awaitable[bool]]

    async def alive(self, job_id: JobId) -> bool:
        return await self.check(job_id)


class BackendJobHost:
    """A :class:`~atrox.goals.ports.JobHost` over an ``ExecBackend`` (see the module docstring)."""

    def __init__(self, backend: ExecBackend, *, liveness: JobLiveness | None = None) -> None:
        """Watch jobs in ``backend``; ``liveness`` checks the processes themselves."""
        self._backend: Final[ExecBackend] = backend
        self._liveness: Final[JobLiveness | None] = liveness

    @classmethod
    def with_alive(
        cls, backend: ExecBackend, alive: Callable[[JobId], Awaitable[bool]]
    ) -> "BackendJobHost":
        """A host whose liveness check is ``await alive(job_id)``."""
        return cls(backend, liveness=_Alive(alive))

    async def check(self, job_id: JobId) -> JobCheck:
        """Look at ``job_id``; failures of the sandbox come back as ``UNREACHABLE``."""
        try:
            return await self._check(job_id)
        except (AtroxError, OSError) as exc:
            return JobCheck(JobSeen.UNREACHABLE, detail=f"the sandbox did not answer: {exc}")

    async def _check(self, job_id: JobId) -> JobCheck:
        try:
            status = await self._backend.job_status(job_id)
        except JobNotFound:
            status = None
        alive = await self._liveness.alive(job_id) if self._liveness is not None else None
        if status is None:
            if alive:
                return JobCheck(
                    JobSeen.RUNNING,
                    detail=f"the files of {job_id} under .agent/jobs were removed, but the "
                    "job still runs",
                )
            return JobCheck(JobSeen.LOST, detail=f"its record under .agent/jobs/{job_id} is gone")
        if status.state is JobState.RUNNING:
            return JobCheck(JobSeen.RUNNING, output_bytes=status.output_bytes)
        if alive:
            return JobCheck(
                JobSeen.RUNNING,
                output_bytes=status.output_bytes,
                detail=f"the files of {job_id} say it ended ({status.state.value}), but the "
                "job still runs",
            )
        if status.state is JobState.LOST:
            return JobCheck(
                JobSeen.LOST,
                output_bytes=status.output_bytes,
                detail="it stopped without an exit code (the sandbox was restarted, or its "
                "process was killed from outside)",
            )
        return JobCheck(
            JobSeen.DONE,
            exit_code=status.exit_code,
            killed=status.state is JobState.KILLED,
            output_bytes=status.output_bytes,
        )

    async def kill(self, job_id: JobId) -> JobCheck:
        """Kill ``job_id`` (see :class:`JobStopper`)."""
        try:
            status = await self._backend.kill_job(job_id)
        except JobNotFound:
            return JobCheck(JobSeen.LOST, detail=f"there is no job {job_id} to stop")
        except (AtroxError, OSError) as exc:
            return JobCheck(JobSeen.UNREACHABLE, detail=f"the sandbox did not answer: {exc}")
        return JobCheck(
            JobSeen.DONE,
            exit_code=status.exit_code,
            killed=status.state is JobState.KILLED,
            output_bytes=status.output_bytes,
        )

    async def output_tail(self, job_id: JobId, max_bytes: int) -> bytes:
        """The last ``max_bytes`` of the job's output (empty if it has none).

        Raises:
            SandboxError: If the sandbox does not answer.
        """
        try:
            status = await self._backend.job_status(job_id)
        except JobNotFound:
            return b""
        offset = max(0, status.output_bytes - max_bytes)
        with contextlib.suppress(JobNotFound):
            return (await self._backend.job_output(job_id, offset, max_bytes=max_bytes)).data
        return b""


def _seen_state(check: JobCheck) -> str:
    """The :attr:`OwnedJob.state` for what ``check`` found."""
    if check.seen is JobSeen.DONE:
        return "killed" if check.killed else "exited"
    if check.seen is JobSeen.LOST:
        return "lost"
    return _RUNNING


def observed(job: OwnedJob, check: JobCheck, *, at: str, tail: tuple[str, ...] | None) -> OwnedJob:
    """``job`` updated with what ``check`` found at ``at`` (and a new tail, if read)."""
    if check.seen is JobSeen.UNREACHABLE:
        return replace(job, checked_at=at)
    return replace(
        job,
        state=_seen_state(check),
        exit_code=check.exit_code if check.seen is JobSeen.DONE else job.exit_code,
        output_bytes=max(job.output_bytes, check.output_bytes),
        tail=tail if tail is not None else job.tail,
        checked_at=at,
    )
