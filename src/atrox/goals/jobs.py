"""A goal's own background jobs: the harness's record of them, and how they are watched.

A work session of a goal may start long commands as background jobs
(``bash(..., run_in_background=true)``) and end with ``wait_for_job``: the goal then
waits, without a model request, until the job is done. Such a job belongs to the
goal. What follows from that rests on a record **the harness keeps on the host**,
never on the job files under ``/workspace/.agent/jobs/<id>/``, which the agent (and
the job itself) can write, nor on anything a process can set for itself:

* :class:`JobRegistry` (``<home>/goals/<workspace>/<goal>/jobs.json``, written
  atomically) lists the goal's jobs with their **identity**
  (:class:`~atrox.sandbox.JobIdentity`: the job's session id and its leader's
  start time, read by the backend's start script from ``/proc`` of the process it
  started). A job gets in only through :class:`GoalJobs`, which the work
  session's ``bash`` tool tells about every job it started. ``wait_for_job``
  refuses an id that is not in it.
* At the end of the work session the processes in the session of such a job are
  **spared** by the kill of everything the agent left running, and only while
  the job's leader still runs with the recorded start time
  (``DockerBackend.end_agent_processes``); every other process of the agent is
  killed. A spared job counts as still running, so its writes to protected files
  stay foreign unless a person approves them (``atrox.safety.integrity``).
* **Jobs age out.** After every work session the supervisor looks at each job in
  the registry and drops those whose leader is gone; a job the goal waited for is
  dropped when the wait ends. When the goal stops (``atrox.goals.ending``) every
  agent process in the sandbox is killed, nothing spared, and the registry is
  cleared.
* While the goal waits, the supervisor asks a :class:`~atrox.goals.ports.JobHost`
  about the job. :class:`BackendJobHost` reads the backend's job status and, when
  a :class:`JobLiveness` is given, checks it against the leader itself: a job whose
  files say it ended (an ``exit_code`` written early) or whose directory was
  removed while its leader still runs is still running. The exit code and the
  output are read from the job's files; they are reported as what the sandbox
  says, never as verified facts (the verifier, not the exit code, decides whether
  the goal is complete).

What the supervisor last saw of each job (state, exit code, the last lines of
output) is kept in the registry too, for ``atrox goal status``.
"""

import asyncio
import contextlib
import json
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Final, Protocol

from atrox.core import AtroxError, Clock, atomic_write_bytes, canonical_json
from atrox.events import format_ts
from atrox.goals.errors import GoalFileError
from atrox.sandbox import ExecBackend, JobId, JobIdentity, JobNotFound, JobState

__all__ = [
    "JOBS_FILE",
    "BackendJobHost",
    "GoalJobs",
    "Identify",
    "JobCheck",
    "JobLiveness",
    "JobRegistry",
    "JobSeen",
    "JobStopper",
    "JobsEnded",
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
_READ_ATTEMPTS: Final[int] = 6
_READ_FIRST_DELAY_S: Final[float] = 0.01

Identify = Callable[[JobId], JobIdentity | None]
"""Gives the identity of a job the session's backend just started."""


@dataclass(frozen=True, slots=True)
class OwnedJob:
    """One background job of a goal, as the harness recorded and last saw it.

    Attributes:
        job_id: The job's id in the sandbox.
        command: The command line it runs (cut to a few hundred characters).
        started_at: When it was started.
        session: The number of the work session that started it.
        group: The job's process session id (its leader's pid), if known.
        group_started: Its leader's start time (clock ticks since boot), if known.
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
    group: int | None = None
    group_started: int | None = None
    state: str = _RUNNING
    exit_code: int | None = None
    output_bytes: int = 0
    tail: tuple[str, ...] = ()
    checked_at: str | None = None

    @property
    def running(self) -> bool:
        """Whether it was running when last seen."""
        return self.state == _RUNNING

    @property
    def identity(self) -> JobIdentity:
        """Which processes are the job's (see :class:`~atrox.sandbox.JobIdentity`)."""
        return JobIdentity(self.job_id, self.group, self.group_started)

    def to_json(self) -> dict[str, Any]:
        """Return the JSON form."""
        return {
            "job_id": self.job_id,
            "command": self.command,
            "started_at": self.started_at,
            "session": self.session,
            "group": self.group,
            "group_started": self.group_started,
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
        group, started = data.get("group"), data.get("group_started")
        return cls(
            job_id=JobId(str(data["job_id"])),
            command=str(data.get("command", "")),
            started_at=str(data.get("started_at", "")),
            session=int(data.get("session", 0)),
            group=group if isinstance(group, int) else None,
            group_started=started if isinstance(started, int) else None,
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

    def running(self) -> tuple[OwnedJob, ...]:
        """The jobs not yet seen to end (blocking); a damaged file gives none."""
        try:
            return tuple(job for job in self.jobs() if job.running)
        except GoalFileError:
            return ()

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
            self._write(jobs)

    def remove(self, job_id: str) -> None:
        """Drop the record of ``job_id`` (blocking); the goal no longer owns it.

        Raises:
            GoalFileError: If the file is damaged.
            OSError: If it cannot be written.
        """
        with self._lock:
            jobs = self._read()
            kept = [known for known in jobs if known.job_id != job_id]
            if len(kept) != len(jobs):
                self._write(kept)

    def clear(self) -> None:
        """Drop every record (blocking): the goal owns no job any more.

        Raises:
            OSError: If the file cannot be written.
        """
        with self._lock:
            if self.path.exists():
                self._write([])

    def _write(self, jobs: list[OwnedJob]) -> None:
        document = {"format": _FORMAT, "jobs": [known.to_json() for known in jobs]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(self.path, canonical_json(document).encode("utf-8") + b"\n")

    def _read(self) -> tuple[OwnedJob, ...]:
        try:
            data = json.loads(_read_bytes(self.path))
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


def _read_bytes(path: Path) -> bytes:
    """Read ``path``; on Windows retried briefly while another process replaces it.

    A file being replaced (``atomic_write_bytes`` in the supervisor, while
    ``atrox goal status`` reads it) is briefly unreadable there: ``PermissionError``.
    """
    delay = _READ_FIRST_DELAY_S
    for _ in range(_READ_ATTEMPTS - 1):
        try:
            return path.read_bytes()
        except PermissionError:
            time.sleep(delay)
            delay *= 2
    return path.read_bytes()


def tail_lines(text: str) -> tuple[str, ...]:
    """The last few non-empty lines of ``text``, each cut to a readable length."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    return tuple(line[:_TAIL_LINE_CHARS] for line in lines[-_TAIL_LINES:])


def _unknown(job_id: JobId) -> JobIdentity | None:
    del job_id
    return None


class GoalJobs:
    """What a goal's work session tells about its background jobs (``JobKeeper``).

    ``atrox.app`` hands it to the session: ``bash`` reports each job it starts
    (:meth:`started`), and the session's end asks which jobs to spare
    (:meth:`spared`).
    """

    def __init__(
        self,
        registry: JobRegistry,
        clock: Clock,
        *,
        session: int,
        identify: Identify = _unknown,
    ) -> None:
        """Record into ``registry`` for work session number ``session``.

        Args:
            registry: The goal's job registry.
            clock: Time source.
            session: The work session's number.
            identify: Gives the identity of a job the session's backend started
                (``DockerBackend.job_identity``); without one no identity is
                known and the Docker sandbox spares nothing.
        """
        self._registry: Final[JobRegistry] = registry
        self._clock: Final[Clock] = clock
        self._session: Final[int] = session
        self._identify: Final[Identify] = identify

    def with_identity(self, identify: Identify) -> "GoalJobs":
        """The same keeper, with the session's backend's ``identify``."""
        return GoalJobs(self._registry, self._clock, session=self._session, identify=identify)

    async def started(self, job_id: JobId, command: str) -> str | None:
        """Record ``job_id`` as the goal's own; return a line for the model."""
        identity = self._identify(job_id)
        if identity is not None and not identity.known:
            # The sandbox could not tell which processes are the job's: the end of
            # the session cannot spare it, so it is not promised (#116).
            return (
                "[The goal could not record which processes are this job's; it is "
                "stopped when this session ends. Let it finish within this session.]"
            )
        job = OwnedJob(
            job_id=job_id,
            command=command.strip()[:_MAX_COMMAND],
            started_at=format_ts(self._clock.now()),
            session=self._session,
            group=identity.session if identity is not None else None,
            group_started=identity.started if identity is not None else None,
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

    def spared(self) -> frozenset[JobIdentity]:
        """The goal's jobs that may outlive the session, by identity."""
        return frozenset(job.identity for job in self._registry.running())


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


@dataclass(frozen=True, slots=True)
class JobsEnded:
    """What ending every agent process in the sandbox did.

    Attributes:
        reached: Whether the sandbox answered (otherwise nothing was killed).
        killed: The processes (or jobs) that were killed, as the host saw them.
        survivors: What was still alive afterwards.
        detail: Why the sandbox could not be reached, if it could not.
    """

    reached: bool
    killed: tuple[str, ...] = ()
    survivors: tuple[str, ...] = ()
    detail: str = ""


class JobStopper(Protocol):
    """Ends every agent process in the sandbox (a goal that stops ends its jobs)."""

    async def end_all(self) -> JobsEnded:
        """Kill every process of the agent's user, sparing nothing.

        Never raises for a failure of the sandbox (``reached`` is then false).
        """
        ...


class JobLiveness(Protocol):
    """Says from the processes themselves whether a job's leader still runs."""

    async def alive(self, job: OwnedJob) -> bool | None:
        """Whether ``job``'s leader runs (by its recorded identity); ``None`` if unknown.

        Raises:
            SandboxError: If the sandbox does not answer.
        """
        ...


@dataclass(frozen=True, slots=True)
class _Alive:
    """A :class:`JobLiveness` from a function (the Docker backend's ``job_alive``)."""

    check: Callable[[JobIdentity], Awaitable[bool]]

    async def alive(self, job: OwnedJob) -> bool | None:
        return await self.check(job.identity) if job.identity.known else None


class BackendJobHost:
    """A :class:`~atrox.goals.ports.JobHost` over an ``ExecBackend`` (see the module docstring)."""

    def __init__(self, backend: ExecBackend, *, liveness: JobLiveness | None = None) -> None:
        """Watch jobs in ``backend``; ``liveness`` checks the leaders themselves."""
        self._backend: Final[ExecBackend] = backend
        self._liveness: Final[JobLiveness | None] = liveness

    @classmethod
    def with_alive(
        cls, backend: ExecBackend, alive: Callable[[JobIdentity], Awaitable[bool]]
    ) -> "BackendJobHost":
        """A host whose liveness check is ``await alive(identity)``."""
        return cls(backend, liveness=_Alive(alive))

    async def check(self, job: OwnedJob) -> JobCheck:
        """Look at ``job``; failures of the sandbox come back as ``UNREACHABLE``."""
        try:
            return await self._check(job)
        except (AtroxError, OSError) as exc:
            return JobCheck(JobSeen.UNREACHABLE, detail=f"the sandbox did not answer: {exc}")

    async def _check(self, job: OwnedJob) -> JobCheck:  # noqa: PLR0911 - one per finding
        job_id = job.job_id
        try:
            status = await self._backend.job_status(job_id)
        except JobNotFound:
            status = None
        alive = await self._liveness.alive(job) if self._liveness is not None else None
        if status is None:
            if alive:
                return JobCheck(
                    JobSeen.RUNNING,
                    detail=f"the files of {job_id} under .agent/jobs were removed, but the "
                    "job still runs",
                )
            return JobCheck(JobSeen.LOST, detail=f"its record under .agent/jobs/{job_id} is gone")
        if alive is False and status.state is JobState.RUNNING:
            # The job may have ended between the two looks: its exit code is
            # written after the leader's last command, so read its files again.
            with contextlib.suppress(JobNotFound):
                status = await self._backend.job_status(job_id)
        if alive is False and status.state is JobState.RUNNING:
            return JobCheck(
                JobSeen.LOST,
                output_bytes=status.output_bytes,
                detail="its leader process is gone, though its files say it runs",
            )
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

    async def end_all(self) -> JobsEnded:
        """Kill every running job of the backend (a backend without processes to list)."""
        try:
            running = [job for job in await self._backend.list_jobs() if not job.done]
            for job in running:
                with contextlib.suppress(JobNotFound):
                    await self._backend.kill_job(job.job_id)
            left = [job.job_id for job in await self._backend.list_jobs() if not job.done]
        except (AtroxError, OSError) as exc:
            return JobsEnded(False, detail=f"the sandbox did not answer: {exc}")
        return JobsEnded(True, killed=tuple(job.job_id for job in running), survivors=tuple(left))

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
