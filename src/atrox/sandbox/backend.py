"""The ``ExecBackend`` protocol and the value types every backend returns.

A backend is "the machine the agent works on": it runs commands, keeps background
jobs and moves files in and out. The layers above depend on this protocol only and
receive a concrete backend (``DockerBackend``, ``HostBackend``, or ``FakeBackend`` in
tests) through their constructors.

Paths given to a backend are POSIX paths inside the sandbox. The workspace root is
``/workspace``; a relative path is relative to it, and a path that lexically leaves
it (``..``, another absolute path) is refused with ``SandboxError``. That check is
lexical. The Docker backend also resolves links for ``put_file`` and ``get_file``
inside the container and refuses a path that a link leads out of the workspace; a
working directory is only checked lexically (a command can ``cd`` anywhere in the
container anyway, never to the host). Policy that depends on where a write really
lands resolves it itself (``atrox.safety.paths``).

Failures of the *command* (non-zero exit, timeout) are values: they come back in an
:class:`ExecResult`. Failures of the *backend* (container gone, Docker not installed,
bad path) raise ``SandboxError`` or one of its subclasses below.
"""

from collections.abc import AsyncGenerator, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Final, Literal, NewType, Protocol, TypeAlias

from atrox.core.errors import SandboxError

__all__ = [
    "DEFAULT_JOB_OUTPUT_BYTES",
    "TIMEOUT_EXIT_CODE",
    "WORKSPACE_ROOT",
    "Command",
    "ExecBackend",
    "ExecEvent",
    "ExecResult",
    "HealthReport",
    "JobId",
    "JobIdentity",
    "JobNotFound",
    "JobOutput",
    "JobState",
    "JobStatus",
    "OutputChunk",
    "SandboxFileNotFound",
]

WORKSPACE_ROOT: Final[PurePosixPath] = PurePosixPath("/workspace")
"""Where the project is mounted inside every sandbox."""

TIMEOUT_EXIT_CODE: Final[int] = 124
"""Exit code of an :class:`ExecResult` whose command was killed for running too long
(the convention of GNU ``timeout``)."""

DEFAULT_JOB_OUTPUT_BYTES: Final[int] = 65_536
"""Most bytes one ``job_output`` call returns unless the caller asks otherwise."""

JobId = NewType("JobId", str)
"""Identifies one background job. Letters, digits, ``_`` and ``-`` only."""

Command: TypeAlias = str | Sequence[str]
"""A shell command line (run by the backend's shell) or an argument vector (run
directly, no shell)."""


class JobNotFound(SandboxError):  # noqa: N818 - reads as a condition
    """No background job with that id exists in the sandbox."""


class SandboxFileNotFound(SandboxError):  # noqa: N818 - reads as a condition
    """The requested file does not exist in the sandbox (or is not a regular file)."""


@dataclass(frozen=True, slots=True)
class ExecResult:
    """The outcome of one command.

    Attributes:
        exit_code: The command's exit status; ``TIMEOUT_EXIT_CODE`` if it timed out.
        stdout: Captured standard output, possibly cut (see ``truncated``).
        stderr: Captured standard error, possibly cut.
        duration_s: Wall-clock time the call took, in seconds.
        timed_out: True if the command was killed because it exceeded its timeout.
        truncated: True if output beyond the backend's capture limit was dropped.
    """

    exit_code: int
    stdout: bytes = b""
    stderr: bytes = b""
    duration_s: float = 0.0
    timed_out: bool = False
    truncated: bool = False

    @property
    def stdout_text(self) -> str:
        """``stdout`` decoded as UTF-8; undecodable bytes become U+FFFD."""
        return self.stdout.decode("utf-8", errors="replace")

    @property
    def stderr_text(self) -> str:
        """``stderr`` decoded as UTF-8; undecodable bytes become U+FFFD."""
        return self.stderr.decode("utf-8", errors="replace")

    @property
    def ok(self) -> bool:
        """True if the command exited with status 0 and did not time out."""
        return self.exit_code == 0 and not self.timed_out


@dataclass(frozen=True, slots=True)
class OutputChunk:
    """A piece of output from a running command.

    Attributes:
        stream: Which stream the bytes came from.
        data: The bytes, in arrival order within that stream. A chunk can end in the
            middle of a line or of a multi-byte character.
    """

    stream: Literal["stdout", "stderr"]
    data: bytes


ExecEvent: TypeAlias = OutputChunk | ExecResult
"""What ``ExecBackend.stream`` yields: chunks, then exactly one final result."""


class JobState(Enum):
    """Where a background job is in its life."""

    RUNNING = "running"
    EXITED = "exited"
    """Finished on its own; ``exit_code`` is the command's status."""
    KILLED = "killed"
    """Stopped by ``kill_job``."""
    LOST = "lost"
    """Not running and left no exit code (the sandbox was restarted or the job's
    process was killed from outside)."""


@dataclass(frozen=True, slots=True)
class JobStatus:
    """A snapshot of one background job.

    Attributes:
        job_id: The job.
        state: Its current state.
        exit_code: The exit status once the job has ended, else ``None``.
        pid: Process id of the job's leader inside the sandbox, if known.
        output_bytes: Size of the output captured so far (stdout and stderr merged).
    """

    job_id: JobId
    state: JobState
    exit_code: int | None = None
    pid: int | None = None
    output_bytes: int = 0

    @property
    def done(self) -> bool:
        """True once the job is no longer running."""
        return self.state is not JobState.RUNNING


@dataclass(frozen=True, slots=True)
class JobIdentity:
    """Which processes are a background job's, as the harness saw it start.

    A job runs in a session of its own (``setsid``): its leader's pid is the
    session id, and every process the job starts stays in that session unless it
    starts a new one (a process can never join a session it did not create). The
    leader's start time tells the leader apart from a later process that got the
    same pid. Both are read by the harness's own start script from ``/proc`` of
    the process it started (``$!``), never from files the job can write.

    Attributes:
        job_id: The job.
        session: The job's session id (its leader's pid); ``None`` if unknown.
        started: The leader's start time (``/proc/<pid>/stat`` field 22, clock
            ticks since boot); ``None`` if unknown.
    """

    job_id: JobId
    session: int | None = None
    started: int | None = None

    @property
    def known(self) -> bool:
        """Whether the session and the start time are both known."""
        return self.session is not None and self.started is not None


@dataclass(frozen=True, slots=True)
class JobOutput:
    """A slice of a job's merged output.

    Attributes:
        data: The bytes starting at ``offset``.
        offset: Byte offset the slice starts at.
        next_offset: Offset to pass to the next call to continue reading.
    """

    data: bytes
    offset: int
    next_offset: int

    @property
    def text(self) -> str:
        """``data`` decoded as UTF-8; undecodable bytes become U+FFFD."""
        return self.data.decode("utf-8", errors="replace")


@dataclass(frozen=True, slots=True)
class HealthReport:
    """Whether a backend can run commands right now.

    Attributes:
        ok: True if a command would run.
        backend: ``docker``, ``host`` or ``fake``.
        detail: One line for a human: what is wrong, or what is running.
    """

    ok: bool
    backend: str
    detail: str


class ExecBackend(Protocol):
    """Runs commands, background jobs and file transfers in one sandbox."""

    @property
    def workspace_root(self) -> PurePosixPath:
        """The workspace root as seen by callers (``/workspace``)."""
        ...

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Run a command to completion and return its result.

        The call returns when the command's own process exits. Processes the command
        deliberately left in the background (``server &``) keep running, as after a
        shell command; they are killed only when the command times out or the call
        is cancelled. Prefer :meth:`start_job` for anything long-running.

        Args:
            cmd: A shell command line, or an argument vector to run without a shell.
            cwd: Working directory inside the workspace; default is the root.
            env: Extra environment variables.
            timeout_s: Seconds before the command and its children are killed;
                ``None`` uses the backend's default. Never infinite.
            stdin: Bytes fed to the command's standard input (default: empty).

        Raises:
            SandboxError: If the backend itself failed, or an argument is invalid.
        """
        ...

    def stream(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> AsyncGenerator[ExecEvent, None]:
        """Run a command, yielding output as it arrives.

        Yields :class:`OutputChunk` items and then exactly one :class:`ExecResult`
        (which also holds the complete captured output). Closing the generator early
        (``await stream.aclose()``, or ``contextlib.aclosing``) kills the command;
        so does cancelling the task that iterates it.
        """
        ...

    async def start_job(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobId:
        """Start a command in the background and return at once.

        The job is detached from the harness: it keeps running if the harness exits,
        and a new backend instance for the same sandbox finds it again by its id.
        """
        ...

    async def job_status(self, job_id: JobId) -> JobStatus:
        """Return the job's current state. Raises ``JobNotFound``."""
        ...

    async def job_output(
        self, job_id: JobId, offset: int = 0, *, max_bytes: int = DEFAULT_JOB_OUTPUT_BYTES
    ) -> JobOutput:
        """Return up to ``max_bytes`` of the job's output starting at ``offset``."""
        ...

    async def kill_job(self, job_id: JobId) -> JobStatus:
        """Kill the job and everything it started; no-op if it already ended."""
        ...

    async def wait_job(self, job_id: JobId, timeout_s: float) -> JobStatus:
        """Wait until the job ends or ``timeout_s`` passes; return its status then.

        A timeout is not an error: the returned status is simply still ``RUNNING``.
        """
        ...

    async def list_jobs(self) -> tuple[JobStatus, ...]:
        """Return every job known to the sandbox, oldest id first."""
        ...

    async def put_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path`` in the workspace, creating parent directories.

        The file appears complete or not at all (written to a temporary name, then
        renamed).
        """
        ...

    async def get_file(self, path: str) -> bytes:
        """Return the contents of ``path`` in the workspace.

        Raises:
            SandboxFileNotFound: If there is no regular file at ``path``.
            SandboxError: If the file is larger than the backend's transfer limit.
        """
        ...

    async def health(self) -> HealthReport:
        """Report whether the backend can run commands, without changing anything."""
        ...
