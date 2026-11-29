"""``FakeBackend``: an in-memory :class:`ExecBackend` for unit tests of other layers.

No process is started and no file is touched. Commands return scripted results,
files live in a dict, and jobs finish when the test says so::

    backend = FakeBackend()
    backend.on("git status", fake_result(stdout="clean"))
    backend.queue(fake_result(exit_code=1, stderr="boom"))      # next unmatched call

    result = await backend.run("git status")
    assert backend.calls[0].cmd == "git status"

    job = await backend.start_job("make test")
    backend.append_job_output(job, b"compiling")
    backend.finish_job(job, exit_code=0)

Results are looked up in this order: an exact match registered with :meth:`on`, the
next item of the :meth:`queue`, the ``handler`` given to the constructor, and finally
an empty successful result. A queued or registered exception is raised instead of
returned, which is how a test simulates a broken sandbox.

:class:`ScriptedProcessRunner` is the fake one level down: a ``ProcessRunner`` that
records argument vectors instead of starting processes. The sandbox package's own
tests use it to check the docker command lines ``DockerBackend`` builds.
"""

import inspect
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Final

from atrox.core.clock import Clock, SystemClock
from atrox.sandbox._common import (
    DEFAULT_MAX_OUTPUT_BYTES,
    ChunkSink,
    check_command,
    check_env,
    check_job_id,
    wait_for_job,
    workspace_path,
)
from atrox.sandbox.backend import (
    DEFAULT_JOB_OUTPUT_BYTES,
    WORKSPACE_ROOT,
    Command,
    ExecEvent,
    ExecResult,
    HealthReport,
    JobId,
    JobNotFound,
    JobOutput,
    JobState,
    JobStatus,
    OutputChunk,
    SandboxFileNotFound,
)
from atrox.sandbox.process import ProcessResult

__all__ = ["FakeBackend", "FakeCall", "ProcessCall", "ScriptedProcessRunner", "fake_result"]

_KILLED_EXIT_CODE: Final[int] = 137
_FAKE_PID_BASE: Final[int] = 1000


def fake_result(
    stdout: str = "", stderr: str = "", exit_code: int = 0, *, timed_out: bool = False
) -> ExecResult:
    """Build an :class:`ExecResult` from text, for scripting a :class:`FakeBackend`."""
    return ExecResult(
        exit_code=exit_code,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
        timed_out=timed_out,
    )


@dataclass(frozen=True, slots=True)
class FakeCall:
    """One command the code under test asked the backend to run.

    Attributes:
        cmd: The command, as given.
        cwd: Normalised working directory inside the workspace.
        env: Extra environment variables.
        timeout_s: The timeout asked for, if any.
        stdin: Bytes given for standard input, if any.
        background: True if it was started with ``start_job``.
    """

    cmd: Command
    cwd: str
    env: Mapping[str, str]
    timeout_s: float | None = None
    stdin: bytes | None = None
    background: bool = False


@dataclass(slots=True)
class _FakeJob:
    state: JobState = JobState.RUNNING
    exit_code: int | None = None
    output: bytearray = field(default_factory=bytearray)


class FakeBackend:
    """A scripted, in-memory sandbox.

    Attributes:
        calls: Every ``run``, ``stream`` and ``start_job`` call, in order.
        files: The workspace's files: normalised absolute POSIX path -> contents.
    """

    def __init__(
        self,
        *,
        clock: Clock | None = None,
        handler: Callable[[FakeCall], ExecResult] | None = None,
        healthy: bool = True,
    ) -> None:
        """Create an empty fake sandbox.

        Args:
            clock: Time source for ``wait_job``; pass a ``FakeClock`` in tests that
                wait for a job that is not finished yet.
            handler: Computes the result of a command no script entry matches.
            healthy: What :meth:`health` reports.
        """
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._handler: Final[Callable[[FakeCall], ExecResult] | None] = handler
        self._healthy: Final[bool] = healthy
        self._matched: Final[dict[str, ExecResult | Exception]] = {}
        self._queued: Final[deque[ExecResult | Exception]] = deque()
        self._jobs: Final[dict[JobId, _FakeJob]] = {}
        self.calls: Final[list[FakeCall]] = []
        self.files: Final[dict[str, bytes]] = {}

    # --- scripting -------------------------------------------------------------------

    def on(self, cmd: str, result: ExecResult | Exception) -> None:
        """Return (or raise) ``result`` whenever exactly ``cmd`` is run.

        An argument-vector command matches by its elements joined with spaces.
        """
        self._matched[cmd] = result

    def queue(self, *results: ExecResult | Exception) -> None:
        """Append results for the next commands that no :meth:`on` entry matches."""
        self._queued.extend(results)

    def append_job_output(self, job_id: JobId, data: bytes) -> None:
        """Add ``data`` to a job's output."""
        self._job(job_id).output.extend(data)

    def finish_job(self, job_id: JobId, exit_code: int = 0) -> None:
        """Mark a running job as exited with ``exit_code``."""
        job = self._job(job_id)
        if job.state is JobState.RUNNING:
            job.state, job.exit_code = JobState.EXITED, exit_code

    def lose_job(self, job_id: JobId) -> None:
        """Mark a running job as lost, as after a sandbox restart."""
        job = self._job(job_id)
        if job.state is JobState.RUNNING:
            job.state = JobState.LOST

    # --- ExecBackend -----------------------------------------------------------------

    @property
    def workspace_root(self) -> PurePosixPath:
        """The workspace root (``/workspace``)."""
        return WORKSPACE_ROOT

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Record the call and return the scripted result."""
        call = self._record(cmd, cwd, env, timeout_s=timeout_s, stdin=stdin)
        key = cmd if isinstance(cmd, str) else " ".join(cmd)
        if key in self._matched:
            outcome = self._matched[key]
        elif self._queued:
            outcome = self._queued.popleft()
        elif self._handler is not None:
            outcome = self._handler(call)
        else:
            outcome = ExecResult(exit_code=0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def stream(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> AsyncGenerator[ExecEvent, None]:
        """Yield the scripted result's stdout and stderr as one chunk each, then it."""
        result = await self.run(cmd, cwd=cwd, env=env, timeout_s=timeout_s, stdin=stdin)
        if result.stdout:
            yield OutputChunk("stdout", result.stdout)
        if result.stderr:
            yield OutputChunk("stderr", result.stderr)
        yield result

    async def start_job(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobId:
        """Record the call and create a running job; ids are ``job-1``, ``job-2``..."""
        self._record(cmd, cwd, env, background=True)
        job_id = JobId(f"job-{len(self._jobs) + 1}")
        self._jobs[job_id] = _FakeJob()
        return job_id

    async def job_status(self, job_id: JobId) -> JobStatus:
        """Return the job's current state."""
        job = self._job(job_id)
        index = list(self._jobs).index(job_id)
        return JobStatus(
            job_id=job_id,
            state=job.state,
            exit_code=job.exit_code,
            pid=_FAKE_PID_BASE + index,
            output_bytes=len(job.output),
        )

    async def job_output(
        self, job_id: JobId, offset: int = 0, *, max_bytes: int = DEFAULT_JOB_OUTPUT_BYTES
    ) -> JobOutput:
        """Return a slice of the job's output."""
        data = bytes(self._job(job_id).output[offset : offset + max_bytes])
        return JobOutput(data=data, offset=offset, next_offset=offset + len(data))

    async def kill_job(self, job_id: JobId) -> JobStatus:
        """Mark a running job as killed."""
        job = self._job(job_id)
        if job.state is JobState.RUNNING:
            job.state, job.exit_code = JobState.KILLED, _KILLED_EXIT_CODE
        return await self.job_status(job_id)

    async def wait_job(self, job_id: JobId, timeout_s: float) -> JobStatus:
        """Poll (on the injected clock) until the job ends or the timeout passes."""
        return await wait_for_job(self.job_status, job_id, timeout_s, self._clock)

    async def list_jobs(self) -> tuple[JobStatus, ...]:
        """Return every job, in creation order."""
        return tuple([await self.job_status(job_id) for job_id in self._jobs])

    async def put_file(self, path: str, data: bytes) -> None:
        """Store ``data`` under the normalised path."""
        self.files[str(workspace_path(path))] = bytes(data)

    async def get_file(self, path: str) -> bytes:
        """Return the stored contents, or raise ``SandboxFileNotFound``."""
        key = str(workspace_path(path))
        if key not in self.files:
            raise SandboxFileNotFound(f"no such file: {key}")
        return self.files[key]

    async def health(self) -> HealthReport:
        """Report the health given to the constructor."""
        return HealthReport(ok=self._healthy, backend="fake", detail="in-memory fake")

    # --- internals -------------------------------------------------------------------

    def _record(  # noqa: PLR0913 - mirrors run()
        self,
        cmd: Command,
        cwd: str | None,
        env: Mapping[str, str] | None,
        *,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
        background: bool = False,
    ) -> FakeCall:
        check_command(cmd)
        call = FakeCall(
            cmd=cmd if isinstance(cmd, str) else tuple(cmd),
            cwd=str(workspace_path(cwd)),
            env=check_env(env),
            timeout_s=timeout_s,
            stdin=stdin,
            background=background,
        )
        self.calls.append(call)
        return call

    def _job(self, job_id: JobId) -> _FakeJob:
        check_job_id(job_id)
        if job_id not in self._jobs:
            raise JobNotFound(f"no such job: {job_id}")
        return self._jobs[job_id]


@dataclass(frozen=True, slots=True)
class ProcessCall:
    """One host process a backend asked a :class:`ScriptedProcessRunner` to run.

    Attributes:
        argv: Program and arguments.
        timeout_s: The deadline given.
        stdin: Bytes given for standard input, if any.
        env: The environment given, if any.
        cwd: The working directory given, if any.
        on_chunk: The chunk sink given, if any; a handler may await it to simulate
            streamed output.
    """

    argv: tuple[str, ...]
    timeout_s: float
    stdin: bytes | None = None
    env: Mapping[str, str] | None = None
    cwd: str | None = None
    on_chunk: ChunkSink | None = None


ProcessHandler = Callable[[ProcessCall], "ProcessResult | Awaitable[ProcessResult]"]
"""Computes the result of a fake process; may be a coroutine function (to block,
feed chunks, or observe cancellation) and may raise."""


class ScriptedProcessRunner:
    """A ``ProcessRunner`` that starts nothing and answers from a script.

    Attributes:
        calls: Every call, in order.
    """

    def __init__(self, handler: ProcessHandler | None = None) -> None:
        """Create a runner.

        Args:
            handler: Computes the result of each call once the queue is empty.
                Without one, such calls succeed with empty output.
        """
        self._handler: Final[ProcessHandler | None] = handler
        self._queued: Final[deque[ProcessResult | Exception]] = deque()
        self.calls: Final[list[ProcessCall]] = []

    def queue(self, *results: ProcessResult | Exception) -> None:
        """Append results (or exceptions to raise) for the next calls."""
        self._queued.extend(results)

    async def run(  # noqa: PLR0913 - ProcessRunner.run
        self,
        argv: Sequence[str],
        *,
        timeout_s: float,
        stdin: bytes | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        on_chunk: ChunkSink | None = None,
    ) -> ProcessResult:
        """Record the call and return the scripted result."""
        del max_output_bytes  # scripted results are returned as given
        call = ProcessCall(tuple(argv), timeout_s, stdin, env, cwd, on_chunk)
        self.calls.append(call)
        if self._queued:
            outcome = self._queued.popleft()
            if isinstance(outcome, Exception):
                raise outcome
            return outcome
        if self._handler is None:
            return ProcessResult(exit_code=0)
        produced = self._handler(call)
        if inspect.isawaitable(produced):
            return await produced
        return produced
