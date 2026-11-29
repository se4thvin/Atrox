"""``HostBackend``: run commands directly on the host, with **no isolation**.

This backend exists for people who knowingly want the agent to work on their real
machine (``sandbox.backend = "host"``). Understand what that means before using it:

* commands run as *you*, with your files, credentials, SSH keys and network;
* nothing limits them to the workspace: the path checks here only cover the
  backend's own file transfers and working directories, not what a command does;
* the read-only root, dropped capabilities, process limit and egress proxy of the
  Docker sandbox do not exist here;
* a timeout or ``kill_job`` kills the process tree it started, but a process that
  deliberately detaches itself can outlive it.

It is opt-in on purpose: :meth:`HostBackend.from_config` refuses any configuration
that does not say ``backend = "host"``.

Callers use the same paths as with the Docker backend: ``/workspace/...`` (or a
relative path) is mapped onto the host workspace directory. Commands themselves see
the real host paths and run in the host's shell (``bash -o pipefail -c`` on POSIX,
as in the container, or ``/bin/sh -c`` where there is no bash; PowerShell on
Windows), so a command line written for the container may not work here unchanged.

Background jobs keep their state in ``<workspace>/.agent/jobs/<id>/`` like the
Docker backend's. Each job runs under a small supervisor process that holds a lock
on a file in that directory for as long as the job runs; "is it alive" is answered by
trying the lock, which cannot be fooled by a recycled process id.
"""

import asyncio
import os
import shlex
import shutil
import signal
import sys
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from atrox.core.clock import Clock, SystemClock
from atrox.core.config import SandboxConfig
from atrox.core.errors import SandboxError
from atrox.core.fsutil import atomic_write_bytes, atomic_write_text
from atrox.core.ids import IdGenerator
from atrox.sandbox._common import (
    DEFAULT_MAX_FILE_BYTES,
    DEFAULT_MAX_OUTPUT_BYTES,
    JOBS_SUBDIR,
    ChunkSink,
    check_command,
    check_env,
    check_job_id,
    check_timeout,
    stream_events,
    wait_for_job,
    workspace_path,
)
from atrox.sandbox.backend import (
    DEFAULT_JOB_OUTPUT_BYTES,
    TIMEOUT_EXIT_CODE,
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
    SandboxFileNotFound,
)
from atrox.sandbox.process import AsyncioProcessRunner, ProcessRunner

__all__ = ["HostBackend", "HostOptions"]

_KILLED_EXIT_CODE: Final[int] = 137
_LAUNCH_TIMEOUT_S: Final[float] = 30.0
_KILL_POLL_S: Final[float] = 0.05

# The supervisor of one job; runs detached as `python -I -c SUPERVISOR JOB_DIR ARGV...`.
# It holds a lock on JOB_DIR/lock while the job runs and writes JOB_DIR/exit_code
# when it ends. Standard library only: it must not depend on atrox being importable.
_SUPERVISOR: Final[str] = r"""
import os, subprocess, sys

job_dir, argv = sys.argv[1], sys.argv[2:]

def put(name, text):
    tmp = os.path.join(job_dir, name + ".tmp")
    with open(tmp, "w", encoding="ascii") as handle:
        handle.write(text)
    os.replace(tmp, os.path.join(job_dir, name))

lock = open(os.path.join(job_dir, "lock"), "w+b")
if sys.platform == "win32":
    import msvcrt
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
put("pid", str(os.getpid()))
with open(os.path.join(job_dir, "output"), "ab") as output:
    try:
        code = subprocess.call(
            argv, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT
        )
    except OSError as exc:
        output.write(("cannot start job: %s\n" % exc).encode("utf-8", "replace"))
        code = 127
if not os.path.exists(os.path.join(job_dir, "exit_code")):
    put("exit_code", str(code))
"""

# Starts the supervisor detached and returns once it holds the lock; runs as
# `python -I -c LAUNCHER SUPERVISOR JOB_DIR ARGV...` and prints the supervisor's pid.
# Going through a short-lived launcher means the harness never holds a handle to
# the job, so the job is not tied to the harness's lifetime.
_LAUNCHER: Final[str] = r"""
import os, subprocess, sys, time

supervisor, job_dir = sys.argv[1], sys.argv[2]
options = {}
if sys.platform == "win32":
    # CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW
    options["creationflags"] = 0x00000200 | 0x08000000
else:
    options["start_new_session"] = True
child = subprocess.Popen(
    [sys.executable, "-I", "-c", supervisor, *sys.argv[2:]],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    **options,
)
deadline = time.monotonic() + 20
while not os.path.exists(os.path.join(job_dir, "pid")):
    if child.poll() is not None or time.monotonic() > deadline:
        sys.exit(1)
    time.sleep(0.02)
sys.stdout.write(str(child.pid))
"""


def _default_shell() -> tuple[str, ...]:
    # Like the Docker backend: a pipeline fails when any command in it fails.
    bash = shutil.which("bash")
    shell: tuple[str, ...] = ("/bin/sh", "-c") if bash is None else (bash, "-o", "pipefail", "-c")
    if sys.platform == "win32":
        shell = ("powershell.exe", "-NoProfile", "-NonInteractive", "-Command")
    return shell


@dataclass(frozen=True, slots=True)
class HostOptions:
    """Tunable behaviour of :class:`HostBackend`.

    Attributes:
        shell: Prefix that turns a command string into an argument vector. On
            POSIX the default is bash with ``pipefail`` (``/bin/sh`` if the host has
            no bash), on Windows PowerShell.
        default_timeout_s: Timeout for commands that do not give one.
        kill_grace_s: Seconds a killed job gets to exit after SIGTERM (POSIX).
        max_output_bytes: Cap on captured bytes per output stream.
        max_file_bytes: Largest file ``get_file`` returns.
    """

    shell: tuple[str, ...] = _default_shell()
    default_timeout_s: float = 120.0
    kill_grace_s: float = 2.0
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES


class HostBackend:
    """An :class:`~atrox.sandbox.backend.ExecBackend` that runs on the host itself.

    See the module docstring for the risks. Prefer ``DockerBackend``.
    """

    def __init__(
        self,
        workspace: Path,
        *,
        runner: ProcessRunner | None = None,
        clock: Clock | None = None,
        new_id: Callable[[], str] | None = None,
        options: HostOptions | None = None,
    ) -> None:
        """Create a backend for ``workspace``.

        Args:
            workspace: The project directory; must exist.
            runner: Runs host processes; default is the real asyncio runner.
            clock: Time source for ``wait_job``; default is the system clock.
            new_id: Returns a fresh unique id for jobs; default is a ULID generator.
            options: Behaviour knobs; default :class:`HostOptions`.

        Raises:
            SandboxError: If ``workspace`` is not an existing directory.
        """
        root = workspace.resolve()
        if not root.is_dir():
            raise SandboxError(f"workspace directory does not exist: {root}")
        self._root: Final[Path] = root
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._runner: Final[ProcessRunner] = (
            runner if runner is not None else AsyncioProcessRunner(self._clock)
        )
        self._new_id: Final[Callable[[], str]] = (
            new_id if new_id is not None else IdGenerator().ulid
        )
        self._options: Final[HostOptions] = options if options is not None else HostOptions()

    @classmethod
    def from_config(
        cls,
        config: SandboxConfig,
        *,
        runner: ProcessRunner | None = None,
        clock: Clock | None = None,
        options: HostOptions | None = None,
    ) -> "HostBackend":
        """Create a backend from configuration that explicitly selects the host.

        Without ``options``, the default timeout and the output cap are taken from
        ``config``.

        Raises:
            SandboxError: If ``config.backend`` is not ``"host"``.
        """
        if config.backend != "host":
            raise SandboxError(
                "the host backend runs commands without isolation and must be selected "
                'explicitly (sandbox.backend = "host")'
            )
        workspace = config.workspace if config.workspace is not None else Path.cwd()
        if options is None:
            options = HostOptions(
                default_timeout_s=config.default_timeout_s,
                max_output_bytes=config.max_output_bytes,
            )
        return cls(workspace, runner=runner, clock=clock, options=options)

    @property
    def workspace_root(self) -> PurePosixPath:
        """The workspace root as callers address it (``/workspace``)."""
        return WORKSPACE_ROOT

    @property
    def host_workspace(self) -> Path:
        """The host directory that ``/workspace`` stands for."""
        return self._root

    async def health(self) -> HealthReport:
        """Report whether the workspace directory is still there."""
        if self._root.is_dir():
            return HealthReport(ok=True, backend="host", detail=f"no isolation; {self._root}")
        return HealthReport(ok=False, backend="host", detail=f"workspace missing: {self._root}")

    # --- commands --------------------------------------------------------------------

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Run a command on the host; see ``ExecBackend.run``."""
        return await self._exec(cmd, cwd, env, timeout_s, stdin, None)

    def stream(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> AsyncGenerator[ExecEvent, None]:
        """Run a command, yielding output chunks and then the result.

        Closing the generator (``aclose``) kills the command before it returns.
        """

        async def execute(sink: ChunkSink) -> ExecResult:
            return await self._exec(cmd, cwd, env, timeout_s, stdin, sink)

        # Returned directly, not re-yielded, so that closing it runs the clean-up.
        return stream_events(execute)

    async def _exec(  # noqa: PLR0913, PLR0917 - private; mirrors run()
        self,
        cmd: Command,
        cwd: str | None,
        env: Mapping[str, str] | None,
        timeout_s: float | None,
        stdin: bytes | None,
        on_chunk: ChunkSink | None,
    ) -> ExecResult:
        check_command(cmd)
        limit = check_timeout(timeout_s, self._options.default_timeout_s)
        directory = self._directory(cwd)
        # The runner kills the whole process tree at the deadline and on cancellation.
        result = await self._runner.run(
            self._command_argv(cmd),
            timeout_s=limit,
            stdin=stdin,
            env={**os.environ, **check_env(env)},
            cwd=str(directory),
            max_output_bytes=self._options.max_output_bytes,
            on_chunk=on_chunk,
        )
        return ExecResult(
            exit_code=TIMEOUT_EXIT_CODE if result.timed_out else result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_s=result.duration_s,
            timed_out=result.timed_out,
            truncated=result.truncated,
        )

    def _command_argv(self, cmd: Command) -> list[str]:
        return [*self._options.shell, cmd] if isinstance(cmd, str) else list(cmd)

    # --- paths -----------------------------------------------------------------------

    def _host_path(self, path: str | None) -> Path:
        """Map a workspace path to the host and make sure it stays in the workspace.

        Raises:
            SandboxError: If the path leaves the workspace, lexically or through a
                symbolic link.
        """
        relative = workspace_path(path).relative_to(WORKSPACE_ROOT)
        target = self._root.joinpath(*relative.parts)
        resolved = target.resolve()
        if resolved != self._root and self._root not in resolved.parents:
            raise SandboxError(f"path is outside the workspace: {path!r}")
        return target

    def _directory(self, cwd: str | None) -> Path:
        directory = self._host_path(cwd)
        if not directory.is_dir():
            raise SandboxError(f"working directory does not exist: {cwd!r}")
        return directory

    def _file(self, path: str) -> Path:
        target = self._host_path(path)
        if target == self._root:
            raise SandboxError("path names the workspace root, not a file")
        return target

    def _job_dir(self, job_id: JobId) -> Path:
        return self._root.joinpath(*JOBS_SUBDIR.split("/"), check_job_id(job_id))

    # --- files -----------------------------------------------------------------------

    async def put_file(self, path: str, data: bytes) -> None:
        """Write a file in the workspace atomically, creating parent directories."""
        target = self._file(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            await asyncio.to_thread(atomic_write_bytes, target, data)
        except OSError as exc:
            raise SandboxError(f"cannot write {path!r}: {exc}") from exc

    async def get_file(self, path: str) -> bytes:
        """Read a file from the workspace."""
        target = self._file(path)
        if not target.is_file():
            raise SandboxFileNotFound(f"no such file: {path}")
        limit = self._options.max_file_bytes
        try:
            if target.stat().st_size > limit:
                raise SandboxError(f"{path} is larger than the {limit}-byte transfer limit")
            return await asyncio.to_thread(target.read_bytes)
        except OSError as exc:
            raise SandboxError(f"cannot read {path!r}: {exc}") from exc

    # --- jobs ------------------------------------------------------------------------

    async def start_job(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobId:
        """Start a detached job on the host; see ``ExecBackend.start_job``."""
        check_command(cmd)
        directory = self._directory(cwd)
        job_env = {**os.environ, **check_env(env)}
        job_id = check_job_id(f"job-{self._new_id()}")
        job_dir = self._job_dir(job_id)
        try:
            job_dir.mkdir(parents=True, exist_ok=False)
            text = cmd if isinstance(cmd, str) else shlex.join(cmd)
            atomic_write_text(job_dir / "command", text + "\n")
            (job_dir / "output").touch()
        except OSError as exc:
            raise SandboxError(f"cannot create job directory: {exc}") from exc
        launch = [sys.executable, "-I", "-c", _LAUNCHER, _SUPERVISOR, str(job_dir)]
        result = await self._runner.run(
            [*launch, *self._command_argv(cmd)],
            timeout_s=_LAUNCH_TIMEOUT_S,
            env=job_env,
            cwd=str(directory),
        )
        if result.exit_code != 0 or result.timed_out:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise SandboxError(f"cannot start job: {detail or 'the supervisor did not start'}")
        return job_id

    async def job_status(self, job_id: JobId) -> JobStatus:
        """Return the job's state from its directory and its supervisor's lock."""
        job_dir = self._existing_job_dir(job_id)
        running = _lock_is_held(job_dir / "lock")
        # Read the exit code after the lock: a job that ended in between has written
        # it by now (the supervisor writes it before releasing the lock).
        exit_code = _read_int(job_dir / "exit_code")
        if exit_code is not None:
            state = JobState.KILLED if (job_dir / "killed").exists() else JobState.EXITED
        else:
            state = JobState.RUNNING if running else JobState.LOST
        return JobStatus(
            job_id=job_id,
            state=state,
            exit_code=exit_code,
            pid=_read_int(job_dir / "pid"),
            output_bytes=_size(job_dir / "output"),
        )

    async def list_jobs(self) -> tuple[JobStatus, ...]:
        """Return every job found under ``<workspace>/.agent/jobs``."""
        jobs_root = self._root.joinpath(*JOBS_SUBDIR.split("/"))
        if not jobs_root.is_dir():
            return ()
        statuses = []
        for entry in sorted(jobs_root.iterdir()):
            if (entry / "output").is_file():
                with suppress(SandboxError):
                    statuses.append(await self.job_status(JobId(entry.name)))
        return tuple(statuses)

    async def job_output(
        self, job_id: JobId, offset: int = 0, *, max_bytes: int = DEFAULT_JOB_OUTPUT_BYTES
    ) -> JobOutput:
        """Return a slice of the job's merged stdout and stderr."""
        if offset < 0 or max_bytes <= 0:
            raise SandboxError("offset must be >= 0 and max_bytes > 0")
        output = self._existing_job_dir(job_id) / "output"
        try:
            with output.open("rb") as handle:
                handle.seek(offset)
                data = handle.read(max_bytes)
        except OSError as exc:
            raise SandboxError(f"cannot read output of job {job_id}: {exc}") from exc
        return JobOutput(data=data, offset=offset, next_offset=offset + len(data))

    async def kill_job(self, job_id: JobId) -> JobStatus:
        """Kill the job's process tree; no-op if it already ended."""
        job_dir = self._existing_job_dir(job_id)
        lock = job_dir / "lock"
        pid = _read_int(job_dir / "pid")
        # Only signal a pid whose supervisor demonstrably still holds the lock: a
        # stale pid file may name an unrelated process by now.
        if pid is not None and _lock_is_held(lock) and _read_int(job_dir / "exit_code") is None:
            await self._kill_tree(pid, lock)
        if _read_int(job_dir / "exit_code") is None and not _lock_is_held(lock):
            (job_dir / "killed").touch()
            atomic_write_text(job_dir / "exit_code", str(_KILLED_EXIT_CODE))
        return await self.job_status(job_id)

    async def wait_job(self, job_id: JobId, timeout_s: float) -> JobStatus:
        """Poll until the job ends or ``timeout_s`` passes."""
        return await wait_for_job(self.job_status, job_id, timeout_s, self._clock)

    def _existing_job_dir(self, job_id: JobId) -> Path:
        job_dir = self._job_dir(job_id)
        if not (job_dir / "output").is_file():
            raise JobNotFound(f"no such job: {job_id}")
        return job_dir

    async def _kill_tree(self, pid: int, lock: Path) -> None:
        """Kill the supervisor ``pid`` and everything below it."""
        if sys.platform == "win32":
            await self._runner.run(
                ["taskkill", "/T", "/F", "/PID", str(pid)], timeout_s=_LAUNCH_TIMEOUT_S
            )
        else:
            # The supervisor leads its own session, so its pid is the group id.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGTERM)
            deadline = self._clock.monotonic() + self._options.kill_grace_s
            while _lock_is_held(lock) and self._clock.monotonic() < deadline:
                await self._clock.sleep(_KILL_POLL_S)
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
        deadline = self._clock.monotonic() + self._options.kill_grace_s
        while _lock_is_held(lock) and self._clock.monotonic() < deadline:
            await self._clock.sleep(_KILL_POLL_S)


def _lock_is_held(path: Path) -> bool:
    """Return whether another process holds the lock on ``path`` (a job is alive)."""
    try:
        handle = path.open("r+b")
    except OSError:
        return False
    with handle:
        try:
            if sys.platform == "win32":
                import msvcrt  # noqa: PLC0415 - Windows only

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl  # noqa: PLC0415 - POSIX only

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:
            return True
    return False


def _read_int(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0
