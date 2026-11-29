"""An ``ExecBackend`` over the container of a Terminal-Bench task.

Terminal-Bench tasks bring their own container: the image, the files the task is
about, and the tests the verifier runs afterwards all live there. ATROX therefore
does not start its own sandbox for such a run; every command, file transfer and
background job goes into the task's container through a :class:`TaskShell`, the
small part of Harbor's environment interface (``exec``, ``upload_file``,
``download_file``) the adapter needs. Harbor's ``BaseEnvironment`` satisfies it as
it is; the tests use a fake.

What differs from the Docker backend, and why:

* The workspace root is the task's working directory (``/app`` in most tasks), as
  :func:`probe_container` finds it, not ``/workspace``: the instructions name
  paths under it, and the verifier looks there.
* Standard output and standard error arrive merged in ``stdout``: Harbor's Docker
  environment reads both from one pipe.
* Output is not streamed: :meth:`TaskContainerBackend.stream` yields the whole
  output once the command has finished.
* A timeout is enforced inside the container with GNU ``timeout`` when the image
  has it (killing the ``docker exec`` client alone would leave the command
  running), and by Harbor's own exec timeout as a backstop. Harbor reports that
  one as a plain ``RuntimeError`` (no type or code to check), so the elapsed time
  tells a timeout from a failure; the command's processes are then found by the
  marker in their environment (:data:`EXEC_MARKER`) and killed.
* Background jobs live in ``/tmp/atrox-jobs/<id>/`` (pid, output, exit code), not
  in the workspace, so they leave nothing in the task's files. A kill reaches the
  job's process group (``setsid``, where the image has it) and every process with
  the job's marker (:data:`JOB_MARKER`), so children die too without ``setsid``.
* Spilled tool output (:class:`SpillMirror`) is written on the host and copied
  into ``<root>/.agent/logs/out`` when a command or a file read names it, so the
  model's ``read``, ``grep`` and ``bash`` find the file a truncation note names,
  and the task's files get no ``.agent/`` directory otherwise.
"""

import asyncio
import base64
import contextlib
import math
import posixpath
import secrets
import shlex
import tempfile
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Final, Protocol

from atrox.context import DEFAULT_SPILL_DIR, FileOutputSink
from atrox.core import Clock, SandboxError, SystemClock
from atrox.sandbox import (
    DEFAULT_JOB_OUTPUT_BYTES,
    TIMEOUT_EXIT_CODE,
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

__all__ = [
    "EXEC_MARKER",
    "JOBS_DIR",
    "JOB_MARKER",
    "SPILL_SUBDIR",
    "ContainerFacts",
    "ShellOutput",
    "SpillMirror",
    "TaskContainerBackend",
    "TaskShell",
    "probe_container",
]

JOBS_DIR: Final[str] = "/tmp/atrox-jobs"
"""Where the background jobs of a run keep their files, inside the container."""

SPILL_SUBDIR: Final[str] = DEFAULT_SPILL_DIR

EXEC_MARKER: Final[str] = "ATROX_EXEC_ID"
"""Set in the environment of every command, so a timed-out one can be found and killed."""

JOB_MARKER: Final[str] = "ATROX_JOB_ID"
"""Set in the environment of every background job, so all its processes can be killed."""
"""Where spilled tool output is copied, relative to the workspace root."""

_BACKEND_NAME: Final[str] = "tbench"
_DEFAULT_TIMEOUT_S: Final[float] = 120.0
_MAX_TIMEOUT_S: Final[float] = 86_400.0
_EXEC_GRACE_S: Final[int] = 30
"""Added to Harbor's exec timeout, so the in-container ``timeout`` fires first."""
_KILL_AFTER_S: Final[int] = 5
_CONTROL_TIMEOUT_S: Final[int] = 60
_TRANSFER_TIMEOUT_S: Final[int] = 300
_DEFAULT_MAX_OUTPUT_BYTES: Final[int] = 8 * 1024 * 1024
_DEFAULT_MAX_FILE_BYTES: Final[int] = 64 * 1024 * 1024
_POLL_INITIAL_S: Final[float] = 0.2
_POLL_MAX_S: Final[float] = 2.0
_EXIT_NOT_FOUND: Final[int] = 44
_STATUS_FIELDS: Final[int] = 5
_PROBE_MARK: Final[str] = "atrox-probe:"
_MAX_JOB_ID: Final[int] = 64


class ShellOutput(Protocol):
    """What one ``exec`` call returns (Harbor's ``ExecResult``)."""

    @property
    def stdout(self) -> str | None:
        """Standard output (with Harbor's Docker environment, also standard error)."""
        ...

    @property
    def stderr(self) -> str | None:
        """Standard error, if the environment keeps it apart."""
        ...

    @property
    def return_code(self) -> int:
        """The command's exit status."""
        ...


class TaskShell(Protocol):
    """The part of a Harbor environment the backend uses."""

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> ShellOutput:
        """Run ``command`` with ``bash -c`` in the task container."""
        ...

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """Copy a host file into the container."""
        ...

    async def download_file(self, source_path: str, target_path: Path | str) -> None:
        """Copy a container file to the host."""
        ...


@dataclass(frozen=True, slots=True)
class ContainerFacts:
    """What :func:`probe_container` found out about the task container.

    Attributes:
        workdir: The working directory commands start in; the workspace root.
        has_timeout: Whether GNU ``timeout`` is on the ``PATH``.
        has_setsid: Whether ``setsid`` is on the ``PATH`` (background jobs get a
            process group of their own, so a kill reaches their children).
    """

    workdir: PurePosixPath
    has_timeout: bool
    has_setsid: bool


_PROBE_SCRIPT: Final[str] = (
    f"printf '{_PROBE_MARK}%s\\n' \"$(pwd)\"; "
    "command -v timeout >/dev/null 2>&1 && echo has-timeout; "
    "command -v setsid >/dev/null 2>&1 && echo has-setsid; "
    "true"
)


async def probe_container(shell: TaskShell) -> ContainerFacts:
    """Find the task's working directory and the tools the backend can rely on.

    Raises:
        SandboxError: If the container runs no command.
    """
    try:
        result = await shell.exec(_PROBE_SCRIPT, timeout_sec=_CONTROL_TIMEOUT_S)
    except Exception as exc:
        raise SandboxError(f"the task container runs no command: {exc}") from exc
    lines = (result.stdout or "").splitlines()
    marked = [line[len(_PROBE_MARK) :] for line in lines if line.startswith(_PROBE_MARK)]
    if result.return_code != 0 or not marked or not marked[0].startswith("/"):
        raise SandboxError(
            f"probing the task container failed (exit {result.return_code}): "
            f"{(result.stdout or '')[-300:]}"
        )
    return ContainerFacts(
        workdir=PurePosixPath(posixpath.normpath(marked[0])),
        has_timeout="has-timeout" in lines,
        has_setsid="has-setsid" in lines,
    )


class SpillMirror:
    """Spilled tool output: written on the host, copied into the container on demand.

    The output pipeline hands *every* tool output to its sink, and names the file
    to the model only when it had to cut the output. Copying each one into the
    task's working directory would put a ``.agent/`` directory into the task's
    files on the first call (``git status`` would show it). So :meth:`write`, the
    ``OutputSink`` method, stores the file on the host with a
    :class:`~atrox.context.FileOutputSink`, and :meth:`provide` copies a file into
    the container only when an operation names it (or names the directory),
    before that operation runs.
    """

    def __init__(self, host_root: Path, root: PurePosixPath) -> None:
        """Create the mirror.

        Args:
            host_root: A host directory of the run; the files go to its
                ``.agent/logs/out``.
            root: The workspace root in the container.
        """
        self._shown: Final[PurePosixPath] = root / SPILL_SUBDIR
        self._host_dir: Final[Path] = host_root.joinpath(*PurePosixPath(SPILL_SUBDIR).parts)
        self._sink: Final[FileOutputSink] = FileOutputSink(
            host_root, directory=SPILL_SUBDIR, shown_directory=str(self._shown)
        )
        self._on_host: list[str] = []
        self._copied: list[str] = []

    @property
    def directory(self) -> PurePosixPath:
        """The directory of the copies in the container."""
        return self._shown

    def write(self, output_id: str, data: bytes) -> str:
        """Store ``data`` on the host and return the path the model sees."""
        shown = self._sink.write(output_id, data)
        name = PurePosixPath(shown).name
        if name not in self._on_host and name not in self._copied:
            self._on_host.append(name)
        return shown

    async def provide(self, shell: TaskShell, text: str) -> None:
        """Copy the files ``text`` names into the container (all of them if it names the directory).

        ``text`` is a command line or a path the backend is about to use.

        Raises:
            SandboxError: If a file cannot be copied.
        """
        if not self._on_host or SPILL_SUBDIR not in text:
            return
        named = [name for name in self._on_host if name in text]
        wanted = named or list(self._on_host)
        await _exec(shell, f"mkdir -p {shlex.quote(str(self._shown))}")
        for name in wanted:
            try:
                await shell.upload_file(self._host_dir / name, str(self._shown / name))
            except Exception as exc:
                raise SandboxError(f"copying spilled output {name} failed: {exc}") from exc
            self._on_host.remove(name)
            self._copied.append(name)

    async def remove(self, shell: TaskShell) -> None:
        """Remove the copies from the container, and the directories if left empty.

        The verifier then sees the task's files as the agent left them, without the
        harness's own.

        Raises:
            SandboxError: If the container could not run the clean-up.
        """
        if not self._copied:
            return
        names, self._copied = self._copied, []
        files = " ".join(shlex.quote(str(self._shown / name)) for name in names)
        directories = " ".join(
            shlex.quote(str(path))
            for path in (self._shown, self._shown.parent, self._shown.parent.parent)
        )
        await _exec(shell, f"rm -f {files}; rmdir {directories} 2>/dev/null; true")


class TaskContainerBackend:
    """Runs the agent's commands and file transfers in a Terminal-Bench task container."""

    def __init__(  # noqa: PLR0913 - independent keyword options
        self,
        shell: TaskShell,
        facts: ContainerFacts,
        *,
        clock: Clock | None = None,
        spill: SpillMirror | None = None,
        default_timeout_s: float = _DEFAULT_TIMEOUT_S,
        max_output_bytes: int = _DEFAULT_MAX_OUTPUT_BYTES,
        max_file_bytes: int = _DEFAULT_MAX_FILE_BYTES,
    ) -> None:
        """Create the backend; :func:`probe_container` gives ``facts``.

        Args:
            shell: The task's environment.
            facts: What the probe found; ``facts.workdir`` is the workspace root.
            clock: Time source for durations and job polling.
            spill: Spilled output to copy in before each operation.
            default_timeout_s: Timeout of a command that names none.
            max_output_bytes: Most bytes of output kept per command.
            max_file_bytes: Largest file :meth:`get_file` returns.
        """
        self._shell: Final[TaskShell] = shell
        self._facts: Final[ContainerFacts] = facts
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._spill: Final[SpillMirror | None] = spill
        self._default_timeout_s: Final[float] = default_timeout_s
        self._max_output: Final[int] = max_output_bytes
        self._max_file: Final[int] = max_file_bytes

    @property
    def workspace_root(self) -> PurePosixPath:
        """The task's working directory."""
        return self._facts.workdir

    # --- commands -----------------------------------------------------------------

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        """Run a command to completion in the container."""
        script = _command_text(cmd)
        directory = self._path(cwd)
        variables = _check_env(env)
        limit = _check_timeout(timeout_s, self._default_timeout_s)
        await self._flush(f"{script} {directory}")
        stdin_path: str | None = None
        if stdin is not None:
            stdin_path = f"/tmp/atrox-stdin-{secrets.token_hex(8)}"
            await self._upload_bytes(stdin, stdin_path)
            script = f"{{ {script}\n}} < {shlex.quote(stdin_path)}"
        wrapped = (
            f"timeout -k {_KILL_AFTER_S} {_seconds(limit)} bash -c {shlex.quote(script)}"
            if self._facts.has_timeout
            else script
        )
        marker = secrets.token_hex(8)
        begun = self._clock.monotonic()
        try:
            output = await self._shell.exec(
                wrapped,
                cwd=str(directory),
                env={**variables, EXEC_MARKER: marker},
                timeout_sec=math.ceil(limit) + _EXEC_GRACE_S,
            )
        except Exception as exc:
            # Harbor reports its exec timeout as a plain RuntimeError; there is no
            # exception type or code to check, so the elapsed time decides. The
            # command is still running in the container then (only the
            # `docker exec` client was killed): find its processes by the marker
            # in their environment and kill them.
            duration = self._clock.monotonic() - begun
            if duration >= limit:
                with contextlib.suppress(Exception):
                    await _exec(self._shell, _kill_marked(EXEC_MARKER, marker))
                return ExecResult(TIMEOUT_EXIT_CODE, duration_s=duration, timed_out=True)
            raise SandboxError(f"the task container did not run the command: {exc}") from exc
        finally:
            if stdin_path is not None:
                with contextlib.suppress(Exception):
                    await self._shell.exec(f"rm -f {shlex.quote(stdin_path)}", timeout_sec=30)
        duration = self._clock.monotonic() - begun
        stdout, cut_out = _capped((output.stdout or "").encode(), self._max_output)
        stderr, cut_err = _capped((output.stderr or "").encode(), self._max_output)
        timed_out = output.return_code == TIMEOUT_EXIT_CODE and duration >= limit
        return ExecResult(
            output.return_code,
            stdout,
            stderr,
            duration_s=duration,
            timed_out=timed_out,
            truncated=cut_out or cut_err,
        )

    async def stream(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> AsyncGenerator[ExecEvent, None]:
        """Run a command; yield its whole output once it has finished, then the result."""
        result = await self.run(cmd, cwd=cwd, env=env, timeout_s=timeout_s, stdin=stdin)
        if result.stdout:
            yield OutputChunk("stdout", result.stdout)
        if result.stderr:
            yield OutputChunk("stderr", result.stderr)
        yield result

    # --- background jobs ----------------------------------------------------------

    async def start_job(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobId:
        """Start ``cmd`` detached in the container and return its id."""
        script = _command_text(cmd)
        directory = self._path(cwd)
        variables = _check_env(env)
        await self._flush(f"{script} {directory}")
        job_id = JobId(f"job-{secrets.token_hex(6)}")
        folder = shlex.quote(f"{JOBS_DIR}/{job_id}")
        body = (
            f"bash -c {shlex.quote(script)} > {folder}/output 2>&1; "
            f"echo $? > {folder}/exit_code.tmp && mv {folder}/exit_code.tmp {folder}/exit_code"
        )
        detach = "setsid nohup" if self._facts.has_setsid else "nohup"
        launch = (
            f"mkdir -p {folder} && : > {folder}/output && "
            f"{detach} bash -c {shlex.quote(body)} </dev/null >/dev/null 2>&1 & "
            f"echo $! > {folder}/pid"
        )
        output = await _exec(
            self._shell, launch, cwd=str(directory), env={**variables, JOB_MARKER: job_id}
        )
        if output.return_code != 0:
            raise SandboxError(f"starting the job failed: {(output.stdout or '')[-300:]}")
        return job_id

    async def job_status(self, job_id: JobId) -> JobStatus:
        """Return the job's state as recorded in the container. Raises ``JobNotFound``."""
        statuses = await self._statuses(_check_job_id(job_id))
        if not statuses:
            raise JobNotFound(f"no such job: {job_id}")
        return statuses[0]

    async def job_output(
        self, job_id: JobId, offset: int = 0, *, max_bytes: int = DEFAULT_JOB_OUTPUT_BYTES
    ) -> JobOutput:
        """Return up to ``max_bytes`` of the job's output starting at ``offset``."""
        folder = f"{JOBS_DIR}/{_check_job_id(job_id)}"
        if offset < 0 or max_bytes <= 0:
            raise SandboxError("offset must be >= 0 and max_bytes > 0")
        script = (
            f"[ -f {shlex.quote(folder)}/output ] || exit {_EXIT_NOT_FOUND}; "
            f"tail -c +{offset + 1} {shlex.quote(folder)}/output | head -c {max_bytes} | base64"
        )
        output = await _exec(self._shell, script)
        if output.return_code == _EXIT_NOT_FOUND:
            raise JobNotFound(f"no such job: {job_id}")
        if output.return_code != 0:
            raise SandboxError(f"reading the job's output failed: {(output.stdout or '')[-300:]}")
        data = _unbase64(output.stdout or "")
        return JobOutput(data=data, offset=offset, next_offset=offset + len(data))

    async def kill_job(self, job_id: JobId) -> JobStatus:
        """Kill the job and everything it started; no-op if it already ended.

        The job's process group is signalled (it has one of its own when the image
        has ``setsid``), and so is every process whose environment carries the
        job's marker (:data:`JOB_MARKER`), which also finds children that left the
        group or a job started without ``setsid``.
        """
        checked = _check_job_id(job_id)
        folder = shlex.quote(f"{JOBS_DIR}/{checked}")
        script = (
            f"[ -d {folder} ] || exit {_EXIT_NOT_FOUND}; "
            f"[ -f {folder}/exit_code ] && exit 0; "
            f"pid=$(cat {folder}/pid 2>/dev/null) || exit 0; : > {folder}/killed; "
            'kill -TERM -- "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null; '
            f"{_kill_marked(JOB_MARKER, checked, 'TERM')}; "
            f"sleep {_KILL_AFTER_S / 10:g}; "
            'kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null; '
            f"{_kill_marked(JOB_MARKER, checked, 'KILL')}; true"
        )
        output = await _exec(self._shell, script)
        if output.return_code == _EXIT_NOT_FOUND:
            raise JobNotFound(f"no such job: {job_id}")
        return await self.job_status(job_id)

    async def wait_job(self, job_id: JobId, timeout_s: float) -> JobStatus:
        """Poll the job until it ends or ``timeout_s`` passes."""
        if not math.isfinite(timeout_s) or timeout_s < 0:
            raise SandboxError(f"timeout must be a finite number >= 0, got {timeout_s!r}")
        deadline = self._clock.monotonic() + timeout_s
        interval = _POLL_INITIAL_S
        while True:
            status = await self.job_status(job_id)
            remaining = deadline - self._clock.monotonic()
            if status.done or remaining <= 0:
                return status
            await self._clock.sleep(min(interval, remaining))
            interval = min(interval * 2, _POLL_MAX_S)

    async def list_jobs(self) -> tuple[JobStatus, ...]:
        """Return every job of this container, oldest id first."""
        return tuple(sorted(await self._statuses(None), key=lambda status: status.job_id))

    async def _statuses(self, job_id: JobId | None) -> list[JobStatus]:
        """Return the status of one job, or of all jobs when ``job_id`` is ``None``."""
        pattern = shlex.quote(job_id) if job_id is not None else "*"
        script = (
            f"cd {JOBS_DIR} 2>/dev/null || exit 0; for d in {pattern}; do "
            '[ -d "$d" ] || continue; pid=$(cat "$d/pid" 2>/dev/null || echo -); '
            'if [ -f "$d/killed" ]; then s=killed; c=-; '
            'elif [ -f "$d/exit_code" ]; then s=exited; c=$(cat "$d/exit_code"); '
            'elif [ "$pid" != - ] && kill -0 "$pid" 2>/dev/null; then s=running; c=-; '
            "else s=lost; c=-; fi; "
            'n=$(wc -c < "$d/output" 2>/dev/null || echo 0); '
            'echo "$d $s $c $pid $n"; done'
        )
        output = await _exec(self._shell, script)
        if output.return_code != 0:
            raise SandboxError(f"reading job status failed: {(output.stdout or '')[-300:]}")
        return [
            status
            for line in (output.stdout or "").splitlines()
            if (status := _parse_status(line)) is not None
        ]

    # --- files --------------------------------------------------------------------

    async def put_file(self, path: str, data: bytes) -> None:
        """Write ``data`` to ``path`` in the workspace, atomically (temp file, rename)."""
        target = self._path(path)
        temporary = f"{target}.atrox-{secrets.token_hex(4)}"
        parent = shlex.quote(str(target.parent))
        made = await _exec(self._shell, f"mkdir -p {parent}")
        if made.return_code != 0:
            raise SandboxError(f"cannot create {target.parent}: {(made.stdout or '')[-300:]}")
        await self._upload_bytes(data, temporary)
        moved = await _exec(
            self._shell, f"mv -f {shlex.quote(temporary)} {shlex.quote(str(target))}"
        )
        if moved.return_code != 0:
            await _exec(self._shell, f"rm -f {shlex.quote(temporary)}")
            raise SandboxError(f"cannot write {target}: {(moved.stdout or '')[-300:]}")

    async def get_file(self, path: str) -> bytes:
        """Return the contents of the regular file at ``path``."""
        target = self._path(path)
        await self._flush(str(target))
        quoted = shlex.quote(str(target))
        size = await _exec(
            self._shell, f"[ -f {quoted} ] || exit {_EXIT_NOT_FOUND}; wc -c < {quoted}"
        )
        if size.return_code == _EXIT_NOT_FOUND:
            raise SandboxFileNotFound(f"no such file: {path}")
        text = (size.stdout or "").strip()
        if size.return_code != 0 or not text.isdigit():
            raise SandboxError(f"cannot read {target}: {text[-300:]}")
        if int(text) > self._max_file:
            raise SandboxError(f"{path} is larger than {self._max_file} bytes")
        with tempfile.TemporaryDirectory(prefix="atrox-tbench-") as scratch:
            local = Path(scratch) / "file"
            try:
                await self._shell.download_file(str(target), local)
                return await asyncio.to_thread(local.read_bytes)
            except OSError as exc:
                raise SandboxError(f"cannot read {target}: {exc}") from exc
            except Exception as exc:
                raise SandboxError(f"copying {target} out of the container failed: {exc}") from exc

    async def health(self) -> HealthReport:
        """Report whether the container still runs commands."""
        try:
            output = await self._shell.exec("true", timeout_sec=_CONTROL_TIMEOUT_S)
        except Exception as exc:
            return HealthReport(False, _BACKEND_NAME, f"the task container is gone: {exc}")
        if output.return_code != 0:
            return HealthReport(False, _BACKEND_NAME, f"`true` exited {output.return_code}")
        return HealthReport(True, _BACKEND_NAME, f"task container, workdir {self.workspace_root}")

    # --- helpers ------------------------------------------------------------------

    def _path(self, path: str | None) -> PurePosixPath:
        """Return ``path`` as an absolute path under the workspace root (lexical check)."""
        root = self._facts.workdir
        if not path:
            return root
        if "\x00" in path:
            raise SandboxError("path contains a NUL byte")
        normalised = PurePosixPath(posixpath.normpath(posixpath.join(str(root), path)))
        if normalised != root and root not in normalised.parents:
            raise SandboxError(f"path is outside the workspace: {path!r}")
        return normalised

    async def _flush(self, text: str) -> None:
        """Copy the spilled output ``text`` (a command line or a path) names into the container."""
        if self._spill is not None:
            await self._spill.provide(self._shell, text)

    async def _upload_bytes(self, data: bytes, target: str) -> None:
        """Copy ``data`` into the container at ``target`` through a host temp file."""
        with tempfile.TemporaryDirectory(prefix="atrox-tbench-") as scratch:
            local = Path(scratch) / "upload"
            await asyncio.to_thread(local.write_bytes, data)
            try:
                await self._shell.upload_file(local, target)
            except Exception as exc:
                raise SandboxError(f"copying into the container failed: {exc}") from exc


async def _exec(
    shell: TaskShell,
    script: str,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
) -> ShellOutput:
    """Run one of the backend's own control scripts.

    Raises:
        SandboxError: If the environment could not run it.
    """
    try:
        return await shell.exec(script, cwd=cwd, env=env, timeout_sec=_CONTROL_TIMEOUT_S)
    except Exception as exc:
        raise SandboxError(f"the task container did not run a control command: {exc}") from exc


def _command_text(cmd: Command) -> str:
    """Return ``cmd`` as one shell command line; refuse empty or NUL-bearing commands."""
    parts = [cmd] if isinstance(cmd, str) else list(cmd)
    if not parts or not parts[0]:
        raise SandboxError("command is empty")
    if any("\x00" in part for part in parts):
        raise SandboxError("command contains a NUL byte")
    return cmd if isinstance(cmd, str) else shlex.join(cmd)


def _check_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Return a copy of ``env``; refuse names that are not shell identifiers."""
    checked: dict[str, str] = {}
    for name, value in (env or {}).items():
        if not name.isidentifier() or not name.isascii():
            raise SandboxError(f"invalid environment variable name: {name!r}")
        if name in (EXEC_MARKER, JOB_MARKER):
            raise SandboxError(f"environment variable {name} is reserved for the sandbox")
        if "\x00" in value:
            raise SandboxError(f"environment variable {name} contains a NUL byte")
        checked[name] = value
    return checked


def _check_timeout(timeout_s: float | None, default_s: float) -> float:
    """Return the timeout to use; refuse values outside ``(0, one day]``."""
    value = default_s if timeout_s is None else timeout_s
    if not math.isfinite(value) or value <= 0 or value > _MAX_TIMEOUT_S:
        raise SandboxError(f"timeout must be between 0 and {_MAX_TIMEOUT_S:.0f} s, got {value!r}")
    return float(value)


def _check_job_id(job_id: str) -> JobId:
    """Return ``job_id`` if it is a valid id (it becomes a directory name)."""
    if not job_id or len(job_id) > _MAX_JOB_ID or not all(c.isalnum() or c in "_-" for c in job_id):
        raise SandboxError(f"invalid job id: {job_id!r}")
    return JobId(job_id)


def _seconds(limit: float) -> str:
    """Return ``limit`` as the duration argument of GNU ``timeout``."""
    return f"{limit:.3f}".rstrip("0").rstrip(".")


def _capped(data: bytes, limit: int) -> tuple[bytes, bool]:
    """Return ``data`` cut to ``limit`` bytes and whether it was cut."""
    return (data[:limit], True) if len(data) > limit else (data, False)


def _unbase64(text: str) -> bytes:
    """Decode ``base64`` output (wrapped in lines)."""
    try:
        return base64.b64decode("".join(text.split()), validate=True)
    except ValueError as exc:
        raise SandboxError(f"the job's output could not be decoded: {exc}") from exc


_STATES: Final[Mapping[str, JobState]] = MappingProxyType(
    {
        "running": JobState.RUNNING,
        "exited": JobState.EXITED,
        "killed": JobState.KILLED,
        "lost": JobState.LOST,
    }
)


def _kill_marked(variable: str, value: str, signal: str = "KILL") -> str:
    """Return a script that signals every process whose environment has ``variable=value``.

    Reads ``/proc/<pid>/environ``; the script's own shell does not carry the marker.
    """
    entry = shlex.quote(f"{variable}={value}")
    return (
        "for p in /proc/[0-9]*; do "
        f"tr '\\0' '\\n' < \"$p/environ\" 2>/dev/null | grep -qx -- {entry} && "
        f'kill -{signal} "${{p#/proc/}}" 2>/dev/null; done'
    )


def _parse_status(line: str) -> JobStatus | None:
    """Parse one ``<id> <state> <exit> <pid> <bytes>`` line of the status script."""
    fields = line.split()
    if len(fields) != _STATUS_FIELDS or fields[1] not in _STATES:
        return None
    job_id, state, code, pid, size = fields
    return JobStatus(
        job_id=JobId(job_id),
        state=_STATES[state],
        exit_code=int(code) if code.lstrip("-").isdigit() else None,
        pid=int(pid) if pid.isdigit() else None,
        output_bytes=int(size) if size.isdigit() else 0,
    )
