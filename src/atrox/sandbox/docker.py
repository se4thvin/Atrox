"""``DockerBackend``: run everything inside the hardened sandbox container.

The backend drives the ``docker`` CLI through a :class:`ProcessRunner`; there is no
Docker SDK dependency. Three things are worth knowing about how it works:

**Lifecycle.** The container is tracked by the state machine in
:mod:`atrox.sandbox.lifecycle`. Every operation calls :meth:`ensure_running` first,
which runs ``docker compose up``: a running container with the same settings is
adopted untouched, anything else is created or restarted.

**Timeouts kill inside the container.** Killing the ``docker exec`` client does not
stop the process it started, so each command runs under GNU ``timeout`` *inside* the
container, which kills the command's process group at the deadline. Every command
also carries a unique ``ATROX_EXEC_ID`` environment variable; after a timeout or a
cancellation the backend sweeps ``/proc`` for processes carrying that id and kills
them, which also catches children that moved to their own session.

**Jobs live in the container.** A background job is started with ``setsid`` and
leaves its pid, merged output and exit code in ``/workspace/.agent/jobs/<id>/``.
Nothing about a job is kept in this object, so jobs survive a harness restart and any
new ``DockerBackend`` for the same container finds them again.
"""

import asyncio
import shlex
from collections.abc import AsyncGenerator, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from atrox.core.clock import Clock, SystemClock
from atrox.core.config import SandboxConfig
from atrox.core.errors import SandboxError
from atrox.core.ids import IdGenerator
from atrox.core.statemachine import StateMachine, TransitionObserver
from atrox.sandbox._common import (
    DEFAULT_MAX_FILE_BYTES,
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
from atrox.sandbox.compose import (
    compose_project,
    compose_stop,
    compose_up,
    container_name_for,
    inspect_container,
)
from atrox.sandbox.lifecycle import ContainerState, new_container_machine
from atrox.sandbox.process import AsyncioProcessRunner, ProcessResult, ProcessRunner

__all__ = ["DockerBackend", "DockerOptions"]

EXEC_ID_VAR: Final[str] = "ATROX_EXEC_ID"
JOB_ID_VAR: Final[str] = "ATROX_JOB_ID"

_EXIT_NOT_FOUND: Final[int] = 3
_EXIT_EXISTS: Final[int] = 4
_KILLED_EXIT_CODES: Final[frozenset[int]] = frozenset({TIMEOUT_EXIT_CODE, 137})
_STATUS_FIELDS: Final[int] = 5
_JOBS_ROOT: Final[str] = f"{WORKSPACE_ROOT}/{JOBS_SUBDIR}"
_STDERR_TAIL: Final[int] = 2000
# Slack on top of the in-container timeout before the docker client itself is
# killed: covers `docker exec` start-up and the TERM -> KILL escalation.
_CLIENT_SLACK_S: Final[float] = 15.0
# How the docker CLI reports that it could not even start the command. Matched only
# against the start of stderr of a failed call that printed nothing to stdout.
_GONE_PREFIXES: Final[tuple[bytes, ...]] = (
    b"error response from daemon: no such container",
    b"error response from daemon: container ",
    b"cannot connect to the docker daemon",
    b"error during connect",
)

# The scripts below run inside the container with `sh -c SCRIPT atrox ARGS...`.
# Everything variable is passed as a positional argument, never pasted into the
# script text, so no value can be interpreted as shell code.

# has_marker PID MARKER: true if the process has MARKER (NAME=value) in its environment.
# sweep MARKER: kill every process that carries MARKER.
_SH_FUNCTIONS: Final[str] = r"""
has_marker() {
  { tr '\0' '\n' < "/proc/$1/environ"; } 2>/dev/null | grep -qxF -- "$2"
}
sweep() {
  for _round in 1 2 3; do
    _found=0
    for _proc in /proc/[0-9]*; do
      _pid="${_proc#/proc/}"
      [ "$_pid" = "$$" ] && continue
      if has_marker "$_pid" "$1"; then
        kill -KILL "$_pid" 2>/dev/null && _found=1
      fi
    done
    [ "$_found" = 0 ] && break
    sleep 0.1
  done
  return 0
}
"""

# args: MARKER
_SH_SWEEP: Final[str] = _SH_FUNCTIONS + 'sweep "$1"\n'

# args: JOB_DIR COMMAND_TEXT ARGV...   (cwd and environment come from docker exec)
_SH_JOB_START: Final[str] = r"""
set -eu
dir="$1"; text="$2"; shift 2
if [ -e "$dir" ]; then exit 4; fi
mkdir -p "$dir"
printf '%s\n' "$text" > "$dir/command"
: > "$dir/output"
setsid sh -c '
  dir="$1"; shift
  echo "$$" > "$dir/pid.tmp" && mv -f "$dir/pid.tmp" "$dir/pid"
  "$@" >> "$dir/output" 2>&1
  code=$?
  echo "$code" > "$dir/exit_code.tmp" && mv -f "$dir/exit_code.tmp" "$dir/exit_code"
' atrox-job "$dir" "$@" < /dev/null > /dev/null 2>&1 &
tries=0
while [ ! -s "$dir/pid" ] && [ "$tries" -lt 200 ]; do sleep 0.05; tries=$((tries + 1)); done
cat "$dir/pid"
"""

# args: JOBS_ROOT [JOB_ID...]   (no ids: every job). One line per job:
#   ID STATE EXIT_CODE PID OUTPUT_BYTES   with "-" for an unknown value.
_SH_JOB_STATUS: Final[str] = (
    _SH_FUNCTIONS
    + r"""
report() {
  dir="$1/$2"; id="$2"
  if [ ! -f "$dir/output" ]; then echo "$id missing - - 0"; return 0; fi
  pid="$(cat "$dir/pid" 2>/dev/null || true)"
  case "$pid" in ''|*[!0-9]*) pid=- ;; esac
  state=lost
  if [ ! -f "$dir/exit_code" ] && [ "$pid" != - ] && has_marker "$pid" "ATROX_JOB_ID=$id"; then
    state=running
  fi
  code=-
  # Read the exit code after the liveness check: a job that ends in between has
  # written it by now, so it is never reported as lost.
  if [ -f "$dir/exit_code" ]; then
    code="$(cat "$dir/exit_code")"
    case "$code" in ''|*[!0-9]*) code=- ;; esac
    if [ -f "$dir/killed" ]; then state=killed; else state=exited; fi
  fi
  size="$(wc -c < "$dir/output" 2>/dev/null || echo 0)"
  echo "$id $state $code $pid $((size))"
}
root="$1"; shift
if [ "$#" -gt 0 ]; then
  for id in "$@"; do report "$root" "$id"; done
elif [ -d "$root" ]; then
  for entry in "$root"/*/; do
    [ -d "$entry" ] || continue
    id="$(basename "$entry")"
    case "$id" in *[!A-Za-z0-9_-]*) continue ;; esac
    report "$root" "$id"
  done
fi
"""
)

# args: JOB_DIR JOB_ID GRACE_TENTHS
_SH_JOB_KILL: Final[str] = (
    _SH_FUNCTIONS
    + r"""
dir="$1"; id="$2"; grace="$3"
[ -f "$dir/output" ] || exit 3
[ -f "$dir/exit_code" ] && exit 0
marker="ATROX_JOB_ID=$id"
pid="$(cat "$dir/pid" 2>/dev/null || true)"
case "$pid" in ''|*[!0-9]*) pid= ;; esac
if [ -n "$pid" ] && has_marker "$pid" "$marker"; then
  kill -s TERM -- "-$pid" 2>/dev/null || true
  tries=0
  while has_marker "$pid" "$marker" && [ "$tries" -lt "$grace" ]; do
    sleep 0.1; tries=$((tries + 1))
  done
  kill -s KILL -- "-$pid" 2>/dev/null || true
fi
sweep "$marker"
if [ ! -f "$dir/exit_code" ]; then
  : > "$dir/killed"
  echo 137 > "$dir/exit_code.tmp" && mv -f "$dir/exit_code.tmp" "$dir/exit_code"
fi
"""
)

# args: FILE FIRST_BYTE(1-based) MAX_BYTES
_SH_JOB_OUTPUT: Final[str] = r"""
[ -f "$1" ] || exit 3
tail -c "+$2" "$1" | head -c "$3"
"""

# args: PATH   (contents on stdin)
_SH_PUT_FILE: Final[str] = r"""
set -eu
mkdir -p "$(dirname "$1")"
tmp="$1.atrox-tmp.$$"
trap 'rm -f "$tmp"' EXIT
cat > "$tmp"
mv -f "$tmp" "$1"
"""

# args: PATH MAX_BYTES_PLUS_ONE
_SH_GET_FILE: Final[str] = r"""
[ -f "$1" ] || exit 3
head -c "$2" "$1"
"""


@dataclass(frozen=True, slots=True)
class DockerOptions:
    """Tunable behaviour of :class:`DockerBackend`.

    The default command timeout and the output cap are not here: they come from
    ``SandboxConfig`` (``default_timeout_s``, ``max_output_bytes``).

    Attributes:
        user: The non-root user every command runs as inside the container.
        shell: Prefix that turns a command string into an argument vector.
        kill_grace_s: Seconds between SIGTERM and SIGKILL when a command times out
            or a job is killed.
        control_timeout_s: Limit for the backend's own short ``docker exec`` calls
            (job bookkeeping, health).
        transfer_timeout_s: Limit for one ``put_file`` or ``get_file``.
        max_file_bytes: Largest file ``get_file`` returns.
        docker: The docker executable.
    """

    user: str = "atrox"
    shell: tuple[str, ...] = ("bash", "-c")
    kill_grace_s: float = 2.0
    control_timeout_s: float = 30.0
    transfer_timeout_s: float = 120.0
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    docker: str = "docker"


class DockerBackend:
    """An :class:`~atrox.sandbox.backend.ExecBackend` backed by a Docker container."""

    def __init__(  # noqa: PLR0913 - the collaborators are all optional and injected
        self,
        config: SandboxConfig,
        *,
        runner: ProcessRunner | None = None,
        clock: Clock | None = None,
        new_id: Callable[[], str] | None = None,
        options: DockerOptions | None = None,
        assets: Path | None = None,
    ) -> None:
        """Create a backend; nothing is started until the first operation.

        Args:
            config: Container name, image, workspace, GPU, network mode and limits.
            runner: Runs host processes; default is the real asyncio runner.
            clock: Time source for ``wait_job``; default is the system clock.
            new_id: Returns a fresh unique id (letters and digits) for commands and
                jobs; default is a ULID generator.
            options: Behaviour knobs; default :class:`DockerOptions`.
            assets: Directory with the compose files; default is the shipped one.
        """
        self._config: Final[SandboxConfig] = config
        self._container: Final[str] = container_name_for(config)
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._runner: Final[ProcessRunner] = (
            runner if runner is not None else AsyncioProcessRunner(self._clock)
        )
        self._new_id: Final[Callable[[], str]] = (
            new_id if new_id is not None else IdGenerator().ulid
        )
        self._options: Final[DockerOptions] = options if options is not None else DockerOptions()
        self._assets: Final[Path | None] = assets
        self._machine: Final[StateMachine[ContainerState]] = new_container_machine()
        self._lock: Final[asyncio.Lock] = asyncio.Lock()

    # --- lifecycle -------------------------------------------------------------------

    @property
    def workspace_root(self) -> PurePosixPath:
        """The workspace root inside the container (``/workspace``)."""
        return WORKSPACE_ROOT

    @property
    def container_name(self) -> str:
        """Name of the container this backend drives."""
        return self._container

    @property
    def state(self) -> ContainerState:
        """What this backend currently knows about its container."""
        return self._machine.state

    def subscribe(self, observer: TransitionObserver[ContainerState]) -> Callable[[], None]:
        """Call ``observer(old, new, reason)`` after every container state change.

        This is the hook the layers above use to turn transitions into events.
        Returns a function that removes the observer.
        """
        return self._machine.subscribe(observer)

    async def ensure_running(self) -> None:
        """Make sure the container is running, creating or adopting it if needed.

        Cheap when the backend already knows the container runs. Safe to call from
        several tasks at once.

        Raises:
            SandboxError: If the container cannot be started; the state is then
                ``FAILED`` and the next call tries again.
        """
        if self._is_running():
            return
        async with self._lock:
            if self._is_running():  # another task got here first
                return
            self._machine.transition(ContainerState.CREATING, reason="ensure_running")
            try:
                reason = await self._adopt_or_create()
            except BaseException as exc:
                # Includes cancellation: an interrupted start is a failed start.
                self._machine.transition(ContainerState.FAILED, reason=_reason(exc))
                raise
            self._machine.transition(ContainerState.RUNNING, reason=reason)

    def _is_running(self) -> bool:
        return self._machine.state is ContainerState.RUNNING

    async def stop(self) -> None:
        """Stop the container if this backend knows it is running; else do nothing.

        Stopping kills running jobs. The container and its package volume are kept;
        use :func:`atrox.sandbox.compose.compose_down` to remove them.

        Raises:
            SandboxError: If the container cannot be stopped (state ``FAILED``).
        """
        async with self._lock:
            if self._machine.state is not ContainerState.RUNNING:
                return
            self._machine.transition(ContainerState.STOPPING, reason="stop")
            try:
                await compose_stop(self._config, runner=self._runner, assets=self._assets)
            except BaseException as exc:
                self._machine.transition(ContainerState.FAILED, reason=_reason(exc))
                raise
            self._machine.transition(ContainerState.STOPPED, reason="stopped")

    async def health(self) -> HealthReport:
        """Report whether the container is running, without starting it."""
        name = self._container
        try:
            info = await inspect_container(name, runner=self._runner, docker=self._options.docker)
        except SandboxError as exc:
            return HealthReport(ok=False, backend="docker", detail=str(exc))
        if not info.running:
            return HealthReport(
                ok=False, backend="docker", detail=f"container {name} is {info.status}"
            )
        project = compose_project(self._config, assets=self._assets, require_workspace=False)
        if info.project != project.name:
            return HealthReport(
                ok=False,
                backend="docker",
                detail=f"container {name} does not belong to compose project {project.name}",
            )
        return HealthReport(
            ok=True, backend="docker", detail=f"container {name} is running ({info.image})"
        )

    async def _adopt_or_create(self) -> str:
        """Bring the container to running; return the reason for the transition."""
        before = await inspect_container(
            self._container, runner=self._runner, docker=self._options.docker
        )
        # `compose up` is idempotent: it leaves a running container with the same
        # configuration alone (so its jobs survive), recreates one whose settings
        # changed, and refuses a container that belongs to something else or serves
        # another workspace.
        await compose_up(self._config, runner=self._runner, assets=self._assets)
        if before.running:
            return "adopted running container"
        return "started existing container" if before.exists else "created container"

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
        """Run a command in the container; see ``ExecBackend.run``."""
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
        limit = check_timeout(timeout_s, self._config.default_timeout_s)
        marker = f"{EXEC_ID_VAR}={self._new_id()}"
        grace = self._options.kill_grace_s
        argv = [
            *self._exec_prefix(workspace_path(cwd), {**check_env(env)}, marker, stdin is not None),
            "timeout",
            "--signal=TERM",
            f"--kill-after={grace:.3f}",
            f"{limit:.3f}",
            *self._command_argv(cmd),
        ]
        await self.ensure_running()
        try:
            result = await self._runner.run(
                argv,
                timeout_s=limit + grace + _CLIENT_SLACK_S,
                stdin=stdin,
                max_output_bytes=self._config.max_output_bytes,
                on_chunk=on_chunk,
            )
        except asyncio.CancelledError:
            # The docker client is dead; the command inside the container is not.
            await asyncio.shield(self._sweep(marker))
            raise
        self._raise_if_gone(result)
        timed_out = result.timed_out or (
            result.exit_code in _KILLED_EXIT_CODES and result.duration_s >= limit
        )
        if timed_out:
            await self._sweep(marker)
        return ExecResult(
            exit_code=TIMEOUT_EXIT_CODE if timed_out else result.exit_code,
            stdout=result.stdout,
            stderr=result.stderr,
            duration_s=result.duration_s,
            timed_out=timed_out,
            truncated=result.truncated,
        )

    def _command_argv(self, cmd: Command) -> list[str]:
        return [*self._options.shell, cmd] if isinstance(cmd, str) else list(cmd)

    def _exec_prefix(
        self, cwd: PurePosixPath | None, env: Mapping[str, str], marker: str | None, stdin: bool
    ) -> list[str]:
        """Return ``docker exec [flags] CONTAINER`` for a command run as the user."""
        argv = [self._options.docker, "exec"]
        if stdin:
            argv.append("--interactive")
        argv += ["--user", self._options.user]
        if cwd is not None:
            argv += ["--workdir", str(cwd)]
        if marker is not None:
            argv += ["--env", marker]
        for name, value in env.items():
            argv += ["--env", f"{name}={value}"]
        argv.append(self._container)
        return argv

    async def _control(
        self,
        script: str,
        *args: str,
        stdin: bytes | None = None,
        timeout_s: float | None = None,
        max_output_bytes: int | None = None,
        prefix: list[str] | None = None,
    ) -> ProcessResult:
        """Run one of the bookkeeping scripts inside the container."""
        await self.ensure_running()
        head = (
            prefix if prefix is not None else self._exec_prefix(None, {}, None, stdin is not None)
        )
        result = await self._runner.run(
            [*head, "sh", "-c", script, "atrox", *args],
            timeout_s=timeout_s if timeout_s is not None else self._options.control_timeout_s,
            stdin=stdin,
            max_output_bytes=(
                max_output_bytes if max_output_bytes is not None else self._config.max_output_bytes
            ),
        )
        if result.timed_out:
            raise SandboxError("the sandbox did not answer in time")
        self._raise_if_gone(result)
        return result

    async def _sweep(self, marker: str) -> None:
        """Kill every process in the container that carries ``marker``. Best effort."""
        argv = [*self._exec_prefix(None, {}, None, False), "sh", "-c", _SH_SWEEP, "atrox", marker]
        try:
            await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        except SandboxError:
            return

    def _raise_if_gone(self, result: ProcessResult) -> None:
        """Raise if ``docker exec`` failed because the container is not there."""
        if result.exit_code == 0 or result.timed_out or result.stdout:
            return
        if not result.stderr.lstrip().lower().startswith(_GONE_PREFIXES):
            return
        detail = result.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
        if self._machine.state is ContainerState.RUNNING:
            self._machine.transition(ContainerState.FAILED, reason=detail)
        raise SandboxError(f"sandbox container is not available: {detail}")

    # --- jobs ------------------------------------------------------------------------

    async def start_job(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JobId:
        """Start a detached job in the container; see ``ExecBackend.start_job``."""
        check_command(cmd)
        job_id = check_job_id(f"job-{self._new_id()}")
        text = cmd if isinstance(cmd, str) else shlex.join(cmd)
        prefix = self._exec_prefix(
            workspace_path(cwd), check_env(env), f"{JOB_ID_VAR}={job_id}", False
        )
        result = await self._control(
            _SH_JOB_START, _job_dir(job_id), text, *self._command_argv(cmd), prefix=prefix
        )
        if result.exit_code == _EXIT_EXISTS:
            raise SandboxError(f"job {job_id} already exists")
        if result.exit_code != 0 or not result.stdout.strip().isdigit():
            raise SandboxError(_script_failure("starting the job", result))
        return job_id

    async def job_status(self, job_id: JobId) -> JobStatus:
        """Return the job's state as recorded inside the container."""
        check_job_id(job_id)
        statuses = await self._statuses(job_id)
        if len(statuses) != 1:
            raise SandboxError(f"unexpected status output for job {job_id}")
        return statuses[0]

    async def list_jobs(self) -> tuple[JobStatus, ...]:
        """Return every job found under ``/workspace/.agent/jobs``."""
        return tuple(sorted(await self._statuses(), key=lambda status: status.job_id))

    async def job_output(
        self, job_id: JobId, offset: int = 0, *, max_bytes: int = DEFAULT_JOB_OUTPUT_BYTES
    ) -> JobOutput:
        """Return a slice of the job's merged stdout and stderr."""
        check_job_id(job_id)
        if offset < 0 or max_bytes <= 0:
            raise SandboxError("offset must be >= 0 and max_bytes > 0")
        result = await self._control(
            _SH_JOB_OUTPUT,
            f"{_job_dir(job_id)}/output",
            str(offset + 1),
            str(max_bytes),
            max_output_bytes=max_bytes,
        )
        if result.exit_code == _EXIT_NOT_FOUND:
            raise JobNotFound(f"no such job: {job_id}")
        if result.exit_code != 0:
            raise SandboxError(_script_failure("reading job output", result))
        return JobOutput(data=result.stdout, offset=offset, next_offset=offset + len(result.stdout))

    async def kill_job(self, job_id: JobId) -> JobStatus:
        """Kill the job's process group and anything else it started."""
        check_job_id(job_id)
        grace_tenths = max(1, round(self._options.kill_grace_s * 10))
        result = await self._control(
            _SH_JOB_KILL,
            _job_dir(job_id),
            job_id,
            str(grace_tenths),
            timeout_s=self._options.control_timeout_s + self._options.kill_grace_s,
        )
        if result.exit_code == _EXIT_NOT_FOUND:
            raise JobNotFound(f"no such job: {job_id}")
        if result.exit_code != 0:
            raise SandboxError(_script_failure("killing the job", result))
        return await self.job_status(job_id)

    async def wait_job(self, job_id: JobId, timeout_s: float) -> JobStatus:
        """Poll until the job ends or ``timeout_s`` passes."""
        return await wait_for_job(self.job_status, job_id, timeout_s, self._clock)

    async def _statuses(self, *job_ids: JobId) -> list[JobStatus]:
        result = await self._control(_SH_JOB_STATUS, _JOBS_ROOT, *job_ids)
        if result.exit_code != 0:
            raise SandboxError(_script_failure("reading job status", result))
        return [
            _parse_status(line) for line in result.stdout.decode("ascii", "replace").splitlines()
        ]

    # --- files -----------------------------------------------------------------------

    async def put_file(self, path: str, data: bytes) -> None:
        """Write a file in the workspace (temporary name, then rename)."""
        target = _file_path(path)
        result = await self._control(
            _SH_PUT_FILE, str(target), stdin=data, timeout_s=self._options.transfer_timeout_s
        )
        if result.exit_code != 0:
            raise SandboxError(_script_failure(f"writing {target}", result))

    async def get_file(self, path: str) -> bytes:
        """Read a file from the workspace."""
        target = _file_path(path)
        limit = self._options.max_file_bytes
        result = await self._control(
            _SH_GET_FILE,
            str(target),
            str(limit + 1),
            timeout_s=self._options.transfer_timeout_s,
            max_output_bytes=limit + 1,
        )
        if result.exit_code == _EXIT_NOT_FOUND:
            raise SandboxFileNotFound(f"no such file: {target}")
        if result.exit_code != 0:
            raise SandboxError(_script_failure(f"reading {target}", result))
        if len(result.stdout) > limit:
            raise SandboxError(f"{target} is larger than the {limit}-byte transfer limit")
        return result.stdout


def _job_dir(job_id: JobId) -> str:
    return f"{_JOBS_ROOT}/{job_id}"


def _file_path(path: str) -> PurePosixPath:
    target = workspace_path(path)
    if target == WORKSPACE_ROOT:
        raise SandboxError("path names the workspace root, not a file")
    return target


def _parse_status(line: str) -> JobStatus:
    """Parse one ``ID STATE EXIT_CODE PID OUTPUT_BYTES`` line of the status script."""
    fields = line.split()
    if len(fields) != _STATUS_FIELDS:
        raise SandboxError(f"unexpected job status line: {line!r}")
    job_id, state, code, pid, size = fields
    if state == "missing":
        raise JobNotFound(f"no such job: {job_id}")
    try:
        return JobStatus(
            job_id=check_job_id(job_id),
            state=JobState(state),
            exit_code=None if code == "-" else int(code),
            pid=None if pid == "-" else int(pid),
            output_bytes=int(size),
        )
    except ValueError as exc:
        raise SandboxError(f"unexpected job status line: {line!r}") from exc


def _script_failure(what: str, result: ProcessResult) -> str:
    detail = result.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
    return f"{what} failed (exit {result.exit_code}): {detail or 'no error output'}"


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
