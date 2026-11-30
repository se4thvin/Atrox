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
them, which also catches children that moved to their own session. The sweep is not
a guarantee: a process that both leaves the process group and clears its environment
(``env -i setsid ...``) outlives it. Such a process is still bounded by the
container's process, memory and CPU limits and dies with the container.

**The container's own failures are never passed off as the command's.** ``docker
exec`` uses the same exit code and stderr for "your command failed" and "I could not
run it", and a command can print anything. A result that looks like a docker failure
is therefore checked out of band (``docker inspect`` plus a one-process health
probe). If the container is gone the state becomes ``FAILED``; if it is up but cannot
start processes (a fork bomb used up the process limit) it is killed from the host
and restarted by the next call. In both cases ``SandboxError`` is raised. If the
container is healthy the result is returned as the command's own.

**Jobs live in the container.** A background job is started with ``setsid`` and
leaves its pid, merged output and exit code in ``/workspace/.agent/jobs/<id>/``.
Nothing about a job is kept in this object, so jobs survive a harness restart and any
new ``DockerBackend`` for the same container finds them again. The one exception is
:meth:`DockerBackend.job_identity`: the session id and leader start time the start
script read from ``/proc`` of the process it started, which callers that must tell a
job's processes from anything else (a goal sparing its jobs) record themselves.

**Host-executed and memory files are read-only while guardrails are on.** With
``protect_host_paths`` (the default; the application turns it off together with the
guardrails) the container gets read-only mounts of ``.git/hooks``, ``.git/config``,
``.vscode``, the agent's memory files and the other paths in
:mod:`atrox.sandbox.protected`. ``put_file`` to such
a path, which the file tools only do after the policy engine let the write through,
is written from the host instead.

**Long commands.** A command line is one argument of ``docker exec``, and Windows
limits a whole command line to 32 767 characters (Linux limits one argument to
128 KiB). A longer script is first written to a file in the container's ``/tmp`` and
run from there.
"""

import asyncio
import shlex
from collections.abc import AsyncGenerator, Callable, Collection, Mapping
from contextlib import suppress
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
    EXEC_ID_VAR,
    JOB_ID_VAR,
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
    JobIdentity,
    JobNotFound,
    JobOutput,
    JobState,
    JobStatus,
    SandboxFileNotFound,
)
from atrox.sandbox.compose import (
    BASE_LABEL,
    PROTECTED_LABEL,
    ComposeProject,
    compose_project,
    compose_stop,
    compose_up,
    container_labels,
    container_name_for,
    host_workspace,
    inspect_container,
)
from atrox.sandbox.lifecycle import ContainerState, new_container_machine
from atrox.sandbox.process import AsyncioProcessRunner, ProcessResult, ProcessRunner
from atrox.sandbox.protected import is_protected, write_host_file

__all__ = ["DockerBackend", "DockerOptions", "StaleKeep"]


_EXIT_NOT_FOUND: Final[int] = 3
_EXIT_EXISTS: Final[int] = 4
_EXIT_OUTSIDE: Final[int] = 5
_EXIT_SURVIVORS: Final[int] = 7
# Every exit status the bookkeeping scripts produce on purpose.
_SCRIPT_EXIT_CODES: Final[frozenset[int]] = frozenset(
    {0, _EXIT_NOT_FOUND, _EXIT_EXISTS, _EXIT_OUTSIDE, _EXIT_SURVIVORS}
)
_KILLED_EXIT_CODES: Final[frozenset[int]] = frozenset({TIMEOUT_EXIT_CODE, 137})
_STATUS_FIELDS: Final[int] = 5
_JOBS_ROOT: Final[str] = f"{WORKSPACE_ROOT}/{JOBS_SUBDIR}"
_STDERR_TAIL: Final[int] = 2000
# Slack on top of the in-container timeout before the docker client itself is
# killed: covers `docker exec` start-up and the TERM -> KILL escalation.
_CLIENT_SLACK_S: Final[float] = 15.0
# How the docker CLI reports that it could not start the command at all. Only a
# hint: the command's own stderr can say the same, so a match is always confirmed
# with `docker inspect` and a health probe before anything is concluded from it.
_DOCKER_ERROR_PREFIXES: Final[tuple[bytes, ...]] = (
    b"error response from daemon",
    b"oci runtime exec failed",
    b"cannot connect to the docker daemon",
    b"error during connect",
)
# Exit codes with which `docker exec`, `timeout` and `env` report that *they* failed
# (could not fork, could not start the program) rather than the command.
_WRAPPER_EXIT_CODES: Final[frozenset[int]] = frozenset({125, 126})
# The container counts as out of processes when this share of its limit is in use.
_PIDS_EXHAUSTED_RATIO: Final[float] = 0.9
_PROBE_FIELDS: Final[int] = 2

# The scripts below run inside the container with `bash -c SCRIPT atrox ARGS...`.
# Everything variable is passed as a positional argument, never pasted into the
# script text, so no value can be interpreted as shell code.

# has_marker PID MARKER: true if the process has MARKER (NAME=value) in its environment.
# sweep MARKER: kill every process that carries MARKER; fails if some survive.
#
# Both use bash builtins only. They must work when the container has no process slot
# left (a fork bomb), which is exactly when a `tr | grep` pipeline cannot be started.
# The sweep first stops the processes, so that they cannot fork while it is still
# walking /proc, and then kills them.
_SH_FUNCTIONS: Final[str] = r"""
has_marker() {
  local vars=() var
  { mapfile -d '' vars < "/proc/$1/environ"; } 2>/dev/null || return 1
  for var in "${vars[@]}"; do
    [ "$var" = "$2" ] && return 0
  done
  return 1
}
sweep() {
  local pass proc pid found
  for pass in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
    found=0
    for proc in /proc/[0-9]*; do
      pid="${proc#/proc/}"
      [ "$pid" = "$$" ] && continue
      if has_marker "$pid" "$1"; then
        found=1
        if [ "$pass" -le 2 ]; then
          kill -STOP "$pid" 2>/dev/null
        else
          kill -KILL "$pid" 2>/dev/null
        fi
      fi
    done
    [ "$found" = 0 ] && return 0
  done
  return 7
}
"""

# args: MARKER
_SH_SWEEP: Final[str] = _SH_FUNCTIONS + 'sweep "$1"\n'

# No args. Prints "PIDS_IN_USE PIDS_LIMIT" (limit "max" if unlimited or unknown).
# Builtins only, so that it runs in a single process.
_SH_PROBE: Final[str] = r"""
current=0; limit=max
for dir in /sys/fs/cgroup /sys/fs/cgroup/pids; do
  if [ -r "$dir/pids.current" ] && [ -r "$dir/pids.max" ]; then
    read -r current < "$dir/pids.current"
    read -r limit < "$dir/pids.max"
    break
  fi
done
echo "$current $limit"
"""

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
leader=$!
tries=0
while [ ! -s "$dir/pid" ] && [ "$tries" -lt 200 ]; do sleep 0.05; tries=$((tries + 1)); done
# The job's identity, from /proc of the process this script started ($!), never
# from the job's files: its session id and its leader's start time.
identity="- -"
stat=""
if { read -r stat < "/proc/$leader/stat"; } 2>/dev/null; then
  set -f
  set -- ${stat##*) }
  set +f
  if [ "${4:-}" = "$leader" ] && [ -n "${20:-}" ]; then identity="$leader ${20}"; fi
fi
echo "$(cat "$dir/pid") $identity"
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
sweep "$marker" || exit 7
if [ ! -f "$dir/exit_code" ]; then
  : > "$dir/killed"
  echo 137 > "$dir/exit_code.tmp" && mv -f "$dir/exit_code.tmp" "$dir/exit_code"
fi
"""
)

# leader_of SESSION STARTED: true if SESSION's leader runs and started at STARTED (the
# job's identity, recorded host-side when it started). Fields after the command name
# in /proc/<pid>/stat: f[0] state, f[3] session, f[19] start time.
_SH_IDENTITY: Final[str] = r"""
fields() {
  local stat=""
  { read -r stat < "/proc/$1/stat"; } 2>/dev/null || return 1
  local rest="${stat##*) }"
  set -f
  f=($rest)
  set +f
}
leader_of() {
  fields "$1" || return 1
  [ "${f[0]}" != Z ] && [ "${f[3]}" = "$1" ] && [ "${f[19]}" = "$2" ]
}
"""

# args: SESSION STARTED   Prints `alive` if the job's leader still runs, else `gone`.
_SH_JOB_ALIVE: Final[str] = (
    _SH_IDENTITY
    + r"""
if leader_of "$1" "$2"; then echo alive; else echo gone; fi
"""
)

# args: SESSION:STARTED...   Kill every process of this user except those in the
# session of a job whose leader still runs with that start time (the identities the
# harness recorded; nothing a process can set for itself). PID 1 and zombies are
# left alone. A process is stopped first so it cannot fork while /proc is walked;
# the spared sessions are checked again on every pass, so a process that left a
# spared session (setsid) is killed on the next one. Exit 7 if some survive.
_SH_END_SPARING: Final[str] = (
    _SH_IDENTITY
    + r"""
for pass in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16; do
  valid=" "
  for pair in "$@"; do
    if leader_of "${pair%%:*}" "${pair#*:}"; then valid="$valid${pair%%:*} "; fi
  done
  found=0
  for proc in /proc/[0-9]*; do
    pid="${proc#/proc/}"
    [ "$pid" = "$$" ] && continue
    [ "$pid" = 1 ] && continue
    [ -O "$proc" ] || continue
    fields "$pid" || continue
    [ "${f[0]}" = Z ] && continue
    case "$valid" in *" ${f[3]} "*) continue ;; esac
    found=1
    if [ "$pass" -le 2 ]; then kill -STOP "$pid" 2>/dev/null; else kill -KILL "$pid" 2>/dev/null; fi
  done
  [ "$found" = 0 ] && exit 0
done
exit 7
"""
)

# args: FILE FIRST_BYTE(1-based) MAX_BYTES
_SH_JOB_OUTPUT: Final[str] = r"""
[ -f "$1" ] || exit 3
tail -c "+$2" "$1" | head -c "$3"
"""

# inside_workspace PATH: print PATH with every link resolved (GNU `realpath -m`, the
# same resolution the policy's path resolver uses); exit 5 if it leads out of the
# workspace. The file transfers below go to the resolved path, so a link in the
# workspace cannot carry them elsewhere in the container.
_SH_RESOLVE: Final[str] = r"""
inside_workspace() {
  local real
  real="$(realpath -m -- "$1")" || exit 5
  case "$real" in
    /workspace/?*) printf '%s\n' "$real" ;;
    *) echo "atrox: $1 resolves to $real, outside the workspace" >&2; exit 5 ;;
  esac
}
"""

# args: PATH   (contents on stdin)
_SH_PUT_FILE: Final[str] = (
    _SH_RESOLVE
    + r"""
set -eu
target="$(inside_workspace "$1")"
mkdir -p "$(dirname "$target")"
tmp="$target.atrox-tmp.$$"
trap 'rm -f "$tmp"' EXIT
cat > "$tmp"
mv -f "$tmp" "$target"
"""
)

# args: PATH MAX_BYTES_PLUS_ONE
_SH_GET_FILE: Final[str] = (
    _SH_RESOLVE
    + r"""
target="$(inside_workspace "$1")" || exit 5
[ -f "$target" ] || exit 3
head -c "$2" "$target"
"""
)

# args: PATH   (script on stdin). Private to the user, removed by the runner below.
_SH_STAGE: Final[str] = r"""
set -eu
umask 077
mkdir -p "$(dirname "$1")"
cat > "$1"
"""

# Runs a staged script: read it, delete it, then run it in this shell. Used as
# `bash -o pipefail -c RUNNER bash PATH`; `shift` drops PATH from the arguments.
_SH_RUN_STAGED: Final[str] = 'script="$(< "$1")" && rm -f -- "$1" && shift && eval "$script"'
_STAGE_DIR: Final[str] = "/tmp/.atrox-exec"
# Command lines longer than this go through a staged file. Well below Windows'
# 32 767-character limit for a whole command line, leaving room for the flags.
_INLINE_COMMAND_LIMIT: Final[int] = 16 * 1024
# Error text with which the kernel refuses a write to a read-only mount (or a rename
# over a single-file mount).
_READ_ONLY_ERRORS: Final[tuple[bytes, ...]] = (
    b"read-only file system",
    b"device or resource busy",
)
_INIT_UID: Final[str] = "65534"
"""The user of the container's init and keep-alive process (``compose.yaml``)."""


@dataclass(frozen=True, slots=True)
class DockerOptions:
    """Tunable behaviour of :class:`DockerBackend`.

    The default command timeout and the output cap are not here: they come from
    ``SandboxConfig`` (``default_timeout_s``, ``max_output_bytes``).

    Attributes:
        user: The non-root user every command runs as inside the container.
        shell: Prefix that turns a command string into an argument vector. The
            default is bash with ``pipefail``: a pipeline fails when any command in
            it fails (``pytest | tail`` reports the exit code of ``pytest``).
        kill_grace_s: Seconds between SIGTERM and SIGKILL when a command times out
            or a job is killed.
        control_timeout_s: Limit for the backend's own short ``docker exec`` calls
            (job bookkeeping, health).
        transfer_timeout_s: Limit for one ``put_file`` or ``get_file``.
        max_file_bytes: Largest file ``get_file`` returns.
        docker: The docker executable.
    """

    user: str = "atrox"
    shell: tuple[str, ...] = ("bash", "-o", "pipefail", "-c")
    kill_grace_s: float = 2.0
    control_timeout_s: float = 30.0
    transfer_timeout_s: float = 120.0
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES
    docker: str = "docker"


@dataclass(frozen=True, slots=True)
class StaleKeep:
    """When a goal's work session may keep a running container whose mounts are stale.

    A container is recreated when its configuration changed. Recreating kills what
    runs in it, so a goal's work session may keep it instead, only while all of
    these hold (#116):

    * the only difference is that more protected paths would be mounted read-only
      now (same guardrails mode, network, image, limits and compose files: the
      ``atrox.base`` label matches, and every path it mounts is still protected);
    * the job the goal is waiting for (``wait_for_job``) still runs, by the
      identity the harness recorded when it started; every other process of the
      agent is killed first;
    * the container has not been kept stale for longer than ``max_stale_s``.

    Otherwise it is recreated (whatever runs in it dies, and ``report`` says so).

    Attributes:
        waited: The job the goal waits for, if one runs.
        max_stale_s: Longest a container may be kept with stale mounts.
        first_kept: When (Unix time) the container with this id was first kept
            stale, if it was.
        remember: Records that the container with this id was first kept at a time.
        report: Told ``("kept" | "rebuilt", line)`` whenever a running container
            with stale mounts is kept, or recreated while agent processes ran.
    """

    waited: JobIdentity | None
    max_stale_s: float
    first_kept: Callable[[str], float | None]
    remember: Callable[[str, float], None]
    report: Callable[[str, str], None]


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
        protect_host_paths: bool = True,
        attach_only: bool = False,
        stale_keep: StaleKeep | None = None,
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
            protect_host_paths: Mount the workspace's host-executed files read-only
                in the container (see :mod:`atrox.sandbox.protected`). The
                application passes whether guardrails are on. A container created
                with the other setting is recreated (not while agent processes run
                in it: see :meth:`ensure_running`).
            attach_only: Only ever use a container that already runs; never create,
                start or recreate one (``ensure_running`` fails instead). For
                observers such as a goal's job checks, which must not change the
                sandbox they look at (#116).
            stale_keep: For a goal's work session: when a running container
                with stale protected-path mounts may be kept (see
                :class:`StaleKeep`). Without it such a container is recreated.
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
        self._protect: Final[bool] = protect_host_paths
        self._attach_only: Final[bool] = attach_only
        self._stale_keep: Final[StaleKeep | None] = stale_keep
        self._machine: Final[StateMachine[ContainerState]] = new_container_machine()
        self._lock: Final[asyncio.Lock] = asyncio.Lock()
        self._identities: Final[dict[JobId, JobIdentity]] = {}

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
        """Report whether the container can run commands, without starting it.

        Checks that the container exists, is running and belongs to this sandbox,
        then runs a trivial command inside it and looks at the process limit. A
        container that is up but cannot start a process, or has (almost) no process
        slot left, is reported as not healthy.
        """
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
        problem = await self._probe()
        if problem is not None:
            return HealthReport(ok=False, backend="docker", detail=f"degraded: {problem}")
        return HealthReport(
            ok=True, backend="docker", detail=f"container {name} is running ({info.image})"
        )

    async def _adopt_or_create(self) -> str:
        """Bring the container to running; return the reason for the transition.

        A running container whose configuration differs (its ``atrox.config``
        label) is recreated, which kills everything in it, unless :class:`StaleKeep`
        lets a goal's work session keep it: only new protected paths, the job the
        goal waits for still running, and not stale for too long (#116).
        """
        before = await inspect_container(
            self._container, runner=self._runner, docker=self._options.docker
        )
        if self._attach_only:
            if not before.running:
                raise SandboxError(
                    f"sandbox container {self._container} is {before.status}; it is not "
                    "started just to look at it"
                )
            return "adopted running container"
        kept: str | None = None
        if before.running and before.id is not None:
            kept = await self._keep_stale(before.id, before.config)
        # `compose_up` leaves a running container with the same configuration alone
        # (so its jobs survive), recreates one whose configuration differs (its
        # `atrox.config` label) unless told to keep it, and refuses a container
        # that belongs to something else or serves another workspace.
        after = await compose_up(
            self._config,
            runner=self._runner,
            assets=self._assets,
            protect_host_paths=self._protect,
            keep_running=kept is not None,
        )
        if not before.exists:
            return "created container"
        if before.id != after.id:
            return "recreated container (configuration changed)"
        if kept is not None:
            return f"adopted running container ({kept})"
        return "adopted running container" if before.running else "started existing container"

    async def _keep_stale(self, container_id: str, label: str | None) -> str | None:
        """Whether to keep the running container although its mounts are stale.

        Returns why it is kept (one line), or ``None`` when it is current (nothing
        to decide) or must be recreated; the :class:`StaleKeep` is told either way.
        """
        policy = self._stale_keep
        if policy is None:
            return None
        try:
            project = compose_project(
                self._config, assets=self._assets, protect_host_paths=self._protect
            )
        except SandboxError:
            return None  # compose_up raises it again, with the container untouched
        if label == project.config_digest:
            return None
        busy = await self.agent_processes()
        if not busy:
            return None  # nothing would be killed: recreate
        labels = await container_labels(
            self._container, runner=self._runner, docker=self._options.docker
        )
        why = await self._why_not_keep(policy, container_id, project, labels)
        waited = policy.waited
        if why is not None or waited is None:
            policy.report(
                "rebuilt",
                f"the sandbox container was recreated because {why}; "
                f"{len(busy)} agent process(es) in it were killed",
            )
            return None
        # Nothing but the job the goal waits for may outlive the decision.
        await self._end_processes([waited])
        now = self._clock.now().timestamp()
        first = policy.first_kept(container_id)
        if first is None:
            policy.remember(container_id, now)
            first = now
        mounted = set(labels.get(PROTECTED_LABEL, "").split())
        missing = sorted(
            path.relative
            for path in project.protected
            if path.read_only and path.relative not in mounted
        )
        line = (
            f"configuration changed: {', '.join(missing) or 'protected paths'} not yet "
            f"mounted read-only; kept while {waited.job_id}, which the goal waits for, "
            f"runs (stale for {now - first:.0f}s of at most {policy.max_stale_s:.0f}s)"
        )
        policy.report("kept", line)
        return line

    async def _why_not_keep(
        self,
        policy: StaleKeep,
        container_id: str,
        project: ComposeProject,
        labels: Mapping[str, str],
    ) -> str | None:
        """Why the stale container cannot be kept, or ``None`` if it can."""
        if labels.get(BASE_LABEL) != project.base_digest:
            return (
                "its configuration changed beyond new protected paths (guardrails mode, "
                "network, image, limits or compose files)"
            )
        protected = {path.relative for path in project.protected if path.read_only}
        if not set(labels.get(PROTECTED_LABEL, "").split()) <= protected:
            return "a path it mounts read-only is no longer protected or there"
        waited = policy.waited
        if waited is None or not waited.known:
            return "no background job the goal waits for runs in it"
        if not await self._leader_alive(waited):
            return f"{waited.job_id}, which the goal waited for, no longer runs"
        first = policy.first_kept(container_id)
        if first is not None and self._clock.now().timestamp() - first > policy.max_stale_s:
            return f"it had been kept stale for more than {policy.max_stale_s:.0f}s"
        return None

    async def _leader_alive(self, identity: JobIdentity) -> bool:
        """``job_alive`` without bringing the container up (it runs; the caller holds the lock)."""
        result = await self._script(_SH_JOB_ALIVE, str(identity.session), str(identity.started))
        return result.exit_code == 0 and result.stdout.strip() == b"alive"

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
        exec_id = self._new_id()
        marker = f"{EXEC_ID_VAR}={exec_id}"
        grace = self._options.kill_grace_s
        prefix = self._exec_prefix(workspace_path(cwd), check_env(env), marker, stdin is not None)
        await self.ensure_running()
        argv = [
            *prefix,
            "timeout",
            "--signal=TERM",
            f"--kill-after={grace:.3f}",
            f"{limit:.3f}",
            *await self._runnable(cmd, exec_id),
        ]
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
        timed_out = result.timed_out or (
            result.exit_code in _KILLED_EXIT_CODES and result.duration_s >= limit
        )
        if timed_out:
            await self._sweep(marker)
        else:
            await self._confirm(result)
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

    async def _runnable(self, cmd: Command, exec_id: str) -> list[str]:
        """Return the argument vector for ``cmd``, staging a long one in a file first.

        A staged script runs through the configured shell like a short one; an
        argument vector is quoted into an equivalent script first.
        """
        argv = self._command_argv(cmd)
        if sum(len(arg) + 1 for arg in argv) <= _INLINE_COMMAND_LIMIT:
            return argv
        script = cmd if isinstance(cmd, str) else shlex.join(cmd)
        path = f"{_STAGE_DIR}/{exec_id}.sh"
        result = await self._control(_SH_STAGE, path, stdin=script.encode("utf-8"))
        if result.exit_code != 0:
            raise SandboxError(_script_failure("staging a long command", result))
        return [*self._options.shell, _SH_RUN_STAGED, "bash", path]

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
        for name, value in env.items():
            argv += ["--env", f"{name}={value}"]
        if marker is not None:
            # Last, so nothing given by the caller can replace it.
            argv += ["--env", marker]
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
        return await self._script(
            script,
            *args,
            stdin=stdin,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
            prefix=prefix,
        )

    async def _script(
        self,
        script: str,
        *args: str,
        stdin: bytes | None = None,
        timeout_s: float | None = None,
        max_output_bytes: int | None = None,
        prefix: list[str] | None = None,
    ) -> ProcessResult:
        """:meth:`_control` in a container known to run (no ``ensure_running``)."""
        head = (
            prefix if prefix is not None else self._exec_prefix(None, {}, None, stdin is not None)
        )
        result = await self._runner.run(
            [*head, "bash", "-c", script, "atrox", *args],
            timeout_s=timeout_s if timeout_s is not None else self._options.control_timeout_s,
            stdin=stdin,
            max_output_bytes=(
                max_output_bytes if max_output_bytes is not None else self._config.max_output_bytes
            ),
        )
        if result.timed_out:
            raise SandboxError("the sandbox did not answer in time")
        if result.exit_code not in _SCRIPT_EXIT_CODES:
            # The scripts only ever exit with those codes; anything else means the
            # script could not run properly (no container, no process slot left).
            await self._confirm(result, always=True)
        return result

    # --- failure handling ------------------------------------------------------------

    async def _sweep(self, marker: str) -> None:
        """Kill every process in the container that carries ``marker``.

        If that cannot be done from inside (the container cannot start even one
        process, or processes survive), the container itself is killed: nothing a
        timed-out or cancelled command started may keep running.
        """
        argv = [*self._exec_prefix(None, {}, None, False), "bash", "-c", _SH_SWEEP, "atrox", marker]
        try:
            result = await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        except SandboxError as exc:
            await self._kill_container(f"could not clean up after a command: {exc}")
            return
        if result.exit_code != 0 or result.timed_out:
            await self._kill_container(
                "could not clean up after a command: " + _script_failure("the sweep", result)
            )

    async def _confirm(self, result: ProcessResult, *, always: bool = False) -> None:
        """Decide whether a failed ``docker exec`` is the command's failure or ours.

        Docker reports "could not run this" through the same exit code and stderr as
        the command itself, and a command can print anything, so the result alone
        proves nothing. When it *looks* like a docker or wrapper failure, the
        container is checked out of band (``docker inspect`` and a health probe):

        * container not running: state ``FAILED``, raise;
        * container cannot start processes: kill it (the next call restarts it),
          state ``FAILED``, raise;
        * container healthy: return; the result stands as the command's own.

        Raises:
            SandboxError: If the sandbox, not the command, failed.
        """
        if not (always or _looks_like_docker_failure(result)):
            return
        info = await inspect_container(
            self._container, runner=self._runner, docker=self._options.docker
        )
        if not info.running:
            reason = f"container {self._container} is {info.status}"
            self._fail(reason)
            raise SandboxError(f"sandbox container is not available: {reason}")
        problem = await self._probe()
        if problem is not None:
            await self._kill_container(problem)
            raise SandboxError(
                f"the sandbox could not run commands ({problem}); the container was "
                "stopped and will be restarted by the next command. Background jobs "
                "and files in /tmp are lost."
            )

    async def _probe(self) -> str | None:
        """Run a trivial command in the container; return what is wrong, or ``None``."""
        argv = [*self._exec_prefix(None, {}, None, False), "bash", "-c", _SH_PROBE]
        try:
            result = await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        except SandboxError as exc:
            return str(exc)
        if result.timed_out:
            return "the container does not answer"
        if result.exit_code != 0:
            return _script_failure("a trivial command", result)
        fields = result.stdout.split()
        if len(fields) == _PROBE_FIELDS and fields[0].isdigit() and fields[1].isdigit():
            used, limit = int(fields[0]), int(fields[1])
            if limit > 0 and used >= limit * _PIDS_EXHAUSTED_RATIO:
                return f"process limit exhausted ({used} of {limit})"
        return None

    async def _kill_container(self, reason: str) -> None:
        """Kill the container from the host; needs no process inside it."""
        argv = [self._options.docker, "kill", self._container]
        with suppress(SandboxError):
            await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        self._fail(reason)

    def _fail(self, reason: str) -> None:
        if self._is_running():
            self._machine.transition(ContainerState.FAILED, reason=reason[:_STDERR_TAIL])

    # --- what is left running ----------------------------------------------------------

    async def agent_processes(self) -> tuple[str, ...]:
        """The processes in the container that are not its init, seen from the host.

        Read with ``docker top`` (the host's view of the container's processes),
        never from files in the workspace, which the agent can write. Every
        process whose user is not the init's (uid 65534) counts, whatever it
        calls itself. A container that does not exist or is stopped has none.

        Raises:
            SandboxError: If Docker does not answer.
        """
        argv = [self._options.docker, "top", self._container, "-o", "pid,uid,args"]
        result = await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        if result.timed_out:
            raise SandboxError("docker top did not answer in time")
        if result.exit_code != 0:
            text = result.stderr.decode("utf-8", "replace").lower()
            if "no such container" in text or "not running" in text:
                return ()
            raise SandboxError(_script_failure("listing the container's processes", result))
        processes: list[str] = []
        for line in result.stdout.decode("utf-8", "replace").splitlines()[1:]:
            fields = line.split(None, 2)
            if len(fields) >= 2 and fields[1] != _INIT_UID:  # noqa: PLR2004 - pid, uid
                processes.append(line.strip())
        return tuple(processes)

    async def end_agent_processes(self, *, spare: Collection[JobIdentity] = ()) -> tuple[str, ...]:
        """Kill every process of the agent's user in the container; return what survived.

        For the end of a session with guardrails on: nothing the agent started may
        go on writing the workspace once the session that watched it has ended.
        The container itself keeps running. What is still alive afterwards (seen
        from the host) is returned; empty means the session ended cleanly.

        Args:
            spare: Background jobs that may survive (a goal's own jobs, recorded by
                the harness as they started, never read from the workspace): the
                processes in the session of such a job, while its leader still runs
                with the recorded start time, are left alone. Nothing a process can
                set for itself (its environment, the job's files) spares it. Every
                other process of the agent's user is killed. Spared processes are
                among those returned while they run.

        Raises:
            SandboxError: If Docker does not answer.
        """
        if not await self.agent_processes():
            return ()
        if any(identity.known for identity in spare):
            await self.ensure_running()  # the sparing script runs in the container
        return await self._end_processes(spare)

    async def _end_processes(self, spare: Collection[JobIdentity]) -> tuple[str, ...]:
        """:meth:`end_agent_processes` in a container known to run."""
        pairs = [f"{identity.session}:{identity.started}" for identity in spare if identity.known]
        if pairs:
            with suppress(SandboxError):
                await self._script(_SH_END_SPARING, *sorted(pairs))
            return await self.agent_processes()
        argv = [*self._exec_prefix(None, {}, None, False), "kill", "-KILL", "-1"]
        with suppress(SandboxError):
            await self._runner.run(argv, timeout_s=self._options.control_timeout_s)
        return await self.agent_processes()

    async def job_alive(self, identity: JobIdentity) -> bool:
        """Whether the job's leader still runs (the identity recorded at its start).

        Read from the kernel's view of the processes, not the job's files: a job
        whose ``exit_code`` was written, or whose directory was removed, by
        someone else is still found while it runs, and nothing else can pass for
        it. An identity that is not known counts as not running.

        Raises:
            SandboxError: If the container cannot be reached.
        """
        if not identity.known:
            return False
        result = await self._control(_SH_JOB_ALIVE, str(identity.session), str(identity.started))
        if result.exit_code != 0:
            raise SandboxError(_script_failure("looking for the job's leader", result))
        return result.stdout.strip() == b"alive"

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
        words = result.stdout.split()
        if result.exit_code != 0 or not words or not words[0].isdigit():
            raise SandboxError(_script_failure("starting the job", result))
        session, started = [*words, b"-", b"-"][1:3]
        self._identities[job_id] = JobIdentity(
            job_id,
            int(session) if session.isdigit() else None,
            int(started) if started.isdigit() else None,
        )
        return job_id

    def job_identity(self, job_id: JobId) -> JobIdentity | None:
        """The identity of a job this backend started (see :class:`JobIdentity`).

        Kept only in this object, from the start script's own view of the process
        it started; ``None`` for a job another backend started.
        """
        return self._identities.get(job_id)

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
        if result.exit_code == _EXIT_SURVIVORS:
            reason = f"could not kill all processes of job {job_id}"
            await self._kill_container(reason)
            raise SandboxError(f"{reason}; the container was stopped")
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
        """Write a file in the workspace (temporary name, then rename).

        The path is resolved inside the container first and refused if a link leads
        it out of the workspace. A host-executed file (see
        :mod:`atrox.sandbox.protected`) is read-only in the container while
        ``protect_host_paths`` is on; it is written from the host instead, never
        through a link. The file tools reach this only after the policy engine
        allowed the write, which for such a file means a person approved it.
        """
        target = _file_path(path)
        relative = PurePosixPath(target.relative_to(WORKSPACE_ROOT))
        if self._protect and is_protected(relative):
            workspace = host_workspace(self._config)
            await asyncio.to_thread(write_host_file, workspace, relative, data)
            return
        result = await self._control(
            _SH_PUT_FILE, str(target), stdin=data, timeout_s=self._options.transfer_timeout_s
        )
        if result.exit_code not in {0, _EXIT_OUTSIDE} and any(
            error in result.stderr.lower() for error in _READ_ONLY_ERRORS
        ):
            raise SandboxError(
                f"{target} is read-only in the sandbox: it lies in a file the host runs, "
                "which is mounted read-only while guardrails are on"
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
            # Includes a link that leads out of the workspace (exit 5).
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


def _looks_like_docker_failure(result: ProcessResult) -> bool:
    """Return whether a result might be docker's or the wrapper's failure."""
    if result.exit_code == 0 or result.timed_out:
        return False
    if result.exit_code in _WRAPPER_EXIT_CODES:
        return True
    # The docker CLI prints runtime errors on stdout or stderr, depending on the kind.
    return any(
        stream.lstrip().lower().startswith(_DOCKER_ERROR_PREFIXES)
        for stream in (result.stderr, result.stdout)
    )


def _script_failure(what: str, result: ProcessResult) -> str:
    detail = result.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
    return f"{what} failed (exit {result.exit_code}): {detail or 'no error output'}"


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
