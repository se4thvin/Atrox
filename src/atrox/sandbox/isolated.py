"""A one-off container for a goal's verifier: fresh, from the image, nothing of the agent's.

The agent's sandbox container is long-lived: its ``~/.local`` is a persistent
volume the agent can write (and ``~/.local/bin`` is first on the image's
``PATH``), and processes it started in the background keep running. A verifier run
inside it could be fooled by a shim (``~/.local/bin/bash``, ``python3``, a
``usercustomize.py``) or by a watcher rewriting the script between install and
run. So the verifier runs in a container of its own (:func:`run_isolated`):

* created from the **same image** with ``docker run --rm``, named
  ``atrox-verify-<id>`` and removed afterwards (also after a timeout or a
  cancellation, with ``docker rm -f``);
* the **workspace** bind-mounted at ``/workspace`` (it is what is being verified);
  the approved script is **not a file** anywhere: its bytes go in through the
  container's standard input, ``bash`` reads all of them into memory, switches
  its standard input to ``/dev/null`` and only then runs them (``eval``). So no
  host path under the ATROX home is mounted (Docker Desktop for Windows answers
  ``Input/output error`` to a non-root process reading a bind mount whose host
  path is more than about 16 folders deep; issue #92), and nothing the script
  starts can rewrite the part of it bash has not run yet (bash reads a script
  *file* a piece at a time, and a file the verifier's uid could write would be
  open to that);
* **no** ``~/.local`` volume: ``HOME`` is an empty tmpfs, ``/tmp`` is a fresh tmpfs,
  the root file system is read-only;
* a **clean environment**: ``/usr/bin/env -i`` sets only a minimal ``PATH`` of
  image directories, ``HOME``, ``LANG``, ``PYTHONNOUSERSITE=1`` and
  ``PYTHONDONTWRITEBYTECODE=1`` (plus the caller's few variables), and the script
  runs in ``/bin/bash``, by absolute path, with ``$0`` set to ``verify.sh`` and
  standard input at ``/dev/null`` (a script that reads it gets end of file);
* **no network** unless the caller allows it (``--network none``); allowed in
  allowlist mode, it joins the sandbox's internal network and goes through the
  egress proxy like the agent does;
* Python reads no bytecode from the workspace: ``PYTHONDONTWRITEBYTECODE=1`` and
  ``PYTHONPYCACHEPREFIX`` pointing into the container's own ``/tmp``, so a forged
  ``__pycache__/*.pyc`` beside a test is never loaded;
* the same hardening as the sandbox (all capabilities dropped,
  ``no-new-privileges``, process, memory and CPU limits), as uid 1000;
* the image given by its **ID** (the caller resolves the tag), so a tag moved
  meanwhile cannot change what runs;
* labelled with the workspace, so a container a crash left behind is found and
  removed before the next run (:func:`remove_leftovers`).

What it still trusts: the image, and the workspace contents the script reads. The
caller stops the agent's container before (so no agent process runs while the
verifier does).

**Infrastructure or verdict.** A small ``/bin/sh`` wrapper runs first: it checks
that ``/workspace`` can be read, writes :data:`READY_MARK` as the first line of
standard error and only then starts ``timeout`` and ``bash``. Whatever goes wrong
before that line (Docker cannot start the container, a mount answers
``Input/output error``, the workspace cannot be read), and a ``docker run`` that
does not end on its own (``timeout`` is PID 1 and ends the script long before), is
an infrastructure problem (:func:`run_isolated` raises ``SandboxError``), never a
verdict on the work. Once the line is there, the exit status is the script's,
whatever it is (125, 126 and 127 included).
"""

import contextlib
import math
import secrets
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Final

from atrox.core import SandboxError
from atrox.sandbox.backend import ExecResult
from atrox.sandbox.process import ProcessRunner

__all__ = [
    "CLEAN_PATH",
    "INFRA_MARK",
    "READY_MARK",
    "RUN_FROM_MEMORY",
    "SCRIPT_NAME",
    "VERIFY_CONTAINER_PREFIX",
    "IsolatedRun",
    "argv_environment",
    "image_id",
    "isolated_argv",
    "remove_leftovers",
    "run_isolated",
]

VERIFY_CONTAINER_PREFIX: Final[str] = "atrox-verify-"
SCRIPT_NAME: Final[str] = "verify.sh"
"""The script's ``$0`` (it is no file: see :data:`RUN_FROM_MEMORY`)."""
RUN_FROM_MEMORY: Final[str] = (
    'IFS= read -r -d "" __atrox_script; exec </dev/null; '
    'eval "unset __atrox_script\n$__atrox_script"'
)
"""What ``bash -c`` runs: read all of stdin (the script), detach stdin, run it."""
READY_MARK: Final[str] = "atrox-verify: ready"
"""The wrapper's first line of standard error once the container works (then it runs)."""
INFRA_MARK: Final[str] = "atrox-verify: cannot run: "
"""Starts the wrapper's first line of standard error when the script cannot run at all."""
CLEAN_PATH: Final[str] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
"""The only ``PATH`` the verifier gets: directories of the image, none the agent writes."""

_WORKSPACE: Final[str] = "/workspace"
_HOME: Final[str] = "/home/atrox"
_USER: Final[str] = "1000:1000"
_START_GRACE_S: Final[float] = 120.0
_REMOVE_TIMEOUT_S: Final[float] = 60.0
_KILL_AFTER_S: Final[int] = 10
_TIMED_OUT: Final[int] = 124
_WRAPPER: Final[str] = (
    f'w=$(/bin/ls -d {_WORKSPACE}/. 2>&1) || {{ printf "%s%s\\n" "{INFRA_MARK}" '
    '"the workspace cannot be read in the verifier container (check its permissions: '
    "uid 1000 must be able to read it; on Docker Desktop also its depth: a folder more "
    'than about 16 folders below the drive cannot be shared): $w" >&2; exit 125; }; '
    f'printf "%s\\n" "{READY_MARK}" >&2; '
    'exec "$@"'
)
"""Checks the workspace mount, marks the start, runs the rest (stdin is the script)."""
_BASE_ENV: Final[Mapping[str, str]] = MappingProxyType(
    {
        "PATH": CLEAN_PATH,
        "HOME": _HOME,
        "LANG": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        # Bytecode is looked up (and written) only under this prefix, never in a
        # `__pycache__` of the workspace.
        "PYTHONPYCACHEPREFIX": "/tmp/atrox-pycache",
    }
)
_LABEL: Final[str] = "atrox.verifier"


@dataclass(frozen=True, slots=True)
class IsolatedRun:
    """One verifier run in a fresh container.

    Attributes:
        image: The sandbox image.
        workspace: The workspace on the host (mounted at ``/workspace``).
        script: The approved script's bytes (sent through standard input).
        timeout_s: How long the script may run.
        network: Whether the container gets a network (default: none).
        env: Extra environment variables for the script.
        pids_limit: Most processes.
        memory_limit: Most memory (Docker size, e.g. ``8g``).
        cpus: Most CPU cores, if limited.
        tmp_size: Size of the ``/tmp`` tmpfs.
        workspace_id: Labels the container, for :func:`remove_leftovers`.
        network_name: With ``network``: the Docker network to join (the sandbox's
            internal one in allowlist mode); ``None`` is the default bridge.
        proxy: With ``network``: the HTTP proxy to set (allowlist mode).
        name: The container name (``atrox-verify-<random>`` by default).
    """

    image: str
    workspace: Path
    script: bytes
    timeout_s: float
    network: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    pids_limit: int = 1024
    memory_limit: str = "8g"
    cpus: float | None = None
    tmp_size: str = "2g"
    workspace_id: str = ""
    network_name: str | None = None
    proxy: str | None = None
    name: str = field(default_factory=lambda: VERIFY_CONTAINER_PREFIX + secrets.token_hex(6))


def isolated_argv(run: IsolatedRun, *, docker: str = "docker") -> list[str]:
    """Return the ``docker run`` command line of ``run`` (see the module docstring)."""
    argv = [
        docker,
        "run",
        "--rm",
        # Standard input carries the script (bash reads it into memory).
        "--interactive",
        "--name",
        run.name,
        "--label",
        f"{_LABEL}={run.workspace_id or 'unknown'}",
        "--network",
        (run.network_name or "bridge") if run.network else "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        str(run.pids_limit),
        "--memory",
        run.memory_limit,
        "--memory-swap",
        run.memory_limit,
        "--user",
        _USER,
        "--tmpfs",
        f"/tmp:rw,exec,nosuid,nodev,mode=1777,size={run.tmp_size}",
        "--tmpfs",
        f"{_HOME}:rw,exec,nosuid,nodev,uid=1000,gid=1000,mode=0700,size={run.tmp_size}",
        "--mount",
        f"type=bind,source={run.workspace},target={_WORKSPACE}",
        "--workdir",
        _WORKSPACE,
        "--entrypoint",
        "/usr/bin/env",
    ]
    if run.cpus is not None:
        argv[2:2] = ["--cpus", f"{run.cpus:g}"]
    environment = {**_BASE_ENV, **{k: v for k, v in run.env.items() if k not in _BASE_ENV}}
    if run.network and run.proxy:
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            environment[key] = run.proxy
        environment["NO_PROXY"] = environment["no_proxy"] = "localhost,127.0.0.1"
    return [
        *argv,
        run.image,
        "-i",
        *(f"{key}={value}" for key, value in sorted(environment.items())),
        # The wrapper (module docstring) checks the container, then runs:
        "/bin/sh",
        "-c",
        _WRAPPER,
        "atrox-verify",
        # coreutils `timeout` of the image ends the script (and what it started)
        # inside the container; exit status 124 means it ran out of time.
        "/usr/bin/timeout",
        f"--kill-after={_KILL_AFTER_S}",
        str(max(1, math.ceil(run.timeout_s))),
        "/bin/bash",
        "-c",
        RUN_FROM_MEMORY,
        SCRIPT_NAME,
    ]


async def run_isolated(
    run: IsolatedRun,
    runner: ProcessRunner,
    *,
    docker: str = "docker",
    max_output_bytes: int = 4 * 1024 * 1024,
) -> ExecResult:
    """Run the verifier container and return its result; it is removed afterwards.

    Raises:
        SandboxError: If the script never ran (Docker could not start the
            container, a mount failed, the workspace cannot be read, the
            ``docker`` program is missing, the script holds a NUL byte, which
            bash cannot carry in memory) or ``docker run`` did not end on its own:
            an infrastructure problem, not a verdict (module docstring).
    """
    if b"\0" in run.script:
        raise SandboxError("verify.sh contains a NUL byte; bash cannot run it")
    try:
        result = await runner.run(
            isolated_argv(run, docker=docker),
            stdin=run.script,
            timeout_s=run.timeout_s + _START_GRACE_S,
            max_output_bytes=max_output_bytes,
        )
    finally:
        # --rm removes it on a normal exit; a timeout or a cancellation leaves it.
        await _remove(run.name, runner, docker)
    if result.timed_out:
        # The script's own limit (`timeout` in the container) ends it well before.
        raise SandboxError(
            f"the verifier container did not end within {run.timeout_s + _START_GRACE_S:g}s "
            f"although the script's limit is {run.timeout_s:g}s: Docker did not respond"
        )
    first, newline, rest = result.stderr.partition(b"\n")
    head = first.decode("utf-8", "replace").strip()
    if head != READY_MARK:
        if head.startswith(INFRA_MARK):
            raise SandboxError(head.removeprefix(INFRA_MARK))
        detail = result.stderr.decode("utf-8", "replace").strip()[-500:]
        raise SandboxError(
            "the verifier container could not be started "
            f"(exit {result.exit_code}): {detail or 'no output'}"
        )
    return ExecResult(
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=rest if newline else b"",
        duration_s=result.duration_s,
        timed_out=result.exit_code == _TIMED_OUT,
        truncated=result.truncated,
    )


async def remove_leftovers(
    workspace_id: str, runner: ProcessRunner, *, docker: str = "docker"
) -> tuple[str, ...]:
    """Remove verifier containers of this workspace that a crash left behind.

    Returns:
        The ids removed.
    """
    try:
        listed = await runner.run(
            [docker, "ps", "-aq", "--filter", f"label={_LABEL}={workspace_id}"],
            timeout_s=_REMOVE_TIMEOUT_S,
        )
    except SandboxError:
        return ()
    ids = tuple(line for line in listed.stdout.decode("utf-8", "replace").split() if line)
    for container in ids:
        await _remove(container, runner, docker)
    return ids


async def image_id(image: str, runner: ProcessRunner, *, docker: str = "docker") -> str:
    """Return the ID of ``image`` (what the verifier then runs, whatever the tag does).

    Raises:
        SandboxError: If the image does not exist.
    """
    result = await runner.run(
        [docker, "image", "inspect", "--format", "{{.Id}}", image], timeout_s=_REMOVE_TIMEOUT_S
    )
    found = result.stdout.decode("utf-8", "replace").strip()
    if result.exit_code != 0 or result.timed_out or not found:
        raise SandboxError(f"the sandbox image {image} does not exist (`atrox sandbox up`)")
    return found.splitlines()[0]


async def _remove(name: str, runner: ProcessRunner, docker: str) -> None:
    # Nothing to remove, or Docker is gone (then the --rm container is gone too).
    with contextlib.suppress(SandboxError):
        await runner.run([docker, "rm", "-f", name], timeout_s=_REMOVE_TIMEOUT_S)


def argv_environment(argv: Sequence[str]) -> dict[str, str]:
    """The environment a :func:`isolated_argv` command line gives the script (for tests)."""
    start = argv.index("-i") + 1
    end = argv.index("/bin/sh", start)
    return dict(item.split("=", 1) for item in argv[start:end])
