"""Helpers shared by the backends: argument checks, job waiting, stream bridging."""

import asyncio
import math
import posixpath
import re
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import suppress
from pathlib import PurePosixPath
from typing import Final

from atrox.core.clock import Clock
from atrox.core.errors import SandboxError
from atrox.sandbox.backend import (
    WORKSPACE_ROOT,
    Command,
    ExecEvent,
    ExecResult,
    JobId,
    JobStatus,
    OutputChunk,
)

JOBS_SUBDIR: Final[str] = ".agent/jobs"
"""Where job directories live, relative to the workspace root."""

MAX_TIMEOUT_S: Final[float] = 86_400.0
"""Longest timeout a single foreground command may ask for (one day)."""

DEFAULT_MAX_OUTPUT_BYTES: Final[int] = 8 * 1024 * 1024
"""Most bytes of each output stream a backend keeps in memory per command."""

DEFAULT_MAX_FILE_BYTES: Final[int] = 64 * 1024 * 1024
"""Largest file ``get_file`` returns."""

JOB_POLL_INITIAL_S: Final[float] = 0.2
JOB_POLL_MAX_S: Final[float] = 2.0

_JOB_ID: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_ENV_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_STREAM_QUEUE_SIZE: Final[int] = 64

EXEC_ID_VAR: Final[str] = "ATROX_EXEC_ID"
JOB_ID_VAR: Final[str] = "ATROX_JOB_ID"
RESERVED_ENV: Final[frozenset[str]] = frozenset({EXEC_ID_VAR, JOB_ID_VAR})
"""Variables the backends use to find a command's processes again; a caller may not
set them."""

ChunkSink = Callable[[OutputChunk], Awaitable[None]]
"""Receives each output chunk as it is read; awaiting it applies backpressure."""


def workspace_path(path: str | None) -> PurePosixPath:
    """Return ``path`` as a normalised absolute path under the workspace root.

    Relative paths are taken from the root; ``None`` or an empty string is the root.
    The check is lexical only (``..`` is resolved textually). It does **not** follow
    symbolic links: a link inside the workspace that points elsewhere in the sandbox
    is followed by the Docker backend (as the sandbox user, inside the container).
    Code that must know where a write really lands cannot rely on this check.

    Raises:
        SandboxError: If the path leaves the workspace or contains a NUL byte.
    """
    if not path:
        return WORKSPACE_ROOT
    if "\x00" in path:
        raise SandboxError("path contains a NUL byte")
    normalised = PurePosixPath(posixpath.normpath(posixpath.join(str(WORKSPACE_ROOT), path)))
    if normalised != WORKSPACE_ROOT and WORKSPACE_ROOT not in normalised.parents:
        raise SandboxError(f"path is outside the workspace: {path!r}")
    return normalised


def check_job_id(job_id: str) -> JobId:
    """Return ``job_id`` if it is a valid id (it becomes a directory name).

    Raises:
        SandboxError: If it is not 1-64 letters, digits, ``_`` or ``-``.
    """
    if not _JOB_ID.fullmatch(job_id):
        raise SandboxError(f"invalid job id: {job_id!r}")
    return JobId(job_id)


def check_env(env: Mapping[str, str] | None) -> dict[str, str]:
    """Return a copy of ``env`` after checking the variable names and values.

    Raises:
        SandboxError: If a name is not a shell identifier, is reserved for the
            backend, or a value has a NUL byte.
    """
    checked: dict[str, str] = {}
    for name, value in (env or {}).items():
        if not _ENV_NAME.fullmatch(name):
            raise SandboxError(f"invalid environment variable name: {name!r}")
        if name in RESERVED_ENV:
            raise SandboxError(f"environment variable {name} is reserved for the sandbox")
        if "\x00" in value:
            raise SandboxError(f"environment variable {name} contains a NUL byte")
        checked[name] = value
    return checked


def check_timeout(timeout_s: float | None, default_s: float) -> float:
    """Return the timeout to use: ``timeout_s``, or ``default_s`` when it is ``None``.

    Raises:
        SandboxError: If the value is not a finite number in ``(0, MAX_TIMEOUT_S]``.
    """
    value = default_s if timeout_s is None else timeout_s
    if not math.isfinite(value) or value <= 0 or value > MAX_TIMEOUT_S:
        raise SandboxError(f"timeout must be between 0 and {MAX_TIMEOUT_S:.0f} s, got {value!r}")
    return float(value)


def check_command(cmd: Command) -> None:
    """Refuse an empty command or one with NUL bytes.

    Raises:
        SandboxError: If the command cannot be run.
    """
    parts = [cmd] if isinstance(cmd, str) else list(cmd)
    if not parts or not parts[0]:
        raise SandboxError("command is empty")
    if any("\x00" in part for part in parts):
        raise SandboxError("command contains a NUL byte")


async def wait_for_job(
    status: Callable[[JobId], Awaitable[JobStatus]],
    job_id: JobId,
    timeout_s: float,
    clock: Clock,
) -> JobStatus:
    """Poll ``status`` until the job is done or ``timeout_s`` has passed.

    Polls start ``JOB_POLL_INITIAL_S`` apart and back off to ``JOB_POLL_MAX_S``.

    Raises:
        SandboxError: If ``timeout_s`` is negative or not finite.
    """
    if not math.isfinite(timeout_s) or timeout_s < 0:
        raise SandboxError(f"timeout must be a finite number >= 0, got {timeout_s!r}")
    deadline = clock.monotonic() + timeout_s
    interval = JOB_POLL_INITIAL_S
    while True:
        current = await status(job_id)
        remaining = deadline - clock.monotonic()
        if current.done or remaining <= 0:
            return current
        await clock.sleep(min(interval, remaining))
        interval = min(interval * 2, JOB_POLL_MAX_S)


async def stream_events(
    execute: Callable[[ChunkSink], Awaitable[ExecResult]],
) -> AsyncGenerator[ExecEvent, None]:
    """Turn a callback-style execution into an iterator of chunks plus a result.

    ``execute`` runs the command and awaits the given sink for every chunk. It runs
    as a task; if the iterator is closed early or the consumer is cancelled, the task
    is cancelled and awaited, so the command is killed before this returns.
    """
    queue: asyncio.Queue[OutputChunk] = asyncio.Queue(maxsize=_STREAM_QUEUE_SIZE)
    task = asyncio.ensure_future(execute(queue.put))
    getter: asyncio.Future[OutputChunk] | None = None
    try:
        while True:
            getter = asyncio.ensure_future(queue.get())
            done, _ = await asyncio.wait({getter, task}, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                break
            yield getter.result()
        while not queue.empty():
            yield queue.get_nowait()
        yield task.result()
    finally:
        if getter is not None:
            getter.cancel()
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, SandboxError):
            await task
