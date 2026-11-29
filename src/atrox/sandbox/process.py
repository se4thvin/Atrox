"""Running host processes: the one place in ATROX that spawns subprocesses.

Backends never call ``asyncio.create_subprocess_exec`` themselves; they go through a
:class:`ProcessRunner`. The real one is :class:`AsyncioProcessRunner`; tests pass a
fake that records the argument vectors and returns scripted results, so the Docker
backend can be tested without Docker.

The contract every runner must keep: ``run`` never leaves its process running. If
the process is still alive at the deadline, or when the calling task is cancelled, it
is killed together with its children before ``run`` returns or raises.
"""

import asyncio
import os
import signal
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

from atrox.core.clock import Clock, SystemClock
from atrox.core.errors import SandboxError
from atrox.sandbox._common import DEFAULT_MAX_OUTPUT_BYTES, ChunkSink
from atrox.sandbox.backend import OutputChunk

__all__ = ["AsyncioProcessRunner", "ProcessResult", "ProcessRunner"]

_READ_SIZE: Final[int] = 65_536
# How long to keep reading output after the process itself has exited.
_DRAIN_GRACE_S: Final[float] = 1.0
_EXIT_POLL_S: Final[float] = 0.1


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """The outcome of one host process.

    Attributes:
        exit_code: Exit status; meaningless (``-1``) when ``timed_out`` is true.
        stdout: Captured standard output, at most the requested limit.
        stderr: Captured standard error, at most the requested limit.
        duration_s: Wall-clock seconds from spawn to exit (or kill).
        timed_out: True if the runner killed the process at its deadline.
        truncated: True if output beyond the limit was read and dropped.
    """

    exit_code: int
    stdout: bytes = b""
    stderr: bytes = b""
    duration_s: float = 0.0
    timed_out: bool = False
    truncated: bool = False


class ProcessRunner(Protocol):
    """Runs one process on the host to completion."""

    async def run(  # noqa: PLR0913 - one call describes one process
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
        """Run ``argv`` and return its result.

        Args:
            argv: Program and arguments; no shell is involved.
            timeout_s: Seconds after which the process tree is killed.
            stdin: Bytes for standard input; ``None`` connects it to the null device.
            env: The complete environment; ``None`` inherits the harness's.
            cwd: Working directory on the host; ``None`` inherits.
            max_output_bytes: Cap on the bytes kept per stream.
            on_chunk: Awaited with every chunk of output as it arrives.

        Raises:
            SandboxError: If the program could not be started.
        """
        ...


class _Capture:
    """Accumulates one output stream up to a byte limit."""

    def __init__(self, limit: int) -> None:
        self._limit: Final[int] = limit
        self._parts: list[bytes] = []
        self._size = 0
        self.truncated = False

    def add(self, data: bytes) -> None:
        room = self._limit - self._size
        if len(data) > room:
            self.truncated = True
            data = data[: max(room, 0)]
        if data:
            self._parts.append(data)
            self._size += len(data)

    def value(self) -> bytes:
        return b"".join(self._parts)


class AsyncioProcessRunner:
    """The real :class:`ProcessRunner`, built on asyncio subprocesses.

    Each process is started in its own session (POSIX) so the whole tree can be
    killed as a group; on Windows the tree is killed with ``taskkill /T``.
    """

    def __init__(self, clock: Clock | None = None) -> None:
        """Create a runner.

        Args:
            clock: Time source for durations; defaults to the system clock.
        """
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()

    async def run(  # noqa: PLR0913 - see ProcessRunner.run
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
        """Run ``argv``; see :meth:`ProcessRunner.run`."""
        started = self._clock.monotonic()
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=None if env is None else dict(env),
                cwd=cwd,
                **_spawn_options(),
            )
        except (OSError, ValueError) as exc:
            raise SandboxError(f"cannot start {argv[0]!r}: {exc}") from exc

        out, err = _Capture(max_output_bytes), _Capture(max_output_bytes)

        async def transfer() -> None:
            await asyncio.gather(
                _feed(process, stdin),
                _pump(process.stdout, "stdout", out, on_chunk),
                _pump(process.stderr, "stderr", err, on_chunk),
            )

        io = asyncio.ensure_future(transfer())
        expired = False
        try:
            async with asyncio.timeout(timeout_s) as deadline:
                await _exited(process)
        except TimeoutError:
            if not deadline.expired():
                raise
            expired = True
        finally:
            # Reached on success, timeout and cancellation alike: a process that is
            # still running here is killed together with everything it started.
            if process.returncode is None:
                await asyncio.shield(_kill_tree(process))
            await asyncio.shield(_finish_io(io, process))
        if not io.cancelled() and (failure := io.exception()) is not None:
            raise failure
        return ProcessResult(
            exit_code=-1 if expired or process.returncode is None else process.returncode,
            stdout=out.value(),
            stderr=err.value(),
            duration_s=self._clock.monotonic() - started,
            timed_out=expired,
            truncated=out.truncated or err.truncated,
        )


def _spawn_options() -> dict[str, Any]:
    """Platform-specific options that make the child the root of a killable tree."""
    options: dict[str, Any] = {}
    if sys.platform != "win32":
        options["start_new_session"] = True
    return options


async def _feed(process: asyncio.subprocess.Process, data: bytes | None) -> None:
    """Write ``data`` to the process's stdin and close it."""
    if process.stdin is None or data is None:
        return
    with suppress(BrokenPipeError, ConnectionResetError):
        process.stdin.write(data)
        await process.stdin.drain()
    with suppress(BrokenPipeError, ConnectionResetError, OSError):
        process.stdin.close()
        await process.stdin.wait_closed()


async def _pump(
    reader: asyncio.StreamReader | None,
    stream: Literal["stdout", "stderr"],
    capture: _Capture,
    on_chunk: ChunkSink | None,
) -> None:
    """Read one pipe to its end, capturing and forwarding every chunk."""
    if reader is None:
        return
    while data := await reader.read(_READ_SIZE):
        capture.add(data)
        if on_chunk is not None:
            await on_chunk(OutputChunk(stream, data))


async def _exited(process: asyncio.subprocess.Process) -> None:
    """Wait until the process itself has exited.

    ``Process.wait()`` alone is not enough: on Python 3.11 and 3.12 it only returns
    once the output pipes are closed too, which a background child of the process can
    delay indefinitely. ``returncode`` is set as soon as the process is gone, so it is
    checked alongside.
    """
    waiter = asyncio.ensure_future(process.wait())
    try:
        while process.returncode is None:
            await asyncio.wait({waiter}, timeout=_EXIT_POLL_S)
    finally:
        waiter.cancel()


async def _finish_io(io: "asyncio.Future[None]", process: asyncio.subprocess.Process) -> None:
    """Let the pipe readers finish, but do not wait for them indefinitely.

    The process has exited (or been killed). Normally its pipes reach end-of-file at
    once. If something it started in the background still holds them open (``server
    &``), reading stops after a short grace period and the pipes are closed; such a
    process keeps running, as it would after a shell command returns.
    """
    if not io.done():
        await asyncio.wait({io}, timeout=_DRAIN_GRACE_S)
    if not io.done():
        io.cancel()
        await asyncio.wait({io})
        # `_transport` is private to asyncio.subprocess.Process (present and used
        # this way from CPython 3.11 through 3.14); closing it closes the pipes the
        # readers were stuck on. Without it the pipes are left to the garbage
        # collector, which is slower but not wrong.
        transport = getattr(process, "_transport", None)
        if transport is not None:
            transport.close()


async def _kill_tree(process: asyncio.subprocess.Process) -> None:
    """Kill the process and its descendants, then reap it."""
    if sys.platform == "win32":
        with suppress(OSError):
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/T",
                "/F",
                "/PID",
                str(process.pid),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        with suppress(ProcessLookupError, OSError):
            process.kill()
    else:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, signal.SIGKILL)
    await _exited(process)
