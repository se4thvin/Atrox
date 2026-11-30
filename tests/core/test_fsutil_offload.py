"""``run_blocking``, ``atomic_write_bytes(sync=False)`` and the ``FsyncProbe`` hook (#107)."""

import asyncio
import itertools
import threading
import time
from pathlib import Path

import pytest

from atrox.core import atomic_write_bytes, fsutil, run_blocking
from atrox.core.testing import FsyncProbe


async def _heartbeat(ticks: list[float], period_s: float = 0.01) -> None:
    while True:
        ticks.append(time.perf_counter())
        await asyncio.sleep(period_s)


def _largest_gap(ticks: list[float]) -> float:
    return max((b - a for a, b in itertools.pairwise(ticks)), default=0.0)


async def test_run_blocking_returns_the_result_and_raises_the_error() -> None:
    def add(a: int, b: int, *, times: int = 1) -> int:
        return (a + b) * times

    assert await run_blocking(add, 1, 2, times=3) == 9

    def fail() -> None:
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        await run_blocking(fail)


async def test_run_blocking_runs_off_the_loop_thread() -> None:
    loop_thread = threading.get_ident()
    assert await run_blocking(threading.get_ident) != loop_thread


async def test_a_cancelled_caller_waits_for_the_write_to_finish() -> None:
    started, finished = threading.Event(), threading.Event()

    def slow_write() -> None:
        started.set()
        time.sleep(0.3)
        finished.set()

    task = asyncio.ensure_future(run_blocking(slow_write))
    await asyncio.to_thread(started.wait)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()  # a second cancellation does not cut the wait short either
    with pytest.raises(asyncio.CancelledError):
        await task
    # The cancellation propagated only once the write was done.
    assert finished.is_set()


async def test_a_slow_fsync_in_run_blocking_leaves_the_loop_responsive(tmp_path: Path) -> None:
    ticks: list[float] = []
    beat = asyncio.ensure_future(_heartbeat(ticks))
    try:
        with FsyncProbe(delay_s=0.5) as probe:
            await run_blocking(atomic_write_bytes, tmp_path / "f", b"data")
    finally:
        beat.cancel()
    assert (tmp_path / "f").read_bytes() == b"data"
    assert probe.calls
    assert probe.on_loop == ()
    assert _largest_gap(ticks) < 0.25
    assert len(ticks) >= 10


def test_the_probe_counts_and_slows_fsync_and_tells_where_it_ran(tmp_path: Path) -> None:
    with FsyncProbe(delay_s=0.05) as probe:
        atomic_write_bytes(tmp_path / "a", b"1")
    assert len(probe.calls) >= 1
    assert all(call.seconds >= 0.05 for call in probe.calls)
    assert probe.on_loop == ()  # no event loop runs in this thread
    assert probe.seconds >= 0.05


async def test_the_probe_sees_an_fsync_that_blocks_the_loop(tmp_path: Path) -> None:
    with FsyncProbe() as probe:
        atomic_write_bytes(tmp_path / "a", b"1")
    assert probe.on_loop
    assert len(probe.on_loop) == len(probe.calls)


def test_an_unsynced_atomic_write_is_atomic_and_flushes_nothing(tmp_path: Path) -> None:
    target = tmp_path / "mark"
    atomic_write_bytes(target, b"old")
    with FsyncProbe() as probe:
        atomic_write_bytes(target, b"new", sync=False)
    assert target.read_bytes() == b"new"
    assert probe.calls == ()
    assert [p.name for p in tmp_path.iterdir()] == ["mark"]  # no temporary file left


def test_a_file_being_replaced_is_read_again_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    target.write_bytes(b"{}")
    attempts: list[int] = []
    read = Path.read_bytes

    def busy_once(path: Path) -> bytes:
        attempts.append(1)
        if len(attempts) == 1:
            raise PermissionError("being replaced")
        return read(path)

    monkeypatch.setattr(fsutil, "_IS_WINDOWS", True)
    monkeypatch.setattr(Path, "read_bytes", busy_once)
    assert fsutil.read_replaced_bytes(target) == b"{}"
    assert len(attempts) == 2


def test_a_missing_file_is_not_read_again(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fsutil.read_replaced_bytes(tmp_path / "gone")
