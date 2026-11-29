"""A cross-process exclusive lock on a file.

Used by the snapshot store and the audit log so that two ATROX processes working on
the same workspace (or sharing one ATROX home) cannot interleave their writes. The
lock is advisory and held on an open file handle: ``flock`` on POSIX, a one-byte
``msvcrt.locking`` region on Windows. The operating system releases it when the
handle is closed, including when the process dies, so a crash never leaves a stale
lock behind. Two handles in the *same* process also exclude each other, so the lock
serialises concurrent tasks as well as processes.

The lock file only carries the lock; nothing is ever written to it.
"""

import contextlib
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

from atrox.safety.errors import LockTimeout

__all__ = ["LOCK_POLL_S", "FileLock", "locked"]

LOCK_POLL_S: Final[float] = 0.02
"""Seconds between two attempts to take a lock that is held elsewhere."""

_OPEN_FLAGS: Final[int] = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0)


class FileLock:
    """One acquisition of the lock at ``path``.

    A ``FileLock`` object is used once: :meth:`try_acquire` until it returns true,
    then :meth:`release`. Whether it holds the lock is exactly whether it holds an
    open handle.
    """

    def __init__(self, path: Path) -> None:
        """Prepare a lock on ``path``; the file is created when first acquired."""
        self._path: Final[Path] = path
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        """True while this object holds the lock."""
        return self._fd is not None

    def try_acquire(self) -> bool:
        """Take the lock if it is free; never waits.

        Returns:
            True if the lock is now held by this object, false if another handle
            holds it.

        Raises:
            OSError: If the lock file cannot be created or opened.
        """
        if self._fd is not None:
            return True
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self._path, _OPEN_FLAGS, 0o600)
        try:
            _lock_fd(fd)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        """Release the lock; does nothing if it is not held."""
        fd, self._fd = self._fd, None
        if fd is None:
            return
        try:
            _unlock_fd(fd)
        finally:
            os.close(fd)


@contextlib.contextmanager
def locked(
    path: Path,
    timeout_s: float,
    *,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[None]:
    """Hold the lock at ``path`` for the duration of a ``with`` block (blocking).

    For synchronous code (the audit log). Async code polls
    :meth:`FileLock.try_acquire` with its clock instead, so the event loop keeps
    running while it waits.

    Args:
        path: The lock file.
        timeout_s: How long to wait for another holder before giving up.
        monotonic: Time source for the deadline.
        sleep: Called between attempts.

    Raises:
        LockTimeout: If the lock was still held elsewhere after ``timeout_s``.
    """
    lock = FileLock(path)
    deadline = monotonic() + timeout_s
    while not lock.try_acquire():
        if monotonic() >= deadline:
            raise LockTimeout(f"{path} is locked by another process (waited {timeout_s:g} s)")
        sleep(LOCK_POLL_S)
    try:
        yield
    finally:
        lock.release()


if sys.platform == "win32":
    import msvcrt

    def _lock_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock_fd(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        with contextlib.suppress(OSError):
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_fd(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_fd(fd: int) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
