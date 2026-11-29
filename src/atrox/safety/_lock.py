"""Waiting for the cross-process lock of a store.

The lock itself is :class:`atrox.core.fsutil.FileLock`: an operating-system lock on
a lock file, released when its holder closes the file or dies, so a crash never
leaves a stale lock, and exclusive between two objects in one process as well. That
class fails at once when the lock is taken. The snapshot store and the audit log
want to *wait* a bounded time for another ATROX process instead, which is what this
module adds.
"""

import contextlib
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

from atrox.core.errors import FileLockedError, LockTimeout
from atrox.core.fsutil import FileLock as _CoreFileLock

__all__ = ["LOCK_POLL_S", "FileLock", "locked"]

LOCK_POLL_S: Final[float] = 0.02
"""Seconds between two attempts to take a lock that is held elsewhere."""


class FileLock(_CoreFileLock):
    """A :class:`atrox.core.fsutil.FileLock` that can be polled."""

    def try_acquire(self) -> bool:
        """Take the lock if it is free; never waits.

        Returns:
            True if this object holds the lock now (also if it already did), false
            if another holder has it.

        Raises:
            OSError: If the lock file cannot be created or opened.
        """
        if self.held:
            return True
        try:
            self.acquire()
        except FileLockedError:
            return False
        return True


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
