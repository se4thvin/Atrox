"""Cross-process locks for the memory files that several sessions write.

Two ATROX sessions can share a workspace (two terminals, or a session and a goal
run). The action log and ``progress.md`` are written by all of them, so their
writers take an operating-system lock first (``atrox.core.fsutil.FileLock``, which
also excludes two writers inside one process).

The lock files live in ``.agent/log/``, a directory snapshots leave out and the
search tools skip (they are not ``*.md``). A lock is held for a few milliseconds;
a writer that finds it taken waits briefly and then gives up with an error, which
the engine reports as a warning. Nothing waits without limit.

The wait uses ``time.sleep``: the callers are blocking file code (run from a
worker thread or for a single short line), like ``fsutil`` itself.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final

from atrox.core.errors import FileLockedError
from atrox.core.fsutil import FileLock
from atrox.memory.errors import MemoryStoreError
from atrox.memory.layout import AGENT_DIR, LOG_DIR, AgentDir

__all__ = ["LOCK_WAIT_S", "LOG_LOCK", "PROGRESS_LOCK", "locked"]

LOG_LOCK: Final[str] = f"{LOG_DIR}/write.lock"
"""Held while a line is appended to an action log file."""
PROGRESS_LOCK: Final[str] = f"{LOG_DIR}/progress.lock"
"""Held while ``progress.md`` is read, merged and rewritten."""
LOCK_WAIT_S: Final[float] = 2.0
"""Longest a writer waits for a lock before it gives up."""

_FIRST_DELAY_S: Final[float] = 0.002
_MAX_DELAY_S: Final[float] = 0.05


@contextmanager
def locked(agent_dir: AgentDir, name: str, *, wait_s: float = LOCK_WAIT_S) -> Iterator[None]:
    """Hold the lock file ``.agent/<name>`` for the length of the ``with`` block.

    Args:
        agent_dir: The memory directory.
        name: The lock file, relative to ``.agent/``.
        wait_s: Longest to wait for another holder to let go.

    Raises:
        MemoryStoreError: If the lock is still taken after ``wait_s``, or the lock
            file cannot be opened.
        MemoryPathError: If the lock file's path runs through a link.
    """
    lock = FileLock(agent_dir.path(name))
    deadline = time.monotonic() + wait_s
    delay = _FIRST_DELAY_S
    while True:
        try:
            lock.acquire()
        except FileLockedError:
            if time.monotonic() >= deadline:
                raise MemoryStoreError(
                    f"{AGENT_DIR}/{name} is held by another writer; gave up after {wait_s:g} s"
                ) from None
            time.sleep(delay)
            delay = min(delay * 2, _MAX_DELAY_S)
        except OSError as exc:
            raise MemoryStoreError(f"cannot open {AGENT_DIR}/{name}: {exc}") from exc
        else:
            break
    try:
        yield
    finally:
        lock.release()
