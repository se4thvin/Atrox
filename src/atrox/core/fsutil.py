"""Crash-safe file writes.

Persistent state (session logs, ``.agent/`` files, goal files) is written atomically
(``docs/ARCHITECTURE.md`` section 3): the data goes to a temporary file in the same
directory, is flushed to disk, and the temporary file is then renamed over the
target. A reader, or the next run after a crash, sees either the old file or the new
one, never a half-written mix.

On Windows the rename fails with ``PermissionError`` (after a few short retries)
while another process holds the target open, and always for a read-only target;
the old content stays intact in both cases. A symlink target is replaced by a
regular file.

Append-only logs (traces, session logs) are not replaced but grown line by line. Two
helpers serve them: :func:`truncate_torn_line` removes the half-written last line a
crash can leave behind, and :class:`FileLock` keeps a second writer away from a log
that only one process may append to.

These functions block (they call ``fsync``). From async code, call them through
``asyncio.to_thread``.
"""

import contextlib
import os
import secrets
import stat
import sys
import time
from pathlib import Path
from types import TracebackType
from typing import BinaryIO, Final

from atrox.core.errors import FileLockedError

__all__ = [
    "FileLock",
    "atomic_write_bytes",
    "atomic_write_text",
    "truncate_torn_line",
    "write_in_place_text",
]

_IS_WINDOWS: Final[bool] = os.name == "nt"
# On Windows a rename fails with PermissionError while another process (an indexer,
# a virus scanner, a reader without FILE_SHARE_DELETE) has the target open. That is
# usually over within milliseconds, so the rename is retried a few times.
_REPLACE_ATTEMPTS: Final[int] = 6
_REPLACE_FIRST_DELAY_S: Final[float] = 0.01
# O_BINARY exists only on Windows, where it stops newline translation.
_OPEN_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
_TAIL_CHUNK: Final[int] = 64 * 1024
_NEWLINE: Final[bytes] = b"\n"


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Replace the file at ``path`` with ``data``, atomically.

    Missing parent directories are created. A new file gets the default permissions
    (``0o666`` minus the umask); an existing file keeps its permission bits.

    Args:
        path: The file to write.
        data: The complete new content.

    Raises:
        OSError: If the file cannot be written. The target is left untouched and the
            temporary file is removed.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    try:
        fd = os.open(temp, _OPEN_FLAGS, 0o666)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        _copy_mode(target, temp)
        _replace(temp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    _fsync_directory(target.parent)


def atomic_write_text(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> None:
    """Replace the file at ``path`` with ``text``, atomically.

    The text is written exactly as given: no newline translation on any platform.

    Args:
        path: The file to write.
        text: The complete new content.
        encoding: Text encoding. Defaults to UTF-8.

    Raises:
        OSError: If the file cannot be written (see :func:`atomic_write_bytes`).
        UnicodeEncodeError: If ``text`` cannot be encoded; nothing is written.
    """
    atomic_write_bytes(path, text.encode(encoding))


def write_in_place_text(
    path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8"
) -> None:
    """Replace the content of ``path`` with ``text``, keeping the same file (inode).

    For files that may be bind-mounted on their own into a container: a bind mount of
    a single file follows its inode, so a rename (as in :func:`atomic_write_text`)
    would leave the container reading the old file. The new content is first written
    to a temporary file next to the target and flushed to disk, then copied into the
    existing file, which is truncated to the new length and flushed; the temporary
    file is removed last. This is not atomic: a reader can see a partly rewritten
    file, so call it under the lock that serialises the file's writers. After a crash
    in the middle, the complete new content is still in the temporary file
    (``.<name>.<hex>.tmp``).

    A missing target, or one that is not a regular file (a symlink, say), is written
    with :func:`atomic_write_text` instead.

    Raises:
        OSError: If the file cannot be written.
        UnicodeEncodeError: If ``text`` cannot be encoded; nothing is written.
    """
    data = text.encode(encoding)
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        atomic_write_bytes(target, data)
        return
    temp = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    fd = os.open(temp, _OPEN_FLAGS, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    with target.open("r+b") as handle:
        handle.write(data)
        handle.truncate()
        handle.flush()
        os.fsync(handle.fileno())
    temp.unlink()


def _copy_mode(target: Path, temp: Path) -> None:
    """Give ``temp`` the permission bits of ``target`` if ``target`` exists (POSIX)."""
    if _IS_WINDOWS:
        return
    with contextlib.suppress(OSError):
        os.chmod(temp, stat.S_IMODE(target.stat().st_mode))


def _replace(temp: Path, target: Path) -> None:
    delay = _REPLACE_FIRST_DELAY_S
    attempts_left = _REPLACE_ATTEMPTS if _IS_WINDOWS else 1
    while True:
        try:
            os.replace(temp, target)
        except PermissionError:
            attempts_left -= 1
            if not attempts_left:
                raise
            time.sleep(delay)
            delay *= 2
        else:
            return


def _fsync_directory(directory: Path) -> None:
    """Flush the rename itself to disk. Not possible on Windows, where it is a no-op."""
    if _IS_WINDOWS:
        return
    with contextlib.suppress(OSError):
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def truncate_torn_line(path: str | os.PathLike[str]) -> int:
    """Cut a torn final line (one without a newline) off the file at ``path``.

    An append-only JSONL file whose writer crashed in mid-write ends with part of a
    line. This removes that part, so the next append starts on a line of its own.

    Returns:
        The size of the file afterwards; 0 if it does not exist.

    Raises:
        OSError: If the file cannot be read or changed.
    """
    target = Path(path)
    try:
        size = target.stat().st_size
    except FileNotFoundError:
        return 0
    if size == 0:
        return 0
    with open(target, "rb+") as handle:
        keep = 0
        end = size
        while end > 0:
            start = max(0, end - _TAIL_CHUNK)
            handle.seek(start)
            chunk = handle.read(end - start)
            if end == size and chunk.endswith(_NEWLINE):
                return size
            cut = chunk.rfind(_NEWLINE)
            if cut >= 0:
                keep = start + cut + 1
                break
            end = start
        handle.truncate(keep)
        handle.flush()
        os.fsync(handle.fileno())
    return keep


class FileLock:
    """An exclusive lock on a lock file, to keep two writers off one log.

    The lock is taken on a separate file (``<name>.lock`` by convention), never on
    the data file itself, so readers of the data are not affected. It is an
    operating-system lock (``msvcrt.locking`` on Windows, ``flock`` elsewhere): it
    is released when the holder closes the file or its process ends, however that
    happens, so a crash never leaves a stale lock. The lock file itself stays; it
    is empty and harmless. Two ``FileLock`` objects on the same path exclude each
    other, also inside one process.

    Example::

        with FileLock(trace_path.with_name(trace_path.name + ".lock")):
            ...  # the only writer

    Attributes:
        path: The lock file.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        """Create the lock object; nothing is locked until :meth:`acquire`."""
        self.path: Final[Path] = Path(path)
        self._handle: BinaryIO | None = None

    @property
    def held(self) -> bool:
        """Whether this object holds the lock."""
        return self._handle is not None

    def acquire(self) -> None:
        """Take the lock without waiting.

        Missing parent directories are created.

        Raises:
            FileLockedError: If another holder has the lock, or this object
                already holds it.
            OSError: If the lock file cannot be opened.
        """
        if self._handle is not None:
            raise FileLockedError(str(self.path))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(self.path, "ab")  # noqa: SIM115 - closed in release()
        try:
            _lock(handle)
        except OSError as exc:
            handle.close()
            raise FileLockedError(str(self.path)) from exc
        self._handle = handle

    def release(self) -> None:
        """Give the lock back. Harmless if it is not held."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            _unlock(handle)
        finally:
            handle.close()

    def __enter__(self) -> "FileLock":
        """Acquire the lock."""
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the lock."""
        self.release()


if sys.platform == "win32":
    import msvcrt

    def _lock(handle: BinaryIO) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle: BinaryIO) -> None:
        handle.seek(0)
        with contextlib.suppress(OSError):
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock(handle: BinaryIO) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: BinaryIO) -> None:
        with contextlib.suppress(OSError):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
