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

These functions block (they call ``fsync``). From async code, call them through
``asyncio.to_thread``.
"""

import contextlib
import os
import secrets
import stat
import time
from pathlib import Path
from typing import Final

__all__ = ["atomic_write_bytes", "atomic_write_text"]

_IS_WINDOWS: Final[bool] = os.name == "nt"
# On Windows a rename fails with PermissionError while another process (an indexer,
# a virus scanner, a reader without FILE_SHARE_DELETE) has the target open. That is
# usually over within milliseconds, so the rename is retried a few times.
_REPLACE_ATTEMPTS: Final[int] = 6
_REPLACE_FIRST_DELAY_S: Final[float] = 0.01
# O_BINARY exists only on Windows, where it stops newline translation.
_OPEN_FLAGS: Final[int] = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)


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
