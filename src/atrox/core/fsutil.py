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

These functions block (they call ``fsync``, which can take a second on a slow
Windows disk). From async code, call them through :func:`run_blocking`: the caller
still awaits the write before it goes on (persist before act), but the event loop
keeps running meanwhile, and a cancellation waits for the write to finish.

Durability
----------

``atomic_write_bytes(path, data)`` is durable when it returns: the data is flushed
(``fsync``) before the rename, and on POSIX the directory is flushed after it, so
the rename itself survives a power cut. ``sync=False`` keeps the atomicity (a
reader, or the next run after a *process* crash, sees the old or the new file) but
leaves flushing to the operating system; use it only for files whose loss on a
power cut another durable file makes up for (the integrity manifest's high-water
mark, whose value ``manifest.json`` also carries).
"""

import asyncio
import contextlib
import ntpath
import os
import secrets
import shutil
import stat
import sys
import time
from collections.abc import Callable, Coroutine
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Final, ParamSpec, Protocol, TypeVar

from atrox.core.errors import FileLockedError

__all__ = [
    "FileLock",
    "FileWitness",
    "atomic_write_bytes",
    "atomic_write_text",
    "extended_path",
    "read_replaced_bytes",
    "remove_tree",
    "run_blocking",
    "run_to_completion",
    "temp_path_for",
    "truncate_torn_line",
    "windows_extended",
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
# Opening an existing file to rewrite it in place: never through a symbolic link.
_IN_PLACE_FLAGS: Final[int] = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
_REPARSE_POINT: Final[int] = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT; 0 off Windows
_NEWLINE: Final[bytes] = b"\n"
# Windows' MAX_PATH is 260 characters with the terminating NUL, and a directory must
# leave room for an 8.3 file name, so it may be at most 247 long. A path from this
# length on is used in its extended-length form, which has no such limit, whatever
# the system's LongPathsEnabled setting says.
_EXTEND_FROM: Final[int] = 240
_EXTENDED_PREFIX: Final[str] = "\\\\?\\"
_UNC_PREFIX: Final[str] = "\\\\"
# Of the target's name, this much goes into the name of its temporary file: enough to
# tell what it belongs to, short enough not to double the length of a long name.
_TEMP_NAME_CHARS: Final[int] = 24

T = TypeVar("T")
P = ParamSpec("P")


class FileWitness(Protocol):
    """Is told exactly what a trusted writer put into a file (``atrox.safety.integrity``).

    The memory layer hands each of its writes to the witness, so that a file it wrote
    can later be told apart from one something else changed: the witness records the
    bytes, never "whatever is on disk now". The writer passes the write itself as
    ``act``; the witness runs it and records its bytes as one unit, so no check of
    the files can see the new bytes before their record (or the record before the
    bytes). ``act`` raises what the write raises.
    """

    def write(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, which replaces ``path`` with ``data``."""
        ...

    def append(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, which appends ``data`` to ``path`` (created if it did not exist)."""
        ...

    def remove(self, path: Path, act: Callable[[], None]) -> None:
        """Run ``act``, which deletes ``path``."""
        ...


async def run_blocking(func: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs) -> T:
    """Run blocking ``func(*args, **kwargs)`` in a worker thread and return its result.

    For durable writes from async code: the caller awaits the write as if it ran
    inline (an action that must follow it still does), while the event loop serves
    other tasks (the terminal UI, a heartbeat, another session) meanwhile.

    A thread cannot be interrupted. If the caller is cancelled while ``func`` runs,
    this waits until it has finished (through further cancellations) and then
    re-raises the cancellation (:func:`run_to_completion`), so a write is never
    left half done behind the caller's back, nor racing the caller's clean-up or
    its next write.

    Raises:
        asyncio.CancelledError: If the caller was cancelled (after ``func`` ended).
        Exception: What ``func`` raised.
    """
    return await run_to_completion(asyncio.to_thread(func, *args, **kwargs))


async def run_to_completion(work: Coroutine[Any, Any, T]) -> T:
    """Await ``work`` as one unit that a cancellation of the caller cannot cut short.

    ``work`` runs as a task of its own, shielded from the caller's cancellation.
    If the caller is cancelled, this waits (through further cancellations) until
    ``work`` has finished and then re-raises the cancellation; what ``work``
    returned or raised is dropped then. For commits that must complete once
    begun: a goal transition's state file, its audit record and its events.

    Raises:
        asyncio.CancelledError: If the caller was cancelled (after ``work`` ended).
        Exception: What ``work`` raised.
    """
    task = asyncio.ensure_future(work)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait({task})
        if not task.cancelled():
            task.exception()  # mark as retrieved; the cancellation wins
        raise


def extended_path(path: str | os.PathLike[str]) -> Path:
    """Return ``path`` in a form that Windows' 260-character limit does not apply to.

    On Windows, a path of 240 characters or more is made absolute and given the
    extended-length prefix (see :func:`windows_extended`), which the file functions
    accept up to about 32,000 characters even when long paths are not enabled for
    the system. Shorter paths, and every path elsewhere, are returned unchanged.
    Use the result only to open, create, rename or remove files; show people the
    plain path.
    """
    if not _IS_WINDOWS:
        return Path(path)
    return Path(windows_extended(os.fspath(path), _EXTEND_FROM))


def windows_extended(text: str, from_length: int) -> str:
    r"""Return the extended-length form of the Windows path ``text`` if it is long.

    Pure string work (also on other systems, for tests): ``text`` is made absolute
    and normalised with :func:`ntpath.abspath`; if that is ``from_length``
    characters or longer, it is returned with the ``\\?\`` prefix (``\\?\UNC\``
    for a network path), otherwise ``text`` is returned unchanged. A path that
    already has the prefix is returned as it is.
    """
    if text.startswith(_EXTENDED_PREFIX):
        return text
    full = ntpath.abspath(text)
    if len(full) < from_length:
        return text
    if full.startswith(_UNC_PREFIX):
        return _EXTENDED_PREFIX + "UNC\\" + full[len(_UNC_PREFIX) :]
    return _EXTENDED_PREFIX + full


def temp_path_for(target: Path) -> Path:
    """Return a new name for a temporary file next to ``target`` (``.<name>.<hex>.tmp``).

    At most the first 24 characters of the target's name are used, so the temporary
    file of a long name (a 64-character content hash) is not much longer than the
    target itself. ``atrox gc`` recognises these names (``atrox.app.hygiene``).
    """
    return target.with_name(f".{target.name[:_TEMP_NAME_CHARS]}.{secrets.token_hex(8)}.tmp")


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes, *, sync: bool = True) -> None:
    """Replace the file at ``path`` with ``data``, atomically.

    Missing parent directories are created. A new file gets the default permissions
    (``0o666`` minus the umask); an existing file keeps its permission bits. A long
    path is written in its extended-length form on Windows (:func:`extended_path`).

    Args:
        path: The file to write.
        data: The complete new content.
        sync: Flush the data and the rename to disk before returning (the
            default). ``False`` is atomic but not durable across a power cut (see
            the module docstring).

    Raises:
        OSError: If the file cannot be written. The target is left untouched and the
            temporary file is removed.
    """
    target = Path(path)
    temp = temp_path_for(target)
    if extended_path(temp) != temp:
        target = extended_path(target)
        temp = extended_path(temp)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(temp, _OPEN_FLAGS, 0o666)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            if sync:
                os.fsync(handle.fileno())
        _copy_mode(target, temp)
        _replace(temp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    if sync:
        _fsync_directory(target.parent)


def read_replaced_bytes(path: str | os.PathLike[str]) -> bytes:
    """Read a file that :func:`atomic_write_bytes` may be replacing at this moment.

    On Windows, opening a file while a rename replaces it fails with
    ``PermissionError`` for a few milliseconds; the read is retried as the rename
    is (another thread or process writes it). Elsewhere this is a plain read.

    Raises:
        OSError: If the file cannot be read (``FileNotFoundError`` if it is missing).
    """
    target = extended_path(path)
    delay = _REPLACE_FIRST_DELAY_S
    attempts_left = _REPLACE_ATTEMPTS if _IS_WINDOWS else 1
    while True:
        try:
            return target.read_bytes()
        except PermissionError:
            attempts_left -= 1
            if not attempts_left:
                raise
            time.sleep(delay)
            delay *= 2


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

    The existing file is never written through a link. It is opened without
    following one (``O_NOFOLLOW``), and only written if ``fstat`` shows the same
    regular file that ``lstat`` saw before: a symbolic link, junction or other file
    swapped in between makes it fall back to renaming the new content into place,
    which replaces the link instead of following it. A missing target, or one that
    is not a plain regular file to begin with, is renamed into place as well.

    Raises:
        OSError: If the file cannot be written.
        UnicodeEncodeError: If ``text`` cannot be encoded; nothing is written.
    """
    data = text.encode(encoding)
    target = Path(path)
    try:
        before = os.lstat(target)
    except FileNotFoundError:
        atomic_write_bytes(target, data)
        return
    if not _plain_regular(before):
        atomic_write_bytes(target, data)
        return
    temp = temp_path_for(target)
    if extended_path(temp) != temp:
        target = extended_path(target)
        temp = extended_path(temp)
    try:
        fd = os.open(temp, _OPEN_FLAGS, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        same = _open_same_file(target, before)
        if same is None:
            if not _IS_WINDOWS:
                os.chmod(temp, stat.S_IMODE(before.st_mode))
            _replace(temp, target)
            _fsync_directory(target.parent)
            return
        with os.fdopen(same, "r+b") as handle:
            handle.write(data)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            temp.unlink()
        raise
    temp.unlink()


def _plain_regular(info: os.stat_result) -> bool:
    """Whether ``lstat`` saw a regular file that is not a link or reparse point."""
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISREG(info.st_mode) and not attributes & _REPARSE_POINT


def _open_same_file(target: Path, before: os.stat_result) -> int | None:
    """Open ``target`` for writing if it is still the file ``before`` describes.

    Returns the descriptor, or ``None`` if it became a link (``O_NOFOLLOW`` refuses
    it), was replaced by another file, or cannot be opened.
    """
    try:
        fd = os.open(target, _IN_PLACE_FLAGS)
    except OSError:
        return None
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != (
        before.st_dev,
        before.st_ino,
    ):
        os.close(fd)
        return None
    return fd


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


def remove_tree(path: Path) -> bool:
    """Remove the directory tree ``path``, read-only parts too; return whether it is gone.

    git for Windows writes its pack files read-only, and on Windows a read-only
    file cannot be deleted: each file or directory that refuses is made writable
    by its owner and tried once more. A missing ``path`` counts as gone. A long tree
    is removed through its extended-length form on Windows (:func:`extended_path`).
    """

    def writable_and_retry(function: Callable[[str], object], target: str, _: object) -> None:
        for blocked in (os.path.dirname(target), target):
            with contextlib.suppress(OSError):
                os.chmod(blocked, stat.S_IRWXU)
        function(target)

    if _IS_WINDOWS:
        # A path below the root may be long even when the root is not: extend the
        # root whatever its length, and every path below it is extended too.
        path = Path(windows_extended(os.fspath(path), 0))
    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=writable_and_retry)
        else:  # pragma: no cover - Python 3.11
            shutil.rmtree(path, onerror=writable_and_retry)
    except FileNotFoundError:
        pass
    except OSError:
        return not path.exists()
    return not path.exists()
