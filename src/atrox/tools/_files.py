"""Loading and storing workspace files for ``read``, ``edit`` and ``write``."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from typing import Final

from atrox.core.errors import SandboxError
from atrox.sandbox.backend import SandboxFileNotFound
from atrox.tools._paths import ResolvedPath, resolve_path
from atrox.tools._text import DecodedText, decode_text, looks_binary
from atrox.tools.base import (
    ERROR_IO,
    ERROR_NOT_FOUND,
    ERROR_UNSUPPORTED,
    ToolContext,
    ToolFailure,
)

__all__ = ["IMAGE_SUFFIXES", "load_text_file", "locked_path", "store_file"]

IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff", ".heic", ".avif"}
)
_BYTES_PER_MIB: Final[int] = 1024 * 1024
_PERMISSION_BITS: Final[int] = 0o777


@asynccontextmanager
async def locked_path(ctx: ToolContext, path: str) -> AsyncIterator[ResolvedPath]:
    """Resolve ``path`` and hold its lock, so writers of one file take turns.

    If another call held the lock, the path is checked again once it is free:
    that call may have created or replaced the file.

    Raises:
        ToolFailure: If the path is refused (see ``resolve_path``).
        SandboxError: If the sandbox failed.
    """
    target = await resolve_path(ctx, path)
    lock = ctx.path_locks.lock(str(target.real))
    waited = lock.locked()
    async with lock:
        if waited:
            target = await resolve_path(ctx, path)
        yield target


async def _io_failure(ctx: ToolContext, exc: SandboxError, action: str, name: str) -> ToolFailure:
    """Turn a failed transfer into an ``io_error``, unless the sandbox is down.

    The backends raise ``SandboxError`` both for a broken sandbox and for an
    ordinary file-system refusal (a parent that is a file, no permission). The
    two are told apart by asking the backend for its health.

    Raises:
        SandboxError: ``exc`` again, if the sandbox is not healthy.
    """
    if not (await ctx.backend.health()).ok:
        raise exc
    return ToolFailure(
        f"Cannot {action} {name}: {exc}. Check that every parent of the path is a "
        "directory and that the file and directory permissions allow it.",
        ERROR_IO,
    )


async def load_text_file(ctx: ToolContext, target: ResolvedPath) -> DecodedText:
    """Return the text of the file at ``target``.

    Raises:
        ToolFailure: If there is no regular file there, or it is an image, binary
            or larger than ``limits.max_text_file_bytes``.
        SandboxError: If the sandbox failed.
    """
    name = target.display
    if target.kind == "missing":
        raise ToolFailure(
            f"File not found: {name}. Check the path with glob, or create the file with write.",
            ERROR_NOT_FOUND,
        )
    if target.kind == "dir":
        raise ToolFailure(
            f"{name} is a directory, not a file. List it with glob or `ls` in bash.",
            ERROR_NOT_FOUND,
        )
    if target.kind != "file":
        raise ToolFailure(f"{name} is not a regular file.", ERROR_NOT_FOUND)
    if PurePosixPath(name).suffix.lower() in IMAGE_SUFFIXES:
        raise ToolFailure(
            f"{name} is an image; images cannot be read by this tool.", ERROR_UNSUPPORTED
        )
    limit = ctx.limits.max_text_file_bytes
    if target.size is not None and target.size > limit:
        raise ToolFailure(
            f"{name} is too large to load ({target.size / _BYTES_PER_MIB:.1f} MiB, limit "
            f"{limit / _BYTES_PER_MIB:.0f} MiB). Use grep, or bash with head/tail/sed -n.",
            ERROR_UNSUPPORTED,
        )
    try:
        data = await ctx.backend.get_file(str(target.real))
    except SandboxFileNotFound as exc:
        raise ToolFailure(f"File not found: {name}.", ERROR_NOT_FOUND) from exc
    except SandboxError as exc:
        raise await _io_failure(ctx, exc, "read", name) from exc
    if looks_binary(data):
        raise ToolFailure(
            f"{name} is a binary file ({len(data)} bytes), not text. Inspect it with bash "
            "(e.g. `file`, `xxd | head`).",
            ERROR_UNSUPPORTED,
        )
    return decode_text(data)


async def store_file(ctx: ToolContext, target: ResolvedPath, data: bytes) -> None:
    """Write ``data`` to ``target`` atomically, keeping an existing file's mode.

    The backend replaces the file by renaming a new one over it, which would drop
    the permission bits (an edited script would stop being executable), so they are
    set again afterwards. A call cancelled between the two steps leaves the new
    content in place with the sandbox's default mode; the content is never half
    written.

    Only the permission bits are restored, never setuid/setgid/sticky.

    Raises:
        ToolFailure: If the file system refused the write (``io_error``).
        SandboxError: If the sandbox failed.
    """
    try:
        await ctx.backend.put_file(str(target.real), data)
    except SandboxError as exc:
        raise await _io_failure(ctx, exc, "write", target.display) from exc
    if target.kind == "file" and target.mode is not None:
        relative = target.relative(ctx.workspace_root)
        mode = target.mode & _PERMISSION_BITS
        changed = await ctx.backend.run(
            ["chmod", f"{mode:o}", "--", f"./{relative}"],
            timeout_s=ctx.limits.helper_timeout_s,
        )
        if not changed.ok:
            raise ToolFailure(
                f"{target.display} was written, but its mode {mode:o} could not be "
                f"restored: {changed.stderr_text.strip() or changed.exit_code}",
                ERROR_IO,
            )
