"""Loading and storing workspace files for ``read``, ``edit`` and ``write``."""

from pathlib import PurePosixPath
from typing import Final

from atrox.sandbox.backend import SandboxFileNotFound
from atrox.tools._paths import ResolvedPath
from atrox.tools._text import DecodedText, decode_text, looks_binary
from atrox.tools.base import ERROR_NOT_FOUND, ERROR_UNSUPPORTED, ToolContext, ToolFailure

__all__ = ["IMAGE_SUFFIXES", "load_text_file", "store_file"]

IMAGE_SUFFIXES: Final[frozenset[str]] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico", ".tif", ".tiff", ".heic", ".avif"}
)
_BYTES_PER_MIB: Final[int] = 1024 * 1024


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

    Raises:
        SandboxError: If the sandbox failed.
    """
    await ctx.backend.put_file(str(target.real), data)
    if target.kind == "file" and target.mode is not None:
        relative = target.relative(ctx.workspace_root)
        await ctx.backend.run(
            ["chmod", f"{target.mode:o}", "--", f"./{relative}"],
            timeout_s=ctx.limits.helper_timeout_s,
        )
