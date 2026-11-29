"""Workspace paths: the lexical check, and the symlink-aware check in the sandbox.

Every path a tool receives goes through two steps:

1. :func:`normalize_path` - textual. A relative path is taken from the workspace
   root, ``.``/``..`` are folded, and anything that ends up outside the root is
   refused. Needs no sandbox, so ``touches_paths`` uses it too.
2. :func:`resolve_path` - in the sandbox. One short command resolves symbolic links
   (GNU ``realpath -m``, so the path need not exist), reports what is there (file,
   directory, nothing) and, for a file, its permission bits and size. A path whose
   real location is outside the real workspace root is refused. The tool then works
   on the *resolved* path, so a link is never followed again later.

The command needs a POSIX ``sh`` and GNU coreutils (``realpath -m``, ``stat -c``) in
the sandbox. The sandbox image has both. With a host backend that means: Linux and
WSL are supported, macOS works only with GNU coreutils first on ``PATH``
(best-effort), and native Windows is not supported. When they are missing the tool
call fails with :data:`MISSING_POSIX_TOOLS`, not with a confusing path error.

Names a small model produces by mistake are refused with the corrected form
instead of creating a junk file: backslashes, Windows drive paths, a leading
``~``, leading or trailing whitespace and control characters. A file that really
has such a name can still be handled with ``bash``.

Limits of the check: a *hard* link to a file outside the workspace cannot be told
apart from an ordinary file (writes replace the link by rename and so stay inside;
reads show the linked content). A link swapped in between the check and the use is
not detected: the model already has a shell in the same sandbox, so that race gives
it nothing new there. Policy must not rely on these checks or on ``touches_paths``.
"""

import posixpath
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final, Literal

from atrox.core.errors import SandboxError
from atrox.tools.base import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    ToolContext,
    ToolFailure,
)

__all__ = [
    "MISSING_POSIX_TOOLS",
    "PROBE_SCRIPT",
    "PathKind",
    "ResolvedPath",
    "normalize_path",
    "relative_or_none",
    "resolve_path",
]

PathKind = Literal["file", "dir", "other", "missing"]

# args: PATH (relative to the working directory, which is the workspace root).
# Prints, NUL-separated: real root, real path, kind letter, and for a file "MODE SIZE".
PROBE_SCRIPT: Final[str] = r"""
realpath -z -m -- . "$1" || exit 3
if [ -d "$1" ]; then k=d; elif [ -f "$1" ]; then k=f; elif [ -e "$1" ]; then k=o; else k=m; fi
printf '%s\0' "$k"
if [ "$k" = f ]; then stat -L -c '%a %s' -- "$1"; fi
exit 0
"""

_KINDS: Final[dict[str, PathKind]] = {"d": "dir", "f": "file", "o": "other", "m": "missing"}
_PROBE_FIELDS: Final[int] = 4
_DRIVE_PREFIX: Final[re.Pattern[str]] = re.compile(r"[A-Za-z]:")
_BACKSLASH: Final[str] = chr(92)
_NOT_RUNNABLE: Final[frozenset[int]] = frozenset({126, 127})
_TOOL_PROBLEMS: Final[tuple[str, ...]] = (
    "not found",
    "illegal option",
    "invalid option",
    "unrecognized option",
)

MISSING_POSIX_TOOLS: Final[str] = (
    "Sandbox error: the file and search tools need a POSIX shell (sh) with GNU "
    "coreutils (realpath, stat) in the sandbox, and they are missing or "
    "incompatible there. Supported: the Docker sandbox, Linux and WSL hosts. Not "
    "supported: native Windows hosts. Until this is fixed, work through bash."
)
"""The error shown when the sandbox cannot run the path check."""


@dataclass(frozen=True, slots=True)
class ResolvedPath:
    """A path that was checked in the sandbox.

    Attributes:
        display: The path as the model wrote it, normalised and relative to the
            workspace root (``.`` for the root). Used in messages.
        real: The location after resolving symbolic links, as an absolute path under
            the workspace root. This is the path to hand to the backend.
        kind: What is at the path.
        mode: Permission bits of a file (``0o644``), else ``None``.
        size: Size of a file in bytes, else ``None``.
    """

    display: str
    real: PurePosixPath
    kind: PathKind
    mode: int | None = None
    size: int | None = None

    def relative(self, root: PurePosixPath) -> str:
        """Return :attr:`real` relative to ``root`` (``.`` for the root itself)."""
        return str(self.real.relative_to(root))


def normalize_path(path: str, root: PurePosixPath) -> PurePosixPath:
    """Return ``path`` as a normalised absolute path under ``root`` (lexical only).

    Raises:
        ToolFailure: If the path is empty, malformed (see the module docstring)
            or leaves the workspace.
    """
    if not path.strip():
        raise ToolFailure("path is empty")
    if "\x00" in path:
        raise ToolFailure("path contains a NUL byte")
    if any(not char.isprintable() for char in path):
        cleaned = "".join(char for char in path if char.isprintable()).strip()
        raise ToolFailure(
            "path contains a control character (such as a newline or tab). "
            f"Did you mean {cleaned!r}?"
        )
    if path != path.strip():
        raise ToolFailure(
            f"path has leading or trailing whitespace. Did you mean {path.strip()!r}?"
        )
    if _DRIVE_PREFIX.match(path):
        raise ToolFailure(
            f"{path!r} is a Windows path; it does not exist in the sandbox. Use a path "
            f"relative to the workspace root ({root}) with forward slashes, e.g. "
            "'src/app.py'."
        )
    if _BACKSLASH in path:
        raise ToolFailure(
            f"path contains a backslash. Use forward slashes: {path.replace(_BACKSLASH, '/')!r}"
        )
    if path.startswith("~"):
        rest = path.lstrip("~").lstrip("/") or "path/to/file"
        raise ToolFailure(
            f"`~` is not expanded here. Use a path relative to the workspace root "
            f"({root}), e.g. {rest!r}."
        )
    normalised = PurePosixPath(posixpath.normpath(posixpath.join(str(root), path)))
    if normalised != root and root not in normalised.parents:
        raise ToolFailure(
            f"{path!r} is outside the workspace. Use a path relative to the workspace "
            f"root ({root}).",
            ERROR_OUTSIDE_WORKSPACE,
        )
    return normalised


def relative_or_none(path: object, root: PurePosixPath) -> str | None:
    """Return ``path`` relative to ``root`` if it is a usable workspace path."""
    if not isinstance(path, str):
        return None
    try:
        return str(normalize_path(path, root).relative_to(root))
    except ToolFailure:
        return None


async def resolve_path(ctx: ToolContext, path: str) -> ResolvedPath:
    """Check ``path`` lexically and in the sandbox; see the module docstring.

    Raises:
        ToolFailure: If the path leaves the workspace (also through a symbolic
            link) or cannot be resolved.
        SandboxError: If the sandbox failed.
    """
    root = ctx.workspace_root
    display = str(normalize_path(path, root).relative_to(root))
    try:
        result = await ctx.backend.run(
            ["sh", "-c", PROBE_SCRIPT, "atrox-probe", f"./{display}"],
            timeout_s=ctx.limits.helper_timeout_s,
        )
    except SandboxError as exc:
        # A host backend cannot start a program that does not exist.
        if "cannot start 'sh'" in str(exc):
            raise ToolFailure(MISSING_POSIX_TOOLS, ERROR_SANDBOX) from exc
        raise
    if not result.ok:
        detail = result.stderr_text.strip() or f"exit code {result.exit_code}"
        lowered = detail.lower()
        if result.exit_code in _NOT_RUNNABLE or any(p in lowered for p in _TOOL_PROBLEMS):
            raise ToolFailure(MISSING_POSIX_TOOLS, ERROR_SANDBOX)
        raise ToolFailure(f"cannot resolve {display!r}: {detail}", ERROR_INVALID_ARGUMENTS)
    fields = result.stdout.split(b"\0")
    if len(fields) != _PROBE_FIELDS or fields[2].decode("ascii", "replace") not in _KINDS:
        raise ToolFailure(MISSING_POSIX_TOOLS, ERROR_SANDBOX)
    real_root = PurePosixPath(fields[0].decode("utf-8", "surrogateescape"))
    real_path = PurePosixPath(fields[1].decode("utf-8", "surrogateescape"))
    if real_path != real_root and real_root not in real_path.parents:
        raise ToolFailure(
            f"{display!r} resolves to a location outside the workspace (through a "
            "symbolic link); refused.",
            ERROR_OUTSIDE_WORKSPACE,
        )
    kind = _KINDS[fields[2].decode("ascii")]
    mode: int | None = None
    size: int | None = None
    if kind == "file":
        mode, size = _mode_and_size(fields[3])
    return ResolvedPath(
        display=display,
        real=root.joinpath(real_path.relative_to(real_root)),
        kind=kind,
        mode=mode,
        size=size,
    )


def _mode_and_size(field: bytes) -> tuple[int | None, int | None]:
    parts = field.decode("ascii", "replace").split()
    try:
        return int(parts[0], 8), int(parts[1])
    except (IndexError, ValueError):
        return None, None
