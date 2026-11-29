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

The command needs a POSIX ``sh`` and GNU coreutils in the sandbox. The sandbox image
has both; so does a Linux host. A link swapped in between the check and the use is
not detected: the model already has a shell in the same sandbox, so that race gives
it nothing new.
"""

import posixpath
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Final, Literal

from atrox.tools.base import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    ToolContext,
    ToolFailure,
)

__all__ = [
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
        ToolFailure: If the path is empty, has a NUL byte or leaves the workspace.
    """
    if not path.strip():
        raise ToolFailure("path is empty")
    if "\x00" in path:
        raise ToolFailure("path contains a NUL byte")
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
    result = await ctx.backend.run(
        ["sh", "-c", PROBE_SCRIPT, "atrox-probe", f"./{display}"],
        timeout_s=ctx.limits.helper_timeout_s,
    )
    if not result.ok:
        detail = result.stderr_text.strip() or f"exit code {result.exit_code}"
        raise ToolFailure(f"cannot resolve {display!r}: {detail}", ERROR_INVALID_ARGUMENTS)
    fields = result.stdout.split(b"\0")
    if len(fields) != _PROBE_FIELDS or fields[2].decode("ascii", "replace") not in _KINDS:
        raise ToolFailure(
            "Sandbox error: the path check returned unexpected output "
            "(it needs sh and GNU coreutils in the sandbox)",
            ERROR_SANDBOX,
        )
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
