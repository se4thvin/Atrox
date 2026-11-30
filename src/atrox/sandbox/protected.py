"""Protected files: read-only in the container, written from the host.

Some files in a workspace are run or obeyed by tools on the *host*, outside the
sandbox: git hooks and git config, editor settings, CI workflows, ``.envrc``, MCP and
agent configuration. The policy engine asks before a tool writes one of them, but it
can only read a shell command's text, and a script file, ``python -c`` or a path
assembled at run time gets past that. So while guardrails are on, the Docker backend
also mounts the ones that exist **read-only** on top of the writable workspace: the
kernel refuses the write, whatever the command looks like.

**Memory files.** The agent's long-term memory (``.agent/MEMORY.md``, its notes,
inbox, action log and progress file) is written by ATROX on the host, through the
memory tools, which keep untrusted writes out of it (a tainted session's memory goes
to the inbox). The agent never needs to write these files with its shell, so they are
mounted read-only as well (:data:`MEMORY_PATHS`). The rest of ``.agent/`` (background
jobs, the skill cache) stays writable.

**Which paths.** :data:`PROTECTED_PATHS`, relative to the workspace root. Only
the top level is covered (a nested repository's ``.git/hooks`` is not), and only
paths that exist when the container is created: a mount needs an existing source, and
creating empty placeholders in the user's project would change it (an empty
``.git/config`` makes a directory look like a broken repository). Something created
later (a new ``.envrc``, a fresh ``.vscode/``) is writable in the container; the
policy engine's always-ask rule still covers the tools' writes to it. The container is
recreated, and the paths scanned again, whenever the set changes (not while the
agent's processes run in it, such as a goal's background job: then at the first
start that finds it idle; see ``DockerBackend.ensure_running``).

**Parents are anchored.** ``rename(2)`` refuses to move a mount point, but not the
directory that holds one: ``mv .git .old`` would carry the read-only mounts away and
leave a fresh, writable ``.git``. So every existing directory above a protected path
(``.git``, ``.github``, ``.agent``) is mounted onto itself, writable. A ``.git`` that
is a *file* (worktree or submodule checkout) is mounted read-only itself. Git's
indirection files (``.git/commondir``, ``.git/modules/*``, config includes) are not
covered by any mount; see ``docs/SECURITY.md``.

**What is never mounted.** A path is only mounted if it and every directory above it
is a plain directory or file *on the host*: no symbolic link, junction or other reparse
point. Docker resolves a bind-mount source on the host, so mounting a link the
project (or the agent) planted, such as ``.vscode -> /home/me/.ssh``, would put
whatever it points at into the container. Such a path is skipped, not followed.

**Approved writes.** A read-only mount cannot tell an approved write from an
unapproved one. :func:`write_host_file` is the harness-side path for the backend's
own ``put_file``, which the file tools only call after the policy engine let the
write through (for these paths: after a person approved the exact content). It
writes on the host, refuses to go through a link at any level and, for a file that is
itself a mount (``.git/config``), rewrites it in place so the container's mount sees
the new content.

**Limits.** These are documented in ``docs/SECURITY.md``. The important one: on a
case-insensitive host file system (Windows and macOS by default) a different
spelling of the same name (``.VSCODE``, the short name ``VSCODE~1``) is a separate
path inside the container that the mount does not cover, but reaches the same host
directory. On those hosts the mounts stop accidents and naive attempts, not a model
that is looking for a way around them.
"""

import os
import secrets
import stat
import sys
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Final

from atrox.core.errors import SandboxError

__all__ = [
    "GIT_FILE",
    "HOST_EXECUTED_PATHS",
    "MEMORY_DIRS",
    "MEMORY_PATHS",
    "PROTECTED_PATHS",
    "ProtectedPath",
    "find_protected_paths",
    "is_protected",
    "prepare_memory_dirs",
    "write_host_file",
]

HOST_EXECUTED_PATHS: Final[tuple[str, ...]] = (
    # git: hooks run on commit, checkout, merge...; config can name programs
    # (core.hooksPath, core.fsmonitor, core.sshCommand, aliases, filters).
    ".git/hooks",
    ".git/config",
    ".husky",
    ".pre-commit-config.yaml",
    # CI: runs with the repository's secrets once pushed.
    ".github/workflows",
    ".github/actions",
    # Editors and dev containers: tasks, launch configurations, settings that name
    # programs, `initializeCommand` (runs on the host).
    ".vscode",
    ".idea",
    ".devcontainer",
    ".devcontainer.json",
    # direnv runs .envrc when the user enters the directory.
    ".envrc",
    # Agent and MCP configuration: hooks, MCP servers and permissions of ATROX and
    # other harnesses the user may open the project with.
    ".atrox",
    ".mcp.json",
    ".claude",
    ".cursor",
)
"""Paths (relative to the workspace root) mounted read-only while guardrails are on.

A subset of what ``atrox.safety.paths`` treats as host-executed: the policy engine
also covers nested copies and more CI systems, which a fixed list of mounts cannot."""

MEMORY_PATHS: Final[tuple[str, ...]] = (
    ".agent/MEMORY.md",
    ".agent/notes",
    ".agent/inbox",
    ".agent/log",
    ".agent/progress.md",
    ".agent/goals",
)
"""The memory files ATROX writes on the host (``atrox.memory``) and the goal files
(``atrox.goals``); read-only in the container while guardrails are on."""

PROTECTED_PATHS: Final[tuple[str, ...]] = HOST_EXECUTED_PATHS + MEMORY_PATHS
"""Everything mounted read-only while guardrails are on."""

GIT_FILE: Final[str] = ".git"
"""Mounted read-only as well when it is a *file* (a worktree or submodule checkout)."""

MEMORY_DIRS: Final[tuple[str, ...]] = (
    ".agent/notes",
    ".agent/inbox",
    ".agent/log",
    ".agent/goals",
)
"""Memory directories created on the host before the scan, so that they are mounted
even in a fresh project (``.agent/`` belongs to ATROX)."""

_REPARSE_POINT: Final[int] = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT; 0 off Windows
_O_NOFOLLOW: Final[int] = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY: Final[int] = getattr(os, "O_DIRECTORY", 0)
_O_BINARY: Final[int] = getattr(os, "O_BINARY", 0)
_NEW_DIR_MODE: Final[int] = 0o777  # the umask applies
_NEW_FILE_MODE: Final[int] = 0o666  # the umask applies


@dataclass(frozen=True, slots=True)
class ProtectedPath:
    """One host-executed path found in a workspace.

    Attributes:
        relative: The path relative to the workspace root, with ``/`` separators.
        source: The path on the host.
        is_dir: Whether it is a directory (else a regular file).
        read_only: ``True`` for a protected path. ``False`` for a directory that
            only *contains* one (``.git``, ``.github``, ``.agent``): it is mounted
            onto itself, writable, so that it cannot be renamed or replaced, which
            would carry the read-only mount away with it.
    """

    relative: str
    source: Path
    is_dir: bool
    read_only: bool = True

    @property
    def target(self) -> PurePosixPath:
        """Where it is mounted in the container."""
        return PurePosixPath("/workspace", self.relative)


def _is_link(info: os.stat_result) -> bool:
    """Whether ``lstat`` saw a symbolic link, a junction or another reparse point."""
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & _REPARSE_POINT)


def _plain_kind(root: Path, relative: str) -> bool | None:
    """Return ``True`` for a plain directory, ``False`` for a plain file, else ``None``.

    "Plain" means that neither the path nor any directory between it and ``root`` is
    a link or reparse point.
    """
    current = root
    parts = relative.split("/")
    for index, name in enumerate(parts):
        current /= name
        try:
            info = os.lstat(current)
        except OSError:
            return None
        if _is_link(info):
            return None
        last = index == len(parts) - 1
        if stat.S_ISDIR(info.st_mode):
            if last:
                return True
            continue
        if last and stat.S_ISREG(info.st_mode):
            return False
        return None
    return None


def find_protected_paths(workspace: Path) -> tuple[ProtectedPath, ...]:
    """Return the protected paths that exist in ``workspace`` and can be mounted.

    Paths that are missing, or are (or lie below) a link or reparse point, are left
    out; see the module docstring for why.

    Args:
        workspace: The resolved host workspace directory.
    """
    found: list[ProtectedPath] = []
    anchors: list[str] = []

    def add(relative: str, *, is_dir: bool, read_only: bool) -> None:
        source = workspace.joinpath(*relative.split("/"))
        found.append(ProtectedPath(relative, source, is_dir=is_dir, read_only=read_only))

    if _plain_kind(workspace, GIT_FILE) is False:
        # A worktree or submodule checkout: `.git` is a file naming the git
        # directory, and rewriting it points host git at a directory of the
        # agent's choosing.
        add(GIT_FILE, is_dir=False, read_only=True)
    for relative in PROTECTED_PATHS:
        parts = relative.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            if parent not in anchors and _plain_kind(workspace, parent) is True:
                anchors.append(parent)
        kind = _plain_kind(workspace, relative)
        if kind is not None:
            add(relative, is_dir=kind, read_only=True)
    for parent in anchors:
        add(parent, is_dir=True, read_only=False)
    return tuple(found)


def prepare_memory_dirs(workspace: Path) -> None:
    """Create the memory directories on the host if they are missing.

    Nothing is created through a link: a missing directory is only made when every
    directory above it is plain.
    """
    for relative in MEMORY_DIRS:
        parent = relative.rsplit("/", 1)[0]
        target = workspace.joinpath(*relative.split("/"))
        if _plain_kind(workspace, relative) is not None:
            continue
        with suppress(OSError):
            if not (workspace / parent).exists():
                (workspace / parent).mkdir()
            if _plain_kind(workspace, parent) is True and not os.path.lexists(target):
                target.mkdir()


def is_protected(relative: PurePosixPath) -> bool:
    """Whether a workspace-relative path is, or lies below, one of :data:`PROTECTED_PATHS`.

    ``.git`` itself counts too: it is mounted read-only when it is a file.
    """
    parts = relative.parts
    if parts == (GIT_FILE,):
        return True
    for protected in PROTECTED_PATHS:
        prefix = tuple(protected.split("/"))
        if parts[: len(prefix)] == prefix:
            return True
    return False


def write_host_file(workspace: Path, relative: PurePosixPath, data: bytes) -> None:
    """Write ``data`` to ``workspace / relative`` on the host, never through a link.

    Missing parent directories are created. An existing file that is itself one of
    :data:`PROTECTED_PATHS` (a single-file mount such as ``.git/config``) is
    rewritten in place, so that a container which has it mounted sees the new
    content; anything else is written to a temporary name and renamed.

    Blocking; call it in a worker thread.

    Raises:
        SandboxError: If a component of the path is a link, reparse point or not a
            directory, the target is not a regular file, or the write fails.
    """
    parts = relative.parts
    if not parts or relative.is_absolute() or any(part in {"", ".", ".."} for part in parts):
        raise SandboxError(f"not a workspace-relative file path: {relative}")
    in_place = relative.as_posix() in (*PROTECTED_PATHS, GIT_FILE)
    try:
        if sys.platform != "win32" and os.open in os.supports_dir_fd:
            _write_posix(workspace, parts, data, in_place=in_place)
        else:
            _write_checked(workspace, parts, data, in_place=in_place)
    except OSError as exc:
        raise SandboxError(f"cannot write {relative} on the host: {exc}") from exc


def _write_posix(workspace: Path, parts: tuple[str, ...], data: bytes, *, in_place: bool) -> None:
    """Walk the path with directory descriptors and ``O_NOFOLLOW``: no race with links."""
    directory_flags = os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW
    fd = os.open(workspace, os.O_RDONLY | _O_DIRECTORY)
    try:
        for name in parts[:-1]:
            try:
                child = os.open(name, directory_flags, dir_fd=fd)
            except FileNotFoundError:
                os.mkdir(name, _NEW_DIR_MODE, dir_fd=fd)
                child = os.open(name, directory_flags, dir_fd=fd)
            os.close(fd)
            fd = child
        name = parts[-1]
        try:
            info: os.stat_result | None = os.stat(name, dir_fd=fd, follow_symlinks=False)
        except FileNotFoundError:
            info = None
        if info is not None and not stat.S_ISREG(info.st_mode):
            raise SandboxError(f"{'/'.join(parts)} is not a regular file")
        if in_place and info is not None:
            _write_all(os.open(name, os.O_WRONLY | os.O_TRUNC | _O_NOFOLLOW, dir_fd=fd), data)
            return
        mode = stat.S_IMODE(info.st_mode) if info is not None else _NEW_FILE_MODE
        temporary = f".{name}.atrox-tmp.{secrets.token_hex(6)}"
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW
        try:
            _write_all(os.open(temporary, flags, mode, dir_fd=fd), data)
            os.replace(temporary, name, src_dir_fd=fd, dst_dir_fd=fd)
        except BaseException:
            with suppress(OSError):
                os.unlink(temporary, dir_fd=fd)
            raise
    finally:
        os.close(fd)


def _write_checked(workspace: Path, parts: tuple[str, ...], data: bytes, *, in_place: bool) -> None:
    """Check every component with ``lstat``, then write (Windows: no ``dir_fd``).

    A link swapped in between the check and the write is not seen. Inside a Docker
    Desktop container on Windows the agent can only create WSL-style links, which
    Windows programs do not follow, so the race gives it nothing.
    """
    current = workspace
    for name in parts[:-1]:
        current /= name
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            os.mkdir(current, _NEW_DIR_MODE)
            info = os.lstat(current)
        if _is_link(info) or not stat.S_ISDIR(info.st_mode):
            shown = current.relative_to(workspace).as_posix()
            raise SandboxError(f"{shown} is not a plain directory")
    target = current / parts[-1]
    try:
        existing: os.stat_result | None = os.lstat(target)
    except FileNotFoundError:
        existing = None
    if existing is not None and (_is_link(existing) or not stat.S_ISREG(existing.st_mode)):
        raise SandboxError(f"{'/'.join(parts)} is not a regular file")
    if in_place and existing is not None:
        _write_all(os.open(target, os.O_WRONLY | os.O_TRUNC | _O_BINARY), data)
        return
    temporary = target.with_name(f".{target.name}.atrox-tmp.{secrets.token_hex(6)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_BINARY
    mode = stat.S_IMODE(existing.st_mode) if existing is not None else _NEW_FILE_MODE
    try:
        _write_all(os.open(temporary, flags, mode), data)
        os.replace(temporary, target)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary)
        raise


def _write_all(fd: int, data: bytes) -> None:
    """Write everything to ``fd``, flush it to disk and close it."""
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
