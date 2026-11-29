"""Where the files the host runs are in a workspace: the host-executed part of the manifest.

:mod:`atrox.safety.integrity` keeps a manifest of files that must not change behind
the harness's back. This module finds the *host-executed* ones, which tools on the
host run or obey without asking (``docs/SECURITY.md``):

* **git**, for every git directory found: ``config``, ``config.worktree``,
  ``commondir``, ``gitdir`` and the hooks (``hooks/**`` except ``*.sample``, which
  git never runs). Git directories are found the way git finds them: ``.git`` at the
  root and in nested directories (a directory, a symbolic link to one, or a
  ``gitdir:`` file, which is tracked itself), the target of every ``commondir``,
  ``modules/**`` (submodules) and ``worktrees/*`` (only ``commondir`` and
  ``config.worktree`` there). The targets of ``include.path`` and
  ``includeIf.*.path`` in those config files are tracked too, transitively.
* ``.vscode/``, ``.github/workflows/``, ``.github/actions/``, ``.claude/``,
  ``.codex/``, ``.cursor/``, ``.husky/``, ``.devcontainer/`` (whole trees), and the
  files ``.envrc``, ``.mcp.json``, ``.devcontainer.json``,
  ``.pre-commit-config.yaml`` at the root;
* the scripts configured hooks run (passed in, persisted in the manifest).

**Names are compared case-insensitively on every host**, after removing trailing
dots and spaces and zero-width characters, because on Windows and macOS ``.VSCODE``
written in the container *is* the host's ``.vscode``. Listing a directory on the host
gives each entry's stored name, so 8.3 short names (``VSCODE~1``) never appear. On a
case-sensitive host a ``.VSCODE`` is tracked too; nothing runs it, and nothing
legitimate creates it.

**Links are not followed out of the workspace.** A path that is a link is recorded as
a link. A pointer git follows (a ``gitdir:`` file, ``commondir``, an include, a
``.git`` link) is resolved on the host and followed only when its real location is
inside the workspace; a pointer to elsewhere is still tracked as a file, so changing
it is seen.

**Bounded** (``docs/SECURITY.md``): :data:`MAX_GIT_DIRS` git directories,
:data:`MAX_INCLUDES` include targets (depth :data:`MAX_INCLUDE_DEPTH`, git's own
limit), config files read up to :data:`MAX_CONFIG_BYTES`, pointer files up to
:data:`MAX_POINTER_BYTES`, submodules :data:`MAX_MODULE_DEPTH` directories deep.
Trees are bounded by the caller (``integrity.MAX_TREE_ENTRIES``).
"""

import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

__all__ = [
    "HOST_DIRS",
    "HOST_FILES",
    "MAX_CONFIG_BYTES",
    "MAX_GIT_DIRS",
    "MAX_INCLUDES",
    "MAX_INCLUDE_DEPTH",
    "MAX_MODULE_DEPTH",
    "MAX_POINTER_BYTES",
    "Found",
    "Role",
    "Target",
    "find_targets",
    "inert_git_config",
    "name_key",
    "pointer_target",
    "resolve_inside",
]

HOST_DIRS: Final[tuple[str, ...]] = (
    ".vscode",
    ".github/workflows",
    ".github/actions",
    ".claude",
    ".codex",
    ".cursor",
    ".husky",
    ".devcontainer",
)
"""Directories at the workspace root whose whole tree is host-executed."""

HOST_FILES: Final[tuple[str, ...]] = (
    ".envrc",
    ".mcp.json",
    ".devcontainer.json",
    ".pre-commit-config.yaml",
)
"""Files at the workspace root that are host-executed."""

MAX_GIT_DIRS: Final[int] = 32
"""Most git directories tracked per workspace (the repository, submodules, worktrees)."""

MAX_INCLUDES: Final[int] = 64
"""Most ``include``/``includeIf`` targets tracked."""

MAX_INCLUDE_DEPTH: Final[int] = 10
"""How deep includes are followed (git stops at 10 as well)."""

MAX_CONFIG_BYTES: Final[int] = 1024 * 1024
"""Largest config file read for includes; a bigger one is tracked but not read."""

MAX_POINTER_BYTES: Final[int] = 4096
"""Largest ``gitdir:`` or ``commondir`` file read; a bigger one is tracked, not followed."""

MAX_MODULE_DEPTH: Final[int] = 4
"""How many directories deep ``modules/`` is searched for submodule git directories."""

Role = Literal["tree", "file", "hooks", "git-config", "git-pointer", "worktree-commondir"]
"""What a target is: a whole tree, a plain file, a hooks directory (``*.sample``
skipped), a git config file, a pointer git follows (``commondir``, a ``gitdir:``
file, ``gitdir``), or a worktree's ``commondir`` (normally back to its repository)."""

_IGNORABLE: Final[re.Pattern[str]] = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_SECTION: Final[re.Pattern[str]] = re.compile(
    r'^\s*\[\s*([A-Za-z0-9.-]+)(?:\s+"(.*)")?\s*\]\s*(.*)$'
)
_ASSIGN: Final[re.Pattern[str]] = re.compile(r"^\s*([A-Za-z][A-Za-z0-9-]*)\s*(?:=\s*(.*))?$")


@dataclass(frozen=True, slots=True)
class Target:
    """One host-executed path that exists in the workspace.

    Attributes:
        rel: The path relative to the workspace root, as stored on disk, ``/``
            separated.
        role: What it is (:data:`Role`).
        git_dir: For git files: the git directory (relative) it belongs to.
        via: The pointer that led here (a ``gitdir:`` file, ``commondir``, a
            ``.git`` link, the config that includes this file), if any. A file
            that became tracked only because a pointer changed may have existed
            before: undoing the pointer is what undoes the change.
    """

    rel: str
    role: Role
    git_dir: str = ""
    via: str = ""


def name_key(name: str) -> str:
    """Normalise one path component the way a case-insensitive host compares it."""
    cleaned = _IGNORABLE.sub("", name).split(":", 1)[0].lower().rstrip(" .")
    return cleaned or name.lower()


def _lstat(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except OSError:
        return None


def _is_link(info: os.stat_result) -> bool:
    attributes = getattr(info, "st_file_attributes", 0)
    return stat.S_ISLNK(info.st_mode) or bool(attributes & 0x400)


def _children(root: Path, parent: str, name: str) -> list[str]:
    """Every entry of ``parent`` whose name compares equal to ``name``."""
    directory = root / parent if parent else root
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return []
    want = name_key(name)
    prefix = f"{parent}/" if parent else ""
    return [f"{prefix}{entry}" for entry in names if name_key(entry) == want]


def _matches(root: Path, rel: str) -> list[str]:
    """Every on-disk spelling of the multi-component ``rel`` below real directories."""
    found = [""]
    for part in rel.split("/"):
        nxt: list[str] = []
        for parent in found:
            if parent:
                info = _lstat(root / parent)
                if info is None or _is_link(info) or not stat.S_ISDIR(info.st_mode):
                    continue
            nxt.extend(_children(root, parent, part))
        found = nxt
    return found


def resolve_inside(root: Path, base: Path, value: str) -> str | None:
    """Where ``value`` (a path git reads, relative to ``base``) really is, if inside ``root``.

    Links are resolved on the host; a location outside the workspace, a path that
    starts with ``~`` or one that cannot be resolved gives ``None``.
    """
    text = value.strip()
    if not text or text.startswith("~") or "\x00" in text:
        return None
    try:
        candidate = Path(text) if os.path.isabs(text) else base / text
        real = Path(os.path.realpath(candidate))
        top = Path(os.path.realpath(root))
        rel = real.relative_to(top)
    except (OSError, ValueError):
        return None
    text = rel.as_posix()
    return None if text in ("", ".") else text


def _read_small(path: Path, limit: int) -> str | None:
    info = _lstat(path)
    if info is None or not stat.S_ISREG(info.st_mode) or _is_link(info) or info.st_size > limit:
        return None
    try:
        return path.read_bytes().decode("utf-8", "replace")
    except OSError:
        return None


def _includes(text: str) -> list[str]:
    """The ``path`` values of ``[include]`` and ``[includeIf "..."]`` sections."""
    found: list[str] = []
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        header = _SECTION.match(line)
        if header is not None:
            section = header.group(1).lower()
            line = header.group(3).strip()
            if not line:
                continue
        if section not in ("include", "includeif"):
            continue
        assign = _ASSIGN.match(line)
        if assign is None or assign.group(1).lower() != "path" or assign.group(2) is None:
            continue
        value = _strip_comment(assign.group(2))
        if value:
            found.append(value)
    return found


def _strip_comment(value: str) -> str:
    out: list[str] = []
    quoted = False
    escaped = False
    for char in value:
        if escaped:
            out.append(char)
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char in "#;" and not quoted:
            break
        else:
            out.append(char)
    return "".join(out).strip()


# Keys a freshly created config (`git init`, `git clone`, `git submodule`, `git
# worktree`) holds; none makes git run a program. Section names as `section` or
# `section.*` (any subsection).
_INERT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "core.repositoryformatversion",
        "core.filemode",
        "core.bare",
        "core.logallrefupdates",
        "core.ignorecase",
        "core.precomposeunicode",
        "core.symlinks",
        "core.autocrlf",
        "core.worktree",
        "extensions.objectformat",
        "extensions.worktreeconfig",
        "init.defaultbranch",
        "remote.*.url",
        "remote.*.fetch",
        "branch.*.remote",
        "branch.*.merge",
        "submodule.*.url",
        "submodule.*.active",
        "user.name",
        "user.email",
    }
)


def inert_git_config(data: bytes) -> bool:
    """Whether a git config holds only keys that make git run nothing (see ``_INERT_KEYS``).

    Used for a config that did not exist before: ``git init`` or ``git clone`` in
    the workspace writes one, and it is accepted when it is inert. A URL with a
    transport that runs a program (``ext::``) is not inert.
    """
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        header = _SECTION.match(line)
        if header is not None:
            name = header.group(1).lower()
            section = f"{name}.*" if header.group(2) is not None else name
            line = header.group(3).strip()
            if not line:
                continue
        assign = _ASSIGN.match(line)
        if assign is None or not section:
            return False
        if f"{section}.{assign.group(1).lower()}" not in _INERT_KEYS:
            return False
        value = _strip_comment(assign.group(2) or "")
        if "::" in value or value.startswith("!"):
            return False
    return True


def pointer_target(root: Path, rel: str) -> str | None:
    """Where the ``gitdir:`` file ``rel`` points, if it is one and that is in ``root``."""
    path = root / rel
    text = _read_small(path, MAX_POINTER_BYTES)
    if text is None or not text.lower().startswith("gitdir:"):
        return None
    return resolve_inside(root, path.parent, text[len("gitdir:") :].strip())


class _Finder:
    """Collects the targets of one workspace (one scan)."""

    def __init__(self, root: Path) -> None:
        self.root: Final[Path] = root
        self.targets: dict[str, Target] = {}
        self.git_dirs: dict[str, str] = {}  # git directory -> the pointer that led there
        self.includes = 0

    def add(self, rel: str, role: Role, git_dir: str = "", via: str = "") -> None:
        self.targets.setdefault(rel, Target(rel, role, git_dir, via))

    def files(self, parent: str, names: Iterable[str], role: Role, git_dir: str, via: str) -> None:
        for name in names:
            for rel in _children(self.root, parent, name):
                self.add(rel, role, git_dir, via)

    # --- git ----------------------------------------------------------------------

    def git_entry(self, rel: str) -> None:
        """A ``.git`` entry: a directory, a link to one, or a ``gitdir:`` file."""
        path = self.root / rel
        info = _lstat(path)
        if info is None:
            return
        if _is_link(info):
            self.add(rel, "git-pointer")
            try:
                link = os.readlink(path)
            except OSError:
                return
            target = resolve_inside(self.root, path.parent, link)
            if target is not None:
                self.git_dir(target, via=rel)
        elif stat.S_ISDIR(info.st_mode):
            self.git_dir(rel)
        elif stat.S_ISREG(info.st_mode):
            self.add(rel, "git-pointer")
            target = pointer_target(self.root, rel)
            if target is not None:
                self.git_dir(target, via=rel)

    def git_dir(self, rel: str, *, worktree: bool = False, via: str = "") -> None:
        """Track what git reads in the git directory ``rel`` (a real directory)."""
        if rel in self.git_dirs or len(self.git_dirs) >= MAX_GIT_DIRS:
            return
        info = _lstat(self.root / rel)
        if info is None or _is_link(info) or not stat.S_ISDIR(info.st_mode):
            return
        self.git_dirs[rel] = via
        if worktree:
            self.files(rel, ("config.worktree",), "git-config", rel, via)
            self.files(rel, ("commondir",), "worktree-commondir", rel, via)
        else:
            self.files(rel, ("config", "config.worktree"), "git-config", rel, via)
            self.files(rel, ("commondir", "gitdir"), "git-pointer", rel, via)
            self.files(rel, ("hooks",), "hooks", rel, via)
        for name in ("config", "config.worktree"):
            for config in _children(self.root, rel, name):
                self.config_includes(config, 0)
        self.common_dir(rel, via)
        if not worktree:
            for modules in _children(self.root, rel, "modules"):
                self.modules(modules, 0, via)
            for worktrees in _children(self.root, rel, "worktrees"):
                for name in self.subdirectories(worktrees):
                    self.git_dir(f"{worktrees}/{name}", worktree=True, via=via)

    def common_dir(self, rel: str, via: str) -> None:
        """Follow the ``commondir`` of the git directory ``rel``, if it has one."""
        for pointer in _children(self.root, rel, "commondir"):
            text = _read_small(self.root / pointer, MAX_POINTER_BYTES)
            if text is not None:
                target = resolve_inside(self.root, self.root / rel, text.strip())
                if target is not None:
                    self.git_dir(target, via=via or pointer)

    def modules(self, rel: str, depth: int, via: str) -> None:
        """Submodule git directories below ``modules/`` (names may contain ``/``)."""
        if depth >= MAX_MODULE_DEPTH:
            return
        for name in self.subdirectories(rel):
            child = f"{rel}/{name}"
            if _children(self.root, child, "config") or _children(self.root, child, "HEAD"):
                self.git_dir(child, via=via)
            else:
                self.modules(child, depth + 1, via)

    def subdirectories(self, rel: str) -> list[str]:
        """The real (not linked) subdirectories of ``rel``, by name."""
        info = _lstat(self.root / rel)
        if info is None or _is_link(info) or not stat.S_ISDIR(info.st_mode):
            return []
        try:
            names = sorted(os.listdir(self.root / rel))
        except OSError:
            return []
        out: list[str] = []
        for name in names:
            child = _lstat(self.root / rel / name)
            if child is not None and not _is_link(child) and stat.S_ISDIR(child.st_mode):
                out.append(name)
        return out

    def config_includes(self, rel: str, depth: int) -> None:
        """Track the files ``rel`` (a git config file) includes, transitively."""
        if depth >= MAX_INCLUDE_DEPTH:
            return
        path = self.root / rel
        text = _read_small(path, MAX_CONFIG_BYTES)
        if text is None:
            return
        for value in _includes(text):
            if self.includes >= MAX_INCLUDES:
                return
            target = resolve_inside(self.root, path.parent, value)
            if target is None or target in self.targets:
                continue
            self.includes += 1
            self.add(target, "git-config", "", rel)
            self.config_includes(target, depth + 1)


@dataclass(frozen=True, slots=True)
class Found:
    """The host-executed paths of one workspace.

    Attributes:
        targets: Every one that exists, by relative path.
        git_dirs: The git directories found (relative), each with the pointer
            that led there (empty when it was found in place).
    """

    targets: dict[str, Target]
    git_dirs: dict[str, str]


def find_targets(root: Path, *, nested_git: Sequence[str] = (), extra: Sequence[str] = ()) -> Found:
    """Every host-executed path that exists in ``root``.

    Args:
        root: The workspace on the host.
        nested_git: ``.git`` entries found below the root (the bounded walk of
            ``integrity``), relative.
        extra: More host-executed files (the scripts configured hooks run).
    """
    finder = _Finder(root)
    for rel in HOST_DIRS:
        if "/" in rel:
            # A link where the parent should be (`.github -> elsewhere`) is tracked.
            for parent in _children(root, "", rel.split("/", 1)[0]):
                info = _lstat(root / parent)
                if info is not None and _is_link(info):
                    finder.add(parent, "file")
        for found in _matches(root, rel):
            finder.add(found, "tree")
    for rel in HOST_FILES:
        for found in _matches(root, rel):
            finder.add(found, "file")
    for found in _children(root, "", ".git"):
        finder.git_entry(found)
    for rel in nested_git:
        finder.git_entry(rel)
    for rel in extra:
        clean = rel.replace("\\", "/").strip("/")
        if clean and ".." not in clean.split("/"):
            for found in _matches(root, clean):
                finder.add(found, "file")
    return Found(finder.targets, dict(finder.git_dirs))
