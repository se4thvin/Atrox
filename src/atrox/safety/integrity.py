"""Durable files: a host-side manifest of what they should hold, enforced at every step.

Some files in the workspace outlive the session and reach later ones as trusted
context: the memory (``.agent/notes/``, ``.agent/inbox/``, ``.agent/log/``,
``.agent/MEMORY.md``, ``.agent/progress.md``, and the goal files under
``.agent/goals/``) and the instructions (every
``AGENTS.md``, ``CLAUDE.md`` and ``GEMINI.md`` in the workspace, within the bounds
the instruction loader uses, plus ``.agents/skills/``, ``.claude/skills/`` and
``.atrox/``). The policy engine asks or denies before a tool writes them, but it
reads text, and ``git pull``, ``patch``, ``tar x``, a script, a planted link or a
job left running in the background change them without naming them.

**The manifest says what each file must hold** (kind, SHA-256, and up to a size the
bytes). It is kept on the host under the ATROX home, one per workspace
(:class:`IntegrityManifest`), out of reach of the sandbox, and it changes only

* when a **trusted writer writes through it**: the memory layer and the goal files
  hand it every write, which it runs and records byte for byte as one unit (it is
  the ``FileWitness`` of ``atrox.memory``), so a note a
  memory tool saved, the action log line the harness appended or the handoff it
  wrote are taken byte for byte - never "whatever is on disk now";
* when a **person approves an instruction change**, for the bytes they were shown;
* right after ``write``/``edit`` wrote an instruction file it named (the policy
  asked a person first, ``builtin.host-executed-file``), for that path only.

**Any other difference is a foreign change**, whenever it is seen (:class:`DurableFiles`):

* at **session start**, before anything is loaded into the prompt
  (:func:`check_at_start`): a change made since the manifest was last written - by
  a background job that outlived its session, or by hand - is undone for memory
  files; for instruction files it is undone when the previous session was tainted
  and kept otherwise (that is the user editing ``AGENTS.md``); both are reported;
* **before every tool runs** and **after every tool call**, and before a prompt is
  rebuilt (turn start, compaction): memory changes are undone at once, reported
  (``integrity.restored``), audited and taint the session (``tampering``);
  instruction changes are put before a person at the end of the tool step
  (``approval.requested``, kind ``file_change``, with a diff) and undone unless a
  person approves.

**Host-executed files** (``atrox.safety._hostexec``: git config and hooks with
everything git follows to find them, ``.vscode/``, ``.github/workflows/``,
``.claude/``, ``.envrc``, ``.mcp.json``, the hook scripts...) are in the manifest
too, and a change to one is taken only

* after a tool call the policy gate allowed although ``builtin.host-executed-file``
  applied (``PolicyGate.approved_host_write``: a person approved it, or the user's
  own configuration lifted the rule), for the bytes on disk after that call;
* or when it is git's own bookkeeping (``_benign``: an inert new config, a new
  worktree's ``commondir``, a new ``gitdir:`` file into ``modules/``).

Any other change is undone at once (in place, so a read-only bind mount of the
file sees it), its rejected version kept in the manifest's ``quarantine/``,
reported (``integrity.restored``), audited, and it taints the session. A file that
is tracked only because a pointer changed (``Target.via``) is left alone: undoing
the pointer untracks it. **Between sessions** the instruction rule applies (taken as
the user's edit) unless :attr:`IntegrityManifest.unsettled` says an agent may have
made the change: a tainted previous session, another session running, one that did
not end cleanly or left background jobs running (:meth:`IntegrityManifest.open_session`,
:meth:`IntegrityManifest.close_session`).

With guardrails off nothing is enforced: the manifest follows the disk, and a
host-executed change is reported (``integrity.changed``) and audited.

**Witnessed writes are never undone** by any holder of the manifest (another
session, a goal's work sessions, a TUI following a goal, a CLI supervisor in another
process). A trusted writer's write and its record are one unit under
``manifest.lock`` (intent, write, commit: :class:`WitnessedWriteState`). A check
scans without the lock, then holds it for the compare and the undo, over a scan
that the manifest's generation proves current (:func:`_verified`), so it sees a
witnessed write either not begun or recorded. A writer that dies at any step
leaves an intent that the next holder settles against the disk: the intended
bytes are taken, anything else keeps the old record. A tool call approved to write
host-executed files is covered, while it runs, by a grant of its own paths
(:meth:`DurableFiles.before_run`, :class:`GrantState`): other holders leave those
paths to it, and drop the grant when its holder died. A grant covers paths, not
bytes: what lands on a granted path while the call runs is the call's.

Limits: changes are seen, not prevented, and only at those points; a file bigger
than :data:`MAX_KEPT_BYTES` is watched by its hash only and cannot be restored
(``integrity.unrestorable``, and the session is tainted). Host-executed scans are
bounded (:data:`MAX_TREE_ENTRIES`, :data:`MAX_HASH_SECONDS` and the caps of
``_hostexec``; ``docs/SECURITY.md``) and fail closed: a scan that reached a cap or
met a pointer it cannot read like git is reported (``integrity.unverifiable``), and
host-executed writes then need a person (``PolicyGate.require_person_for_host_writes``;
the session is not tainted for it). An approval covers
the protected paths it named (``Finding.paths``), not everything its call changed.
Read-only mounts of these paths in the container are the complementary wall
(sandbox hardening).
"""

import asyncio
import contextlib
import difflib
import fnmatch
import hashlib
import json
import os
import posixpath
import secrets
import shutil
import stat
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal

from atrox.core import (
    IdGenerator,
    StateMachine,
    atomic_write_bytes,
    canonical_json,
    extended_path,
)
from atrox.core.errors import LockTimeout, SafetyError
from atrox.core.fsutil import write_in_place_text
from atrox.events import ApprovalRequested, ApprovalResolved, ErrorEvent, EventBus, WarningEvent
from atrox.safety import _hostexec
from atrox.safety._hostexec import (
    Found,
    Target,
    find_targets,
    inert_git_config,
    name_key,
    pointer_target,
    read_pointer,
)
from atrox.safety._lock import LOCK_POLL_S, FileLock
from atrox.safety.audit import Actor, AuditLog
from atrox.safety.paths import host_executed, path_components, path_pieces
from atrox.safety.policy import PolicyGate
from atrox.safety.quarantine import MAX_QUARANTINED, Quarantine, QuarantinedFile
from atrox.safety.rules import DEFAULT_SHELL_TOOLS, Action, Effect
from atrox.safety.taint import TaintKind, TaintSource, TaintTracker

__all__ = [
    "FILE_CHANGE_KIND",
    "GRANT_TRANSITIONS",
    "INSTRUCTION_NAMES",
    "INSTRUCTION_PATHS",
    "MAX_HASH_SECONDS",
    "MAX_KEPT_BYTES",
    "MAX_NESTED_DIRECTORIES",
    "MAX_QUARANTINED",
    "MAX_TREE_ENTRIES",
    "MEMORY_PATHS",
    "SESSION_LEASE_TRANSITIONS",
    "WITNESSED_WRITE_TRANSITIONS",
    "DurableFiles",
    "GrantState",
    "IntegrityManifest",
    "ScanLimits",
    "SessionLeaseState",
    "StartReport",
    "WitnessedWriteState",
    "check_at_start",
    "new_grant",
    "new_session_lease",
    "new_witnessed_write",
    "restore_quarantined",
]

MEMORY_PATHS: Final[tuple[str, ...]] = (
    ".agent/notes",
    ".agent/inbox",
    ".agent/log",
    ".agent/MEMORY.md",
    ".agent/progress.md",
    # Goal definitions: the supervisor keeps a pristine copy and runs only that, but
    # the workspace copy is what the agent reads (atrox.goals.store).
    ".agent/goals",
)
"""Workspace paths of the protected memory (files or whole directories)."""

INSTRUCTION_PATHS: Final[tuple[str, ...]] = (".agents/skills", ".claude/skills", ".atrox")
"""Workspace directories of instructions a later session loads (skills, project config)."""

INSTRUCTION_NAMES: Final[tuple[str, ...]] = ("AGENTS.md", "CLAUDE.md", "GEMINI.md")
"""Instruction file names, watched at the root and in nested directories."""

FILE_CHANGE_KIND: Final[str] = "file_change"
"""The policy action kind (and ``approval.requested`` kind) of an instruction change."""

MAX_KEPT_BYTES: Final[int] = 8 * 1024 * 1024
"""Largest file whose bytes are kept for a restore; bigger ones are hashed only."""

MAX_TREE_ENTRIES: Final[int] = 512
"""Most entries tracked one by one in a host-executed tree (``.vscode/``, a hooks
directory). A bigger tree is tracked as a whole ("capped"): growing past the cap is
a change, a change inside a capped tree is not seen."""

MAX_HASH_SECONDS: Final[float] = 5.0
"""How long one scan may spend hashing host-executed files. They are hashed
completely; a file the budget does not cover is unverifiable and the check fails
closed (``integrity.unverifiable``)."""

_FORMAT: Final[int] = 1
_WRITE_LOCK: Final[str] = "manifest.lock"
_WRITE_LOCK_WAIT_S: Final[float] = 30.0
"""How long a change of the manifest waits for another holder to finish its own."""
_GENERATION: Final[str] = "generation"
"""The manifest generation's high-water mark, beside ``manifest.json``."""
_HOLDERS: Final[str] = "holders"
"""Where the holders of open grants keep their liveness locks (``<token>.lock``)."""
_OPTIMISTIC_SCANS: Final[int] = 3
"""How often a check scans without the lock before it scans holding it (see
:func:`_verified`): a scan is retried only when a witnessed write landed meanwhile."""
_NESTED_DEPTH: Final[int] = 5
MAX_NESTED_DIRECTORIES: Final[int] = 5000
"""How many directories are searched for nested repositories and instruction files."""
# The directories the instruction loader does not enter (``atrox.extensions.instructions``).
_SKIPPED: Final[frozenset[str]] = frozenset(
    {"node_modules", "__pycache__", "venv", "vendor", "dist", "build", "target"}
)
# Dot-directories not searched for nested repositories: git's own, and tool caches
# that hold thousands of directories (a limit, see docs/SECURITY.md).
_SKIPPED_DOT: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".gradle",
        ".next",
        ".nuxt",
        ".terraform",
        ".agent",
    }
)
_EDIT_TOOLS: Final[frozenset[str]] = frozenset({"write", "edit"})
_DIFF_CHARS: Final[int] = 4000
_CHUNK: Final[int] = 1024 * 1024
_EXECUTABLE: Final[str] = "+x"
_POSIX: Final[bool] = os.name != "nt"

Kind = Literal["file", "link", "other"]


@dataclass(frozen=True, slots=True)
class _Entry:
    kind: Kind
    digest: str
    data: bytes | None = field(default=None, compare=False)


def _entry_of(data: bytes, kind: Kind = "file") -> _Entry:
    kept = data if len(data) <= MAX_KEPT_BYTES else None
    return _Entry(kind, hashlib.sha256(data).hexdigest(), kept)


Snapshot = dict[str, _Entry]
_UNHASHED: Final[_Entry] = _Entry("other", "unhashed")


# --- what is protected ----------------------------------------------------------------------


def _lower(path: str) -> str:
    return path.lower()


def _is_memory(rel: str) -> bool:
    low = _lower(rel)
    if low == ".agent":  # the directory itself, replaced by a link or a file
        return True
    return any(low == p.lower() or low.startswith(p.lower() + "/") for p in MEMORY_PATHS)


def _is_instruction(rel: str) -> bool:
    low = _lower(rel)
    if low in (".agents", ".claude"):
        return True
    if PurePosixPath(rel).name.lower() in {n.lower() for n in INSTRUCTION_NAMES}:
        return True
    return any(low == p.lower() or low.startswith(p.lower() + "/") for p in INSTRUCTION_PATHS)


# The memory layer's lock files: empty, never read as content (``atrox.memory.locking``).
_LOCK_FILES: Final[frozenset[str]] = frozenset(
    {".agent/log/write.lock", ".agent/log/progress.lock"}
)


def _protected(rel: str) -> bool:
    return _is_memory(rel) or _is_instruction(rel)


Group = Literal["memory", "instruction", "host"]


def _group(rel: str) -> Group:
    """Which rules apply to a protected path: memory first, then instructions."""
    if _is_memory(rel):
        return "memory"
    if _is_instruction(rel):
        return "instruction"
    return "host"


@dataclass(frozen=True, slots=True)
class ScanLimits:
    """The caps of one integrity scan; reaching any of them makes it unverifiable.

    Set by the user only (``[integrity]`` in the user's configuration, never a
    project file): a larger budget for a monorepo costs time at every step.

    Attributes:
        tree_entries: Entries tracked one by one in a host-executed tree.
        hash_seconds: Time one scan may spend hashing host-executed files.
        git_dirs: Git directories tracked.
        includes: ``include``/``includeIf`` targets tracked.
        nested_directories: Directories searched for nested repositories.
    """

    tree_entries: int
    hash_seconds: float
    git_dirs: int
    includes: int
    nested_directories: int

    @classmethod
    def default(cls) -> "ScanLimits":
        """The built-in caps (:data:`MAX_TREE_ENTRIES`, :data:`MAX_HASH_SECONDS` ...)."""
        return cls(
            tree_entries=MAX_TREE_ENTRIES,
            hash_seconds=MAX_HASH_SECONDS,
            git_dirs=_hostexec.MAX_GIT_DIRS,
            includes=_hostexec.MAX_INCLUDES,
            nested_directories=MAX_NESTED_DIRECTORIES,
        )


@dataclass(frozen=True, slots=True)
class _Scan:
    """One look at the protected files: their content and where the host ones came from."""

    files: Snapshot
    found: Found = field(default_factory=lambda: Found({}, {}))
    problems: tuple[str, ...] = ()


class _Budget:
    """How long one scan may spend hashing host-executed files (``ScanLimits``)."""

    def __init__(self, seconds: float) -> None:
        self.seconds: Final[float] = seconds
        self.deadline: Final[float] = time.monotonic() + seconds
        self.problems: list[str] = []

    def spent(self) -> bool:
        return time.monotonic() > self.deadline

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)


def _scan(root: Path, tracked: Sequence[str] = (), expected: Snapshot | None = None) -> Snapshot:
    """Read every protected file of ``root`` (links are recorded, never followed)."""
    return _scan_all(root, tracked, expected).files


def _scan_all(
    root: Path,
    tracked: Sequence[str] = (),
    expected: Snapshot | None = None,
    known_git: Sequence[str] = (),
    limits: "ScanLimits | None" = None,
) -> _Scan:
    """Read the memory, instruction and host-executed files of ``root``.

    Args:
        root: The workspace.
        tracked: More host-executed files (hook scripts).
        expected: The manifest: every path in it is read as well, so a file that is
            no longer found by the walk (a cap, a pointer that moved) but is still
            there is not taken for deleted.
        known_git: Git directories found before; scanned first.
        limits: The caps (:meth:`ScanLimits.default` when ``None``).

    Returns:
        The files, where the host-executed ones came from, and every reason the
        scan may have missed something (a cap reached, a pointer that cannot be
        read with confidence, the hashing time budget spent).
    """
    found: Snapshot = {}
    caps = limits if limits is not None else ScanLimits.default()
    budget = _Budget(caps.hash_seconds)
    for top in (*MEMORY_PATHS, *INSTRUCTION_PATHS):
        if _real_parents_present(root, top, found):
            _walk(root, top, found)
    instructions, gits, complete = _nested(root, caps.nested_directories)
    if not complete:
        budget.problem(
            f"more than {caps.nested_directories} directories to search for repositories"
        )
    for rel in instructions:
        _walk(root, rel, found)
    host = find_targets(
        root,
        nested_git=gits,
        extra=tracked,
        known_git=known_git,
        max_git_dirs=caps.git_dirs,
        max_includes=caps.includes,
    )
    for target in host.targets.values():
        _walk_host(root, target, found, budget, caps.tree_entries)
    for rel in expected or {}:
        if rel not in found and _real_parents_present(root, rel, {}):
            is_host = _group(rel) == "host"
            _walk(root, rel, found, host=is_host, budget=budget if is_host else None)
    for rel, entry in list(found.items()):
        if entry == _UNHASHED and expected is not None and rel in expected:
            # Not read in time: unknown, not changed (the budget reports it).
            found[rel] = expected[rel]
    return _Scan(found, host, (*host.problems, *budget.problems))


def _walk_host(
    root: Path, target: Target, found: Snapshot, budget: _Budget, tree_entries: int
) -> None:
    """Read one host-executed target; a tree bigger than the cap is one entry."""
    if target.role not in ("tree", "hooks"):
        _walk(root, target.rel, found, host=True, budget=budget)
        return
    tree: Snapshot = {}
    _walk(
        root,
        target.rel,
        tree,
        host=True,
        samples=target.role == "hooks",
        limit=tree_entries,
        budget=budget,
    )
    if len(tree) > tree_entries:
        found[target.rel] = _Entry("other", "capped")
        budget.problem(f"{target.rel} holds more than {tree_entries} entries")
        return
    for rel, entry in tree.items():
        found.setdefault(rel, entry)


def _real_parents_present(root: Path, rel: str, found: Snapshot) -> bool:
    """Whether every directory above ``rel`` is a real directory; records a link as found."""
    parts = rel.split("/")
    for end in range(1, len(parts)):
        parent = "/".join(parts[:end])
        try:
            info = os.lstat(root / parent)
        except OSError:
            return False
        if stat.S_ISLNK(info.st_mode):
            found[parent] = _link(root / parent)
            return False
        if not stat.S_ISDIR(info.st_mode):
            return False
    return True


def _link(path: Path) -> _Entry:
    target = os.readlink(path).encode("utf-8", "surrogateescape")
    return _Entry("link", hashlib.sha256(b"link:" + target).hexdigest(), target)


def _walk(  # noqa: PLR0913 - how one path is read
    root: Path,
    rel: str,
    found: Snapshot,
    *,
    host: bool = False,
    samples: bool = False,
    limit: int | None = None,
    budget: _Budget | None = None,
) -> None:
    """Record ``rel`` (recursively) in ``found``.

    Args:
        root: The workspace.
        rel: The path to read.
        found: Where entries go.
        host: A host-executed path: the executable bit counts.
        samples: Skip ``*.sample`` files (git's inert hook examples).
        limit: Stop once ``found`` holds more entries than this.
        budget: The hashing time budget of the scan; a file it does not cover is
            recorded as unhashed and the budget reports it.
    """
    if rel.lower() in _LOCK_FILES or (limit is not None and len(found) > limit):
        return
    if samples and name_key(PurePosixPath(rel).name).endswith(".sample"):
        return
    path = root / rel
    try:
        info = os.lstat(path)
    except OSError:
        return
    mode = info.st_mode
    if stat.S_ISLNK(mode):
        found[rel] = _link(path)
    elif stat.S_ISDIR(mode):
        try:
            names = sorted(os.listdir(path))
        except OSError:
            found[rel] = _Entry("other", "unreadable")
            return
        for name in names:
            _walk(
                root,
                f"{rel}/{name}",
                found,
                host=host,
                samples=samples,
                limit=limit,
                budget=budget,
            )
    elif stat.S_ISREG(mode):
        found[rel] = _read(path, info, host=host, budget=budget, rel=rel)
    else:
        found[rel] = _Entry("other", f"mode:{stat.S_IFMT(mode)}")


def _read(
    path: Path,
    info: os.stat_result,
    *,
    host: bool = False,
    budget: _Budget | None = None,
    rel: str = "",
) -> _Entry:
    """Hash a file completely; with a ``budget``, stop when its time is spent."""
    size = info.st_size
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    keep = size <= MAX_KEPT_BYTES
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(_CHUNK):
                if budget is not None and budget.spent():
                    budget.problem(f"hashing ran out of time ({budget.seconds:g} s) at {rel}")
                    return _UNHASHED
                digest.update(chunk)
                if keep:
                    chunks.append(chunk)
    except OSError:
        return _Entry("other", "unreadable")
    # The executable bit decides whether git runs a hook (POSIX hosts only).
    suffix = _EXECUTABLE if host and _POSIX and info.st_mode & stat.S_IXUSR else ""
    return _Entry("file", digest.hexdigest() + suffix, b"".join(chunks) if keep else None)


def _nested(root: Path, max_directories: int) -> tuple[list[str], list[str], bool]:
    """Instruction files and ``.git`` entries in nested directories (bounded walk).

    Dot-directories are searched for ``.git`` entries only (an editor opens a
    repository in ``.cache/x`` too; the instruction loader does not look there),
    except git's own and the tool caches of :data:`_SKIPPED_DOT`.

    Returns:
        The instruction files (at the root too), the ``.git`` entries below the
        root (the root's own is found by ``find_targets``), and whether the walk
        got through every directory (``False``: ``max_directories`` hit).
    """
    instructions: list[str] = []
    gits: list[str] = []
    queue: deque[tuple[Path, str, int, bool]] = deque([(root, "", 0, False)])
    scanned = 0
    wanted = {name.lower() for name in INSTRUCTION_NAMES}
    while queue:
        if scanned >= max_directories:
            return instructions, gits, False
        directory, prefix, depth, dotted = queue.popleft()
        scanned += 1
        try:
            with os.scandir(directory) as entries:
                listing = sorted(entries, key=lambda entry: entry.name)
        except OSError:
            continue
        for entry in listing:
            key = name_key(entry.name)
            if not dotted and entry.name.lower() in wanted:
                instructions.append(f"{prefix}{entry.name}")
                continue
            if key == ".git":
                if prefix:
                    gits.append(f"{prefix}{entry.name}")
                continue
            if depth >= _NESTED_DEPTH or entry.name in _SKIPPED or key in _SKIPPED_DOT:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    hidden = dotted or entry.name.startswith(".")
                    queue.append((Path(entry.path), f"{prefix}{entry.name}/", depth + 1, hidden))
            except OSError:
                continue
    return instructions, gits, True


def _changed(expected: Snapshot, current: Snapshot) -> list[str]:
    paths = expected.keys() | current.keys()
    return sorted(p for p in paths if expected.get(p) != current.get(p))


def _approved_keys(texts: Sequence[str]) -> tuple[str, ...]:
    """The normalised paths (or patterns) an approval named (``Finding.paths``).

    A text may be a path (``.git/config``, ``/workspace/.vscode/x``), a directory, a
    glob, or a piece of code or a redirection that names one: it is cut into
    pieces as the policy reads it, and each piece that names a host-executed path
    counts.
    """
    keys: list[str] = []
    for text in texts:
        for piece in path_pieces(text):
            parts = path_components(piece)
            if piece.replace("\\", "/").startswith("/workspace/"):
                parts = parts[1:]
            if not parts or parts[0] == "..":
                continue
            rel = "/".join(parts)
            # A protected name, or something file-like (a hook script's path).
            if host_executed(rel, directories=True) or len(parts) > 1 or "." in parts[-1]:
                keys.append(rel)
    return tuple(dict.fromkeys(keys))


def _is_approved(rel: str, found: Found, keys: tuple[str, ...]) -> bool:
    """Whether the change to ``rel`` lies under a path the approval named.

    An include target counts when the config that includes it was approved
    (``git config`` names ``.git/config``).
    """
    if not keys:
        return False
    key = "/".join(path_components(rel))
    for approved in keys:
        if key == approved or key.startswith(approved + "/") or fnmatch.fnmatchcase(key, approved):
            return True
    target = _target_of(found, rel)
    return target is not None and bool(target.via) and _is_approved(target.via, found, keys)


def _target_of(found: Found, rel: str) -> Target | None:
    """The host-executed target ``rel`` is, or lies in (a file in a hooks tree)."""
    parts = rel.split("/")
    for end in range(len(parts), 0, -1):
        target = found.targets.get("/".join(parts[:end]))
        if target is not None:
            return target
    return None


def _benign(  # noqa: PLR0911 - one answer per kind of file
    root: Path, rel: str, expected: Snapshot, scan: _Scan, changed: Sequence[str]
) -> bool | None:
    """Whether a change to the host-executed ``rel`` needs no undoing.

    Returns:
        ``True`` to take it: a file git writes itself when a repository, submodule
        or worktree is created (an inert new config, a new worktree's
        ``commondir`` back to its repository, a new ``gitdir:`` file that points
        into a git directory's ``modules/`` or ``worktrees/``, or nowhere in the
        workspace). ``None`` to leave it alone: a file that is tracked only
        because a pointer changed (``via``); undoing the pointer untracks it, and
        it may be an ordinary file that existed before. ``False`` otherwise.
    """
    target = _target_of(scan.found, rel)
    if target is None or rel in expected:
        return False
    if target.via and target.via in changed:
        return None
    entry = scan.files.get(rel)
    if entry is None or entry.kind != "file" or entry.data is None:
        return False
    if target.role == "git-config" and target.git_dir:
        return inert_git_config(entry.data)
    if target.role == "worktree-commondir":
        # `<repo>/worktrees/<name>/commondir` holds `../..`: back to `<repo>`.
        owner = posixpath.dirname(posixpath.dirname(target.git_dir))
        kind, where = read_pointer(root, rel, base=target.git_dir)
        return bool(owner) and kind == "inside" and where == owner
    if target.role == "git-pointer" and name_key(PurePosixPath(rel).name) == ".git":
        kind, pointed = pointer_target(root, rel)
        if kind == "outside":
            # A well-formed absolute path elsewhere (a container path such as
            # `/workspace/.git/worktrees/x`): host git finds nothing of the agent's.
            return True
        if kind == "malformed":
            return False  # what git would make of it is not known: foreign
        return any(
            pointed.startswith((f"{git}/modules/", f"{git}/worktrees/"))
            for git in scan.found.git_dirs
        )
    return False


# --- one witnessed write --------------------------------------------------------------------


class WitnessedWriteState(Enum):
    """The phases of one witnessed write (:meth:`IntegrityManifest.write` and the like).

    The whole lifecycle runs under ``manifest.lock``, so no verification (another
    session, a TUI, a CLI supervisor, whichever process) sees a phase between
    ``OPEN`` and a terminal state. The intent is the crash journal: a holder that
    finds one it did not open itself knows that its writer died while holding
    the lock, and resolves it against the disk (``IntegrityManifest._settle``).
    """

    OPEN = "open"
    """``manifest.lock`` is held; nothing is recorded, the file is untouched."""
    INTENDED = "intended"
    """The intent (path, expected bytes, generation) is durable in ``manifest.json``."""
    WRITTEN = "written"
    """The writer's own write returned; the record still holds the old bytes."""
    COMMITTED = "committed"
    """The record holds the written bytes and the intent is gone."""
    SETTLED = "settled"
    """The write raised; the intent was resolved against what is on disk."""


WITNESSED_WRITE_TRANSITIONS: Final[Mapping[WitnessedWriteState, frozenset[WitnessedWriteState]]] = {
    WitnessedWriteState.OPEN: frozenset({WitnessedWriteState.INTENDED}),
    WitnessedWriteState.INTENDED: frozenset(
        {WitnessedWriteState.WRITTEN, WitnessedWriteState.SETTLED}
    ),
    WitnessedWriteState.WRITTEN: frozenset({WitnessedWriteState.COMMITTED}),
    WitnessedWriteState.COMMITTED: frozenset(),
    WitnessedWriteState.SETTLED: frozenset(),
}
"""Legal moves of :class:`WitnessedWriteState`; a failure leaves the machine where it
is and the durable intent says what happened."""


def new_witnessed_write() -> StateMachine[WitnessedWriteState]:
    """A fresh machine for one witnessed write, in ``OPEN``."""
    return StateMachine(
        WitnessedWriteState.OPEN, WITNESSED_WRITE_TRANSITIONS, name="witnessed_write"
    )


class GrantState(Enum):
    """The lifecycle of one approved call's grant (:meth:`DurableFiles.before_run`).

    Opened right before the call runs; ended exactly once, whichever way the call
    ends: its check took the changes (``after_call``), or it ended without one
    (cancelled, abandoned, failed before it ran: ``end_call``; the turn or the
    session ended: ``verify``, ``IntegrityManifest.close_session``).
    """

    OPEN = "open"
    """Other holders' checks leave the call's approved paths to this session."""
    TAKEN = "taken"
    """The call's own check ran; what it changed under the approval was taken."""
    RELEASED = "released"
    """The call ended without its check; its changes are foreign like any other."""


GRANT_TRANSITIONS: Final[Mapping[GrantState, frozenset[GrantState]]] = {
    GrantState.OPEN: frozenset({GrantState.TAKEN, GrantState.RELEASED}),
    GrantState.TAKEN: frozenset(),
    GrantState.RELEASED: frozenset(),
}
"""Legal moves of :class:`GrantState`."""


def new_grant() -> StateMachine[GrantState]:
    """A fresh machine for one call's grant, in ``OPEN``."""
    return StateMachine(GrantState.OPEN, GRANT_TRANSITIONS, name="host_write_grant")


class SessionLeaseState(Enum):
    """The lifecycle of one holder's session lease (:meth:`IntegrityManifest.open_session`).

    The lease is ``<directory>/session.lock``: whoever holds it owns the session
    record in ``manifest.json`` (``{"id", "state": "running" | "ended", "jobs"}``),
    which mirrors ``HELD`` and ``RELEASED`` on disk for the next session's start.
    """

    IDLE = "idle"
    """:meth:`~IntegrityManifest.open_session` has not run yet; only the taint counts."""
    HELD = "held"
    """This object holds ``session.lock`` and owns the session record."""
    REFUSED = "refused"
    """Another session held the lock at the last ``open_session``; nothing was recorded."""
    RELEASED = "released"
    """:meth:`~IntegrityManifest.close_session` recorded the end and gave the lock back."""


SESSION_LEASE_TRANSITIONS: Final[Mapping[SessionLeaseState, frozenset[SessionLeaseState]]] = {
    SessionLeaseState.IDLE: frozenset({SessionLeaseState.HELD, SessionLeaseState.REFUSED}),
    SessionLeaseState.HELD: frozenset({SessionLeaseState.RELEASED}),
    SessionLeaseState.REFUSED: frozenset({SessionLeaseState.HELD}),
    SessionLeaseState.RELEASED: frozenset({SessionLeaseState.HELD, SessionLeaseState.REFUSED}),
}
"""Legal moves of :class:`SessionLeaseState`: a refused or released holder may open
again; a holder refused again stays ``REFUSED``."""


def new_session_lease() -> StateMachine[SessionLeaseState]:
    """A fresh machine for one holder's session lease, in ``IDLE``."""
    return StateMachine(SessionLeaseState.IDLE, SESSION_LEASE_TRANSITIONS, name="session_lease")


@dataclass(frozen=True, slots=True)
class _Intent:
    """What a witnessed write is about to put at a path (kept in ``manifest.json``).

    Attributes:
        generation: The manifest generation the intent was recorded at.
        entry: What the path will hold; ``None``: it will be absent.
        known: ``False`` for an append to a file too big to keep: the result is
            known only after the write, so a crashed one cannot be told apart from
            a foreign change.
    """

    generation: int
    entry: _Entry | None
    known: bool = True


# --- the persisted manifest -----------------------------------------------------------------


class IntegrityManifest:
    """What the protected files of one workspace must hold, kept under the ATROX home.

    ``<directory>/manifest.json`` lists each file's kind and SHA-256; the bytes
    live in ``<directory>/blobs/<sha256>`` (content-addressed; unreferenced blobs
    are removed). Both are written atomically after every change, and every
    change raises the manifest's ``generation`` by one. It is also the
    ``FileWitness`` of the memory layer: :meth:`write`, :meth:`append` and
    :meth:`remove` run a trusted writer's own write and record its exact bytes
    as one unit.

    **Witnessed writes and verifications exclude each other.** A witnessed write
    holds ``manifest.lock`` from before the file is touched until its record is
    saved (:class:`WitnessedWriteState`), and a verification holds it for its
    compare and undo (:meth:`verifying`) over a scan whose :attr:`generation`
    did not move meanwhile (:func:`_verified`). So a verifier sees each witnessed
    write either not begun or recorded, never in between, in this process or in
    another. Before the write, the expected bytes are saved as an *intent*; a
    writer that dies while holding the lock leaves it behind, and the next holder
    resolves it against the disk: the intended bytes are taken, anything else
    (the old bytes, a torn write) keeps the old record, so a later check restores
    the old bytes as for any foreign change.

    **Grants.** A tool call a person approved to write host-executed files runs in
    the sandbox, not through a witness. While it runs, its holder keeps a grant
    (:meth:`grant`: the paths approved for that call, and a liveness lock under
    ``<directory>/holders/``); other holders' verifications leave changes under a
    live grant alone, and the holder's own check after the call takes them. A
    grant whose holder died is dropped, and its changes are foreign again.

    **More than one holder.** Several objects may hold the manifest of one
    workspace at once: a goal's work sessions next to the terminal UI that
    supervises or watches the goal, ``/goal`` writing goal files, a CLI
    supervisor in another process. None of them keeps its own copy as the truth:
    every read (:meth:`expected`, :attr:`tracked`, :attr:`git_dirs`,
    :attr:`last_tainted`) first re-reads ``manifest.json`` when it changed on disk,
    and every change is a read-modify-write of the file under the lock
    ``<directory>/manifest.lock``, so one holder never writes back an older
    manifest over another's change (or removes the blob of its new entry). Only
    the session record is kept by the holder of the session lease
    (:meth:`open_session`, :class:`SessionLeaseState`) while it holds it.
    """

    def __init__(
        self,
        directory: Path,
        workspace: Path,
        *,
        limits: "ScanLimits | None" = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Open the manifest of ``workspace`` in ``directory``; read it if it exists.

        Args:
            directory: Where the manifest is kept (under the ATROX home).
            workspace: The workspace on the host.
            limits: The scan caps (``integrity`` in the user's configuration);
                ``None`` uses the defaults.
            sleep: Called between two attempts to take ``manifest.lock`` while
                another holder has it.

        Raises:
            SafetyError: If the stored manifest is damaged.
        """
        self._dir: Final[Path] = directory
        self._root: Final[Path] = workspace
        self._limits: Final[ScanLimits | None] = limits
        self._sleep: Final[Callable[[float], None]] = sleep
        self._entries: Snapshot = {}
        self._tainted = False
        # Whether a session start ever took the workspace as a whole (a full scan).
        # A manifest that only witnessed writes created (``atrox goal new`` before
        # any session) knows those files and nothing else (#119).
        self._scanned = False
        self._tracked: list[str] = []
        self._git_dirs: list[str] = []
        # The session record on disk: {"id", "state": "running" | "ended", "jobs"}.
        self._session: dict[str, Any] | None = None
        # Why changes found at the start cannot be taken as the user's (set by
        # `open_session` from the record the previous session left).
        self._unsettled: list[str] = []
        # Whether this object holds the session lease (the phase), and the lock that
        # is the lease while it is HELD (data; None in every other state).
        self._lease: Final[StateMachine[SessionLeaseState]] = new_session_lease()
        self._lease_lock: FileLock | None = None
        # The writers' lock, and the bytes of manifest.json this object last read
        # or wrote (a different file on disk is another holder's change).
        self._write_lock: Final[FileLock] = FileLock(directory / _WRITE_LOCK)
        # Guards this object across threads; re-entrant for nested calls of one thread.
        self._mutex: Final[threading.RLock] = threading.RLock()
        self._seen: bytes | None = None
        # Raised by one at every save; intents carry the one they were saved at.
        self._generation = 0
        # Witnessed writes under way or left by a writer that died (path -> intent),
        # and the paths of those this object is making right now (never stale).
        self._intents: dict[str, _Intent] = {}
        self._own: Final[set[str]] = set()
        # Open grants of approved host writes (holder token -> approved paths), and
        # this object's token and liveness lock for its own grant.
        self._grants: dict[str, tuple[str, ...]] = {}
        self._token: Final[str] = secrets.token_hex(8)
        self._holder: Final[FileLock] = FileLock(directory / _HOLDERS / f"{self._token}.lock")
        raw = self._read_raw()
        self._stored = raw is not None
        if raw is not None:
            self._parse(raw)

    # --- state ------------------------------------------------------------------------

    @property
    def stored(self) -> bool:
        """Whether a manifest was on disk when this object was opened."""
        return self._stored

    @property
    def last_tainted(self) -> bool:
        """Whether a session tainted since the manifest was last marked clean."""
        self.refresh()
        return self._tainted

    @property
    def workspace(self) -> Path:
        """The workspace on the host."""
        return self._root

    @property
    def generation(self) -> int:
        """The manifest's generation on disk now: raised by one at every save.

        A check compares it before its scan and once it holds the lock: equal, no
        witnessed write (nor any other change of the manifest) happened meanwhile.
        It never goes back: its high-water mark is kept beside the manifest
        (``generation``), so a holder that saves after ``manifest.json`` was lost
        continues above every generation any holder has seen.
        """
        with self._locked():
            self._sync()
            return max(self._generation, self._high_water())

    def _high_water(self) -> int:
        """The highest generation ever saved here (0 if none was recorded)."""
        try:
            text = (self._dir / _GENERATION).read_text(encoding="ascii").strip()
        except (OSError, UnicodeDecodeError):
            return 0
        return int(text) if text.isdigit() else 0

    @property
    def limits(self) -> "ScanLimits":
        """The caps of the scans of this workspace."""
        return self._limits if self._limits is not None else ScanLimits.default()

    def expected(self) -> Snapshot:
        """A copy of what the files must hold (as on disk now)."""
        self.refresh()
        return dict(self._entries)

    @property
    def tracked(self) -> tuple[str, ...]:
        """Host-executed files tracked besides the built-in list (hook scripts)."""
        self.refresh()
        return tuple(self._tracked)

    @property
    def git_dirs(self) -> tuple[str, ...]:
        """Git directories found in place by earlier scans; scanned first by later ones."""
        self.refresh()
        return tuple(self._git_dirs)

    def refresh(self) -> None:
        """Read ``manifest.json`` again if another holder changed it since.

        Raises:
            SafetyError: If the stored manifest is damaged, or its lock cannot be
                taken in time.
        """
        with self._locked():
            self._sync()

    def remember_git_dirs(self, found: Sequence[str]) -> None:
        """Add git directories a scan found in place (saved when there are new ones).

        Kept for good: a directory that is gone costs nothing, and one that was
        pushed out of the scan budget by a flood of new ones is still scanned.
        """
        with self._locked():
            self._sync()
            new = [rel for rel in found if rel not in self._git_dirs]
            if new:
                self._git_dirs.extend(new)
                self._write()

    def track(self, paths: Sequence[str]) -> tuple[str, ...]:
        """Track ``paths`` from now on; their current content is taken. Returns the new ones."""
        with self._locked():
            self._sync()
            added = tuple(p for p in dict.fromkeys(paths) if p and p not in self._tracked)
            if not added:
                return ()
            self._tracked.extend(added)
            for rel in added:
                entry = _scan_one(self._root, rel, host=True)
                if entry is None:
                    self._entries.pop(rel, None)
                else:
                    self._entries[rel] = entry
            self._write()
            return added

    # --- the session record -------------------------------------------------------------

    def open_session(self, session_id: str) -> None:
        """Record that a session uses the workspace now; see :attr:`unsettled`.

        Takes a lock under the manifest's directory for as long as the session
        runs. When another session holds it, nothing is recorded, and the changes
        found now cannot be taken as the user's.
        """
        if self._lease.state is SessionLeaseState.HELD:
            return
        self._dir.mkdir(parents=True, exist_ok=True)
        lock = FileLock(self._dir / "session.lock")
        try:
            taken = lock.try_acquire()
        except OSError:
            taken = False
        with self._locked():
            self._sync()
            self._unsettled = []
            if self._tainted:
                self._unsettled.append("the previous session was tainted")
            if not taken:
                self._unsettled.append("another ATROX session is using this workspace")
                if self._lease.can(SessionLeaseState.REFUSED):
                    self._lease.transition(SessionLeaseState.REFUSED, reason="session.lock is held")
                return
            before = self._session
            if before is not None and before.get("state") == "running":
                self._unsettled.append("the previous session did not end cleanly")
            elif before is not None and before.get("jobs") is True:
                self._unsettled.append("the previous session left background jobs running")
            self._lease_lock = lock
            self._lease.transition(SessionLeaseState.HELD, reason=session_id)
            self._session = {"id": session_id, "state": "running", "jobs": False}
            self._write()

    def close_session(self, *, jobs_running: bool) -> None:
        """Record that the session ended, and whether background jobs still run.

        Closes this holder's grant first, with or without a lease.
        """
        self.grant(())
        if self._lease.state is not SessionLeaseState.HELD:
            return
        try:
            with self._locked():
                self._sync()
                if self._session is not None:
                    self._session = {**self._session, "state": "ended", "jobs": jobs_running}
                self._write()
        finally:
            # The OS lock goes back first, whatever the machine says: an overlapping
            # close (it got the lock or None) must never leave session.lock held.
            lock, self._lease_lock = self._lease_lock, None
            if lock is not None:
                lock.release()
            if self._lease.can(SessionLeaseState.RELEASED):
                self._lease.transition(SessionLeaseState.RELEASED, reason="session closed")

    @property
    def holds_session(self) -> bool:
        """Whether this object holds the session lease (:meth:`open_session`)."""
        return self._lease.state is SessionLeaseState.HELD

    @property
    def unsettled(self) -> tuple[str, ...]:
        """Why a change found at session start is not taken as the user's own.

        A change made between sessions is the user's (they edited ``.vscode`` or
        ``AGENTS.md``) unless the previous session was tainted, another session is
        running, the previous one did not end cleanly, or it left background jobs
        running: then an agent may have made it. Complete after :meth:`open_session`;
        before it, only the taint counts.
        """
        if self._lease.state is not SessionLeaseState.HELD and not self._unsettled:
            return ("the previous session was tainted",) if self._tainted else ()
        return tuple(self._unsettled)

    # --- quarantine ---------------------------------------------------------------------

    @property
    def quarantine(self) -> Quarantine:
        """The rejected versions of this workspace's files (``<directory>/quarantine``)."""
        return Quarantine(self._dir / "quarantine")

    def session_running(self) -> bool:
        """Whether a session (this object's or another) holds the workspace right now."""
        if self._lease.state is SessionLeaseState.HELD:
            return True
        lock = FileLock(self._dir / "session.lock")
        try:
            if not lock.try_acquire():
                return True
        except OSError:
            return False
        lock.release()
        return False

    def take(self, rel: str, entry: _Entry | None) -> None:
        """Record ``entry`` (``None``: absent) as what ``rel`` must hold, and save."""
        with self._locked():
            self._sync()
            if entry is None:
                self._entries.pop(rel, None)
            else:
                self._entries[rel] = entry
            self._write()

    def take_all(self, snapshot: Snapshot) -> None:
        """Replace the whole manifest by ``snapshot`` (first use, guardrails off)."""
        with self._locked():
            self._sync()
            self._entries = dict(snapshot)
            self._scanned = True
            self._write()

    @property
    def scanned(self) -> bool:
        """Whether a session start has taken the whole workspace into the manifest.

        ``False`` for a manifest that only witnessed writes made (the goal files of
        ``atrox goal new`` before the workspace's first session): the files it
        does not list are unknown to it, not changed.
        """
        self.refresh()
        return self._scanned

    def take_unknown(self, snapshot: Snapshot) -> tuple[str, ...]:
        """Take the paths of ``snapshot`` the manifest does not list; mark it scanned.

        For the first session start after witnessed writes alone made the manifest:
        what the manifest lists is checked as usual, the rest is taken as it is,
        as on a workspace's first use. Returns the paths taken.
        """
        with self._locked():
            self._sync()
            taken = tuple(rel for rel in sorted(snapshot) if rel not in self._entries)
            for rel in taken:
                self._entries[rel] = snapshot[rel]
            self._scanned = True
            self._write()
        return taken

    def mark_tainted(self, tainted: bool) -> None:
        """Record whether the session using the workspace is tainted, and save."""
        with self._locked():
            self._sync()
            if self._tainted != tainted:
                self._tainted = tainted
                self._write()

    # --- the FileWitness --------------------------------------------------------------

    def write(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, a trusted writer replacing ``path`` with ``data``, and record it.

        One unit relative to every verification (see the class): ``act`` runs
        under ``manifest.lock``, after the intent is saved and before the record is.

        Raises:
            SafetyError: If the manifest cannot be locked in time or is damaged;
                ``act`` has not run then.
            OSError: What ``act`` raised, or a failure to save the manifest.
        """
        rel = self._relative(path)
        if rel is None:
            act()
            return
        self._witnessed(rel, _entry_of(data), act)

    def append(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, a trusted writer appending ``data`` to ``path``, and record it.

        As :meth:`write`. When the file is too big for its bytes to be kept, the
        hash cannot be extended without them: the result is read back after
        ``act``, under the lock.
        """
        rel = self._relative(path)
        if rel is None:
            act()
            return
        with self._locked():
            self._sync()
            before = self._entries.get(rel)
            if before is None:
                self._witnessed(rel, _entry_of(data), act)
            elif before.kind == "file" and before.data is not None:
                self._witnessed(rel, _entry_of(before.data + data), act)
            else:
                self._witnessed(rel, None, act, known=False)

    def remove(self, path: Path, act: Callable[[], None]) -> None:
        """Run ``act``, a trusted writer deleting ``path``, and record it (as :meth:`write`)."""
        rel = self._relative(path)
        if rel is None:
            act()
            return
        self._witnessed(rel, None, act)

    def restore_file(self, rel: str, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, the user's restore of ``data`` at ``rel``, and record it (as :meth:`write`).

        For any tracked path, host-executed ones included (``restore_quarantined``).
        A host-executed file keeps its executable bit on POSIX hosts, so the
        expected entry carries the bit the file has now.
        """
        path = self._root / rel
        executable = False
        if _POSIX and _group(rel) == "host" and not _is_reparse(path):
            with contextlib.suppress(OSError):
                executable = bool(os.lstat(path).st_mode & stat.S_IXUSR)
        entry = _entry_of(data)
        if executable:
            entry = _Entry("file", entry.digest + _EXECUTABLE, entry.data)
        self._witnessed(rel, entry, act)

    def _witnessed(
        self, rel: str, entry: _Entry | None, act: Callable[[], None], *, known: bool = True
    ) -> None:
        """Intent, write, commit: one :class:`WitnessedWriteState` lifecycle under the lock."""
        machine = new_witnessed_write()
        with self._locked():
            self._sync()
            self._own.add(rel)
            try:
                generation = max(self._generation, self._high_water()) + 1
                self._intents[rel] = _Intent(generation, entry, known)
                try:
                    self._write()
                except BaseException:
                    del self._intents[rel]
                    raise
                machine.transition(WitnessedWriteState.INTENDED)
                try:
                    act()
                except BaseException:
                    self._settle(rel)
                    # Unsaved, the intent stays on disk and the next holder settles it.
                    with contextlib.suppress(OSError):
                        self._write()
                    machine.transition(WitnessedWriteState.SETTLED, reason="the write failed")
                    raise
                machine.transition(WitnessedWriteState.WRITTEN)
                if not known:
                    entry = _scan_one(self._root, rel, host=_group(rel) == "host")
                del self._intents[rel]
                if entry is None:
                    self._entries.pop(rel, None)
                else:
                    self._entries[rel] = entry
                # A crash before this save leaves the intent, and the bytes match it.
                self._write()
                machine.transition(WitnessedWriteState.COMMITTED)
            finally:
                self._own.discard(rel)

    def _settle(self, rel: str) -> None:
        """Resolve the intent at ``rel`` against the disk (caller holds the lock).

        Conservative: only the intended bytes (or, for a removal, the absence) are
        taken. The old bytes mean the write never happened; anything else is a
        torn write or a foreign change, and the old record stays, so the next
        check restores the old bytes. An append whose result was not known
        cannot be told from a foreign change, and is not taken either.
        """
        intent = self._intents.pop(rel)
        if not intent.known:
            return
        now = _scan_one(self._root, rel, host=_group(rel) == "host")
        if intent.entry is None:
            if now is None:
                self._entries.pop(rel, None)
        elif now is not None and now == intent.entry:
            self._entries[rel] = now

    # --- verifying ------------------------------------------------------------------------

    @contextlib.contextmanager
    def verifying(self) -> Iterator[tuple[str, ...]]:
        """Hold ``manifest.lock`` for one verification: scan, compare, undo, record.

        No witnessed write (of this object, another one, another process) runs
        meanwhile, and every intent a dead writer left is settled first.

        Yields:
            The paths of live grants of other holders (see the class): changes
            under them are another holder's approved call at work, not foreign.

        Raises:
            SafetyError: If the manifest cannot be locked in time or is damaged.
        """
        with self._locked():
            self._sync()
            yield self._live_grants()

    def grant(self, paths: Sequence[str]) -> None:
        """Open (or, with no ``paths``, close) this holder's grant for an approved call.

        Raises:
            SafetyError: If the manifest cannot be locked in time or is damaged.
            OSError: If the liveness lock cannot be taken.
        """
        keys = tuple(dict.fromkeys(paths))
        if not keys and self._token not in self._grants and not self._holder.held:
            return
        if keys and self._holder.held and self._grants.get(self._token) == keys:
            return  # already open for exactly these paths
        if keys:
            self._holder.try_acquire()  # this object's own token: never held elsewhere
        with self._locked():
            self._sync()
            if keys:
                self._grants[self._token] = keys
            else:
                self._grants.pop(self._token, None)
            self._write()
        if not keys:
            self._holder.release()
            with contextlib.suppress(OSError):
                self._holder.path.unlink()

    def _live_grants(self) -> tuple[str, ...]:
        """The paths of other holders' grants whose holder is alive; drop the others.

        A holder is alive while it holds its liveness lock (an operating-system
        lock, released when its process ends however it ends). A lock that cannot
        be probed counts as dead: a grant nobody can vouch for is not honoured.
        """
        live: list[str] = []
        dead: list[str] = []
        for token, keys in self._grants.items():
            if token == self._token:
                continue
            probe = FileLock(self._dir / _HOLDERS / f"{token}.lock")
            try:
                free = probe.try_acquire()
            except OSError:
                free = True
            if not free:
                live.extend(keys)
                continue
            probe.release()
            with contextlib.suppress(OSError):
                probe.path.unlink()
            dead.append(token)
        if dead:
            for token in dead:
                del self._grants[token]
            self._write()
        return tuple(dict.fromkeys(live))

    # --- storage ----------------------------------------------------------------------

    def save(self) -> None:
        """Write the manifest and its blobs (atomically), merged with what is on disk.

        Raises:
            SafetyError: If the stored manifest is damaged, or its lock cannot be
                taken in time.
        """
        with self._locked():
            self._sync()
            self._write()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold the writers' lock (re-entrant for this object's thread; bounded wait).

        The wait polls with a short sleep. A holder keeps the lock for one
        read-modify-write of ``manifest.json``, one witnessed write (the file and
        two saves), or the compare-and-undo of one check (its scan runs without
        the lock, :func:`_verified`); only a check that met a witnessed write in
        each of :data:`_OPTIMISTIC_SCANS` scans holds it for one bounded scan.
        """
        with self._mutex:
            if self._write_lock.held:
                yield
                return
            with self._file_locked():
                yield

    @contextlib.contextmanager
    def _file_locked(self) -> Iterator[None]:
        lock = self._write_lock
        deadline = time.monotonic() + _WRITE_LOCK_WAIT_S
        try:
            while not lock.try_acquire():
                if time.monotonic() >= deadline:
                    raise LockTimeout(
                        f"the integrity manifest {self._dir} is locked by another process "
                        f"(waited {_WRITE_LOCK_WAIT_S:g} s)"
                    )
                self._sleep(LOCK_POLL_S)
        except OSError as exc:
            raise SafetyError(
                f"the integrity manifest {self._dir} cannot be locked: {exc}"
            ) from exc
        try:
            yield
        finally:
            lock.release()

    def _read_raw(self) -> bytes | None:
        path = self._dir / "manifest.json"
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise SafetyError(f"the integrity manifest {path} cannot be read: {exc}") from exc

    def _refresh(self) -> None:
        """Take another holder's change of ``manifest.json`` (caller holds the lock)."""
        raw = self._read_raw()
        if raw is None or raw == self._seen:
            # Gone (removed by hand): what this object holds is written back next.
            return
        self._parse(raw)

    def _sync(self) -> None:
        """Refresh, then settle every intent a writer that died left (caller holds the lock).

        Writers hold the lock from intent to commit, so an intent seen by another
        holder of the lock, or by this object outside its own write, is stale.
        """
        self._refresh()
        stale = [rel for rel in self._intents if rel not in self._own]
        if stale:
            for rel in stale:
                self._settle(rel)
            self._write()

    def _write(self) -> None:
        """Write the manifest and its blobs (caller holds the lock and has refreshed)."""
        # Content hashes are long names: under a deep home they pass Windows'
        # 260-character limit, so the blobs are always reached by their long form.
        blobs = extended_path(self._dir / "blobs")
        referenced: set[str] = set()
        entries: dict[str, Any] = {}
        for rel, entry in sorted(self._entries.items()):
            entries[rel] = {
                "kind": entry.kind,
                "sha256": entry.digest,
                "kept": entry.data is not None,
            }
            if entry.data is not None:
                referenced.add(entry.digest)
                blob = blobs / entry.digest
                if not blob.exists():
                    atomic_write_bytes(blob, entry.data)
        # Above every generation saved so far, also after manifest.json was lost;
        # the mark is saved first, so a crash in between only skips a number. It is
        # not flushed on its own: manifest.json, flushed next, carries the same
        # generation, and the high-water mark is the larger of the two. A power cut
        # can only roll the mark back to a value the manifest on disk covers.
        self._generation = max(self._generation, self._high_water()) + 1
        atomic_write_bytes(
            self._dir / _GENERATION, str(self._generation).encode("ascii"), sync=False
        )
        document: dict[str, Any] = {
            "format": _FORMAT,
            "workspace": str(self._root),
            "generation": self._generation,
            "tainted": self._tainted,
            "scanned": self._scanned,
            "entries": entries,
            "tracked": list(self._tracked),
            "git_dirs": list(self._git_dirs),
        }
        if self._intents:
            document["intents"] = {
                rel: _intent_json(intent) for rel, intent in sorted(self._intents.items())
            }
        if self._grants:
            document["grants"] = {token: list(keys) for token, keys in sorted(self._grants.items())}
        if self._session is not None:
            document["session"] = self._session
        raw = canonical_json(document).encode("utf-8")
        atomic_write_bytes(self._dir / "manifest.json", raw)
        self._seen = raw
        if blobs.is_dir():
            for blob in blobs.iterdir():
                if blob.name not in referenced:
                    blob.unlink(missing_ok=True)

    def _parse(self, raw: bytes) -> None:
        """Replace what this object holds by ``raw`` (the session record: see the class)."""
        path = self._dir / "manifest.json"
        try:
            document = json.loads(raw)
        except ValueError as exc:
            raise SafetyError(f"the integrity manifest {path} cannot be read: {exc}") from exc
        if not isinstance(document, dict) or document.get("format") != _FORMAT:
            raise SafetyError(f"the integrity manifest {path} has an unknown format")
        entries = document.get("entries")
        if not isinstance(entries, dict):
            raise SafetyError(f"the integrity manifest {path} is damaged")
        known = self._entries
        parsed: Snapshot = {}
        for rel, item in entries.items():
            if not isinstance(item, dict) or item.get("kind") not in ("file", "link", "other"):
                raise SafetyError(f"the integrity manifest {path} is damaged at {rel!r}")
            digest = str(item.get("sha256", ""))
            data: bytes | None = None
            if item.get("kept") is True:
                had = known.get(str(rel))
                if had is not None and had.digest == digest and had.data is not None:
                    data = had.data
                else:
                    try:
                        data = extended_path(self._dir / "blobs" / digest).read_bytes()
                    except OSError:
                        data = None
            parsed[str(rel)] = _Entry(item["kind"], digest, data)
        self._entries = parsed
        self._tainted = document.get("tainted") is True
        # Manifests written before the flag existed were made by a session start.
        self._scanned = document.get("scanned") is not False
        tracked = document.get("tracked", [])
        self._tracked = (
            [str(rel) for rel in tracked if isinstance(rel, str)]
            if isinstance(tracked, list)
            else []
        )
        git_dirs = document.get("git_dirs", [])
        self._git_dirs = (
            [str(rel) for rel in git_dirs if isinstance(rel, str)]
            if isinstance(git_dirs, list)
            else []
        )
        generation = document.get("generation", 0)
        self._generation = generation if isinstance(generation, int) else 0
        self._intents = _intents_of(document.get("intents"), path)
        grants = document.get("grants", {})
        self._grants = (
            {
                str(token): tuple(str(key) for key in keys if isinstance(key, str))
                for token, keys in grants.items()
                if isinstance(keys, list)
            }
            if isinstance(grants, dict)
            else {}
        )
        if self._lease.state is not SessionLeaseState.HELD:
            # The holder of the lease owns the record; everyone else follows the disk.
            session = document.get("session")
            self._session = dict(session) if isinstance(session, dict) else None
        self._seen = raw

    def _relative(self, path: Path) -> str | None:
        try:
            rel = Path(os.path.abspath(path)).relative_to(Path(os.path.abspath(self._root)))
        except ValueError:
            return None
        text = rel.as_posix()
        return text if _protected(text) else None


def _intent_json(intent: _Intent) -> dict[str, Any]:
    """How an intent is kept in ``manifest.json`` (its bytes are on disk or nowhere)."""
    item: dict[str, Any] = {"generation": intent.generation, "known": intent.known}
    if intent.entry is not None:
        item["kind"] = intent.entry.kind
        item["sha256"] = intent.entry.digest
    return item


def _intents_of(raw: object, path: Path) -> dict[str, _Intent]:
    """Read the intents of ``manifest.json``.

    Raises:
        SafetyError: If one is damaged (it could hide a write that must be settled).
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SafetyError(f"the integrity manifest {path} is damaged (intents)")
    intents: dict[str, _Intent] = {}
    for rel, item in raw.items():
        if not isinstance(item, dict) or not isinstance(item.get("generation"), int):
            raise SafetyError(f"the integrity manifest {path} is damaged at intent {rel!r}")
        kind = item.get("kind")
        entry: _Entry | None = None
        if kind is not None:
            if kind not in ("file", "link", "other"):
                raise SafetyError(f"the integrity manifest {path} is damaged at intent {rel!r}")
            entry = _Entry(kind, str(item.get("sha256", "")))
        intents[str(rel)] = _Intent(item["generation"], entry, item.get("known") is not False)
    return intents


def _scan_one(root: Path, rel: str, *, host: bool = False) -> _Entry | None:
    found: Snapshot = {}
    _walk(root, rel, found, host=host)
    return found.get(rel)


# --- undoing --------------------------------------------------------------------------------


def _undo(root: Path, expected: Snapshot, current: Snapshot, paths: Sequence[str]) -> list[str]:
    """Make ``paths`` hold what ``expected`` says; return the ones that could not be.

    A file that should be a file again is rewritten in place (same inode), so a
    read-only bind mount of it in the container sees the restored content.
    """
    failed: list[str] = []
    removed: list[str] = []
    for rel in sorted(paths, key=lambda p: p.count("/"), reverse=True):
        now, want = current.get(rel), expected.get(rel)
        if now is None or want == now:
            continue
        if now.kind == "file" and want is not None and want.kind == "file":
            continue  # rewritten in place below
        failed.extend(_remove(root, rel))
        removed.append(rel)
    # A removed directory (a link, a capped tree) takes what should be below it along.
    below = [k for k in expected if any(k.startswith(f"{r}/") for r in removed)]
    for rel in sorted({*paths, *below}, key=lambda p: p.count("/")):
        want = expected.get(rel)
        if want is not None and _scan_one(root, rel, host=_group(rel) == "host") != want:
            failed.extend(_create(root, rel, want))
    return failed


def _is_reparse(path: Path) -> bool:
    """Whether ``path`` is a symbolic link, a junction or another reparse point."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _remove(root: Path, rel: str) -> list[str]:
    path = root / rel
    try:
        if _is_reparse(path):
            try:
                path.unlink()
            except OSError:
                os.rmdir(path)  # a directory link on Windows
        elif path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    except FileNotFoundError:
        return []
    except OSError:
        return [rel]
    return []


def _write_back(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` in place (same inode; never through a link).

    The sandbox bind-mounts single files read-only (``.agent/MEMORY.md``,
    ``.git/config``), and such a mount follows the inode. Bytes that are not
    UTF-8 go through Latin-1, which maps every byte to itself.
    """
    try:
        write_in_place_text(path, data.decode("utf-8"))
    except UnicodeDecodeError:
        write_in_place_text(path, data.decode("latin-1"), encoding="latin-1")


def _create(root: Path, rel: str, want: _Entry) -> list[str]:
    path = root / rel
    try:
        current = root
        for part in rel.split("/")[:-1]:
            current = current / part
            if current.is_symlink() or (current.exists() and not current.is_dir()):
                current.unlink()
            current.mkdir(exist_ok=True)
        if want.kind == "link" and want.data is not None:
            os.symlink(want.data.decode("utf-8", "surrogateescape"), path)
        elif want.kind == "file" and want.data is not None:
            _write_back(path, want.data)
            if _POSIX and _group(rel) == "host":
                mode = os.lstat(path).st_mode & 0o777
                executable = mode | 0o111 if want.digest.endswith(_EXECUTABLE) else mode & ~0o111
                os.chmod(path, executable)
        else:
            return [rel]
    except OSError:
        return [rel]
    return []


@dataclass(frozen=True, slots=True)
class StartReport:
    """What :func:`check_at_start` found.

    Attributes:
        restored: Protected files changed since the manifest was written, undone.
        kept: Instruction and host-executed files changed since then and kept
            (taken as the user's edit).
        failed: Files that could not be restored.
        first_use: No manifest was stored: the files as they are now became it.
        host_changed: The host-executed files among the changed ones (kept or
            restored), for the one-line notice at session start.
        unsettled: Why changes could not be taken as the user's
            (:attr:`IntegrityManifest.unsettled`); empty when they were.
        quarantined: The quarantine ids of the rejected versions of restored files.
        problems: Why the scan may have missed something (a cap reached, a
            pointer that cannot be read with confidence); with any, changes are
            not taken as the user's, and the session fails closed.
    """

    restored: tuple[str, ...] = ()
    kept: tuple[str, ...] = ()
    failed: tuple[str, ...] = ()
    first_use: bool = False
    host_changed: tuple[str, ...] = ()
    unsettled: tuple[str, ...] = ()
    quarantined: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


@contextlib.contextmanager
def _verified(
    manifest: IntegrityManifest, scan: Callable[[], _Scan]
) -> Iterator[tuple[_Scan, tuple[str, ...]]]:
    """A scan that is current while the block holds ``manifest.lock``.

    The scan (the long part: hashing, walking) runs without the lock, so writers
    are not held up by it. Then the lock is taken and the manifest's generation
    compared with the one before the scan: equal, no witnessed write began or
    ended meanwhile (an intent and a commit each raise it), and the scan is
    exactly what a scan under the lock would have seen of every witnessed write.
    A foreign change made meanwhile is caught by the undo (which re-reads each
    path) or the next check. Otherwise the scan is repeated; after
    :data:`_OPTIMISTIC_SCANS` tries it runs holding the lock.

    Yields:
        The scan, and the paths of other holders' live grants, with the lock held.
    """
    for _ in range(_OPTIMISTIC_SCANS):
        before = manifest.generation
        found = scan()
        with manifest.verifying() as granted:
            if manifest.generation == before:
                yield found, granted
                return
    with manifest.verifying() as granted:
        yield scan(), granted


def check_at_start(
    manifest: IntegrityManifest,
    *,
    guardrails: bool = True,
    audit: AuditLog | None = None,
    session_id: str | None = None,
) -> StartReport:
    """Verify the protected files against the stored manifest, before anything is loaded.

    Memory files are restored. Instruction and host-executed files changed since
    the manifest was written are taken as the user's edit, unless
    :attr:`IntegrityManifest.unsettled` gives a reason why an agent may have made
    the change (a tainted previous session, a session still running or that did
    not end, background jobs left running): then they are restored, except what
    git writes itself (see ``_benign``). A workspace seen for the first time takes
    the files as they are; with guardrails off everything is taken and reported.

    The compare and the undo hold ``manifest.lock`` over a current scan
    (:func:`_verified`): a witnessed write of another holder is seen before it
    began or once it is recorded, and a change under another holder's live grant
    is left alone.
    """
    root = manifest.workspace

    def scan_now() -> _Scan:
        stored = manifest.expected() if manifest.stored else None
        return _scan_all(root, manifest.tracked, stored, manifest.git_dirs, manifest.limits)

    with _verified(manifest, scan_now) as (scan, granted):
        report = _check_at_start(
            manifest, scan, granted, guardrails=guardrails, audit=audit, session_id=session_id
        )
    manifest.remember_git_dirs(tuple(rel for rel, via in scan.found.git_dirs.items() if not via))
    return report


def _check_at_start(  # noqa: PLR0913 - one start check's view of the files
    manifest: IntegrityManifest,
    scan: _Scan,
    granted: tuple[str, ...],
    *,
    guardrails: bool,
    audit: AuditLog | None,
    session_id: str | None,
) -> StartReport:
    """:func:`check_at_start` once the lock is held; ``granted``: other holders' grants."""
    root = manifest.workspace
    stored = manifest.expected() if manifest.stored else None
    current = scan.files
    if stored is None or not guardrails:
        changed = _changed(stored, current) if stored is not None else []
        manifest.take_all(current)
        manifest.mark_tainted(False)
        return StartReport(
            kept=tuple(p for p in changed if not _is_memory(p)),
            first_use=stored is None,
            host_changed=tuple(p for p in changed if _group(p) == "host"),
            problems=scan.problems,
        )
    if not manifest.scanned:
        # Only witnessed writes made the manifest (no session has run here): the
        # files it does not list are seen for the first time, not changed.
        manifest.take_unknown(current)
        stored = manifest.expected()
    expected = stored
    changed = [
        p
        for p in _changed(expected, current)
        if _is_memory(p) or not _is_approved(p, scan.found, granted)
    ]
    # A scan that may have missed something cannot vouch for what it saw either.
    reasons = (*manifest.unsettled, *scan.problems)
    foreign: list[str] = []
    left: list[str] = []
    for rel in changed:
        if _is_memory(rel):
            foreign.append(rel)
        elif reasons:
            verdict = (
                _benign(root, rel, expected, scan, changed) if _group(rel) == "host" else False
            )
            if verdict is None:
                left.append(rel)
            elif not verdict:
                foreign.append(rel)
    kept = [p for p in changed if p not in foreign and p not in left]
    quarantined, _ = _quarantine(
        manifest, current, [p for p in foreign if not _is_memory(p)], session_id=session_id
    )
    failed = _undo(root, expected, current, foreign) if foreign else []
    for rel in kept:
        manifest.take(rel, _scan_one(root, rel, host=_group(rel) == "host"))
    manifest.mark_tainted(False)
    report = StartReport(
        restored=tuple(p for p in foreign if p not in failed),
        kept=tuple(kept),
        failed=tuple(failed),
        host_changed=tuple(p for p in changed if _group(p) == "host" and p not in left),
        unsettled=reasons if foreign else (),
        quarantined=tuple(quarantined.values()),
        problems=scan.problems,
    )
    if audit is not None and changed:
        # Reported through the StartReport either way; the session start goes on.
        with contextlib.suppress(SafetyError):
            audit.append(
                actor=Actor.RULE,
                action="integrity.start_check",
                target=", ".join(changed)[:300],
                session_id=session_id,
                details={
                    "restored": list(report.restored),
                    "kept": list(report.kept),
                    "failed": list(report.failed),
                    "unsettled": list(reasons),
                    "quarantined": quarantined,
                },
            )
    return report


def _quarantine(
    manifest: IntegrityManifest,
    current: Snapshot,
    paths: Sequence[str],
    *,
    session_id: str | None = None,
    tool: str = "",
) -> tuple[dict[str, str], int]:
    """Keep the rejected versions of ``paths`` for the user.

    Returns:
        Path -> quarantine id, and how many older versions were dropped to make
        room. A version that cannot be kept is left out (the undo goes on).
    """
    kept: dict[str, str] = {}
    dropped = 0
    store = manifest.quarantine
    for rel in paths:
        entry = current.get(rel)
        if entry is None or entry.kind != "file" or entry.data is None:
            continue
        try:
            record, gone = store.keep(
                rel,
                entry.data,
                session_id=session_id,
                tool=tool,
                reason="changed without a person's approval",
            )
        except SafetyError:
            continue
        kept[rel] = record.id
        dropped += gone
    return kept, dropped


def restore_quarantined(
    manifest: IntegrityManifest,
    file_id: str,
    *,
    audit: AuditLog,
    by: str = "user",
    session_id: str | None = None,
) -> QuarantinedFile:
    """Put a rejected version back at its path: the user's explicit act.

    The act is recorded in the audit log first (``integrity.quarantine_restored``,
    actor ``user``); then the bytes are written in place, never through a link,
    and taken into the manifest as approved, so the integrity check keeps them.

    Raises:
        SafetyError: If there is no such version, the audit log cannot be
            written, or the path cannot be written (a link or a file in the way).
    """
    record, data = manifest.quarantine.data(file_id)
    root = manifest.workspace
    rel = record.path
    if ".." in rel.split("/") or rel.startswith("/"):
        raise SafetyError(f"{file_id} names a path outside the workspace: {rel!r}")
    audit.append(
        actor=Actor.USER,
        action="integrity.quarantine_restored",
        target=rel,
        session_id=session_id,
        approver=by,
        details={"id": record.id, "sha256": record.sha256, "size": record.size},
    )
    parent = "/".join(rel.split("/")[:-1])

    def act() -> None:
        # Checked under the lock, right before the write.
        for end in range(1, len(rel.split("/"))):
            part = root / "/".join(rel.split("/")[:end])
            if _is_reparse(part) or (part.exists() and not part.is_dir()):
                raise SafetyError(f"cannot restore {rel}: {part} is a link or a file")
        try:
            if parent:
                (root / parent).mkdir(parents=True, exist_ok=True)
            if _is_reparse(root / rel):
                (root / rel).unlink()
            _write_back(root / rel, data)
        except OSError as exc:
            raise SafetyError(f"cannot restore {rel}: {exc}") from exc

    # A witnessed write: no check sees the bytes before their record, and a crash
    # in between leaves an intent the next holder takes (the bytes match it).
    manifest.restore_file(rel, data, act)
    return record


# --- the guard of one session --------------------------------------------------------------


class DurableFiles:
    """Enforces the manifest during one session (the ``atrox.engine.taint`` hook)."""

    def __init__(  # noqa: PLR0913 - the collaborators of one session
        self,
        manifest: IntegrityManifest,
        *,
        bus: EventBus,
        session_id: str,
        ids: IdGenerator,
        guardrails: Callable[[], bool],
        audit: AuditLog | None = None,
        taint: TaintTracker | None = None,
        gate: PolicyGate | None = None,
        shell_tools: frozenset[str] = DEFAULT_SHELL_TOOLS,
        host_paths: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        """Create the guard over ``manifest``; see the module docstring.

        Args:
            manifest: The workspace's manifest (checked with :func:`check_at_start`).
            bus: Where warnings and approval events are published.
            session_id: Stamped on audit records.
            ids: Makes approval ids.
            guardrails: Whether the guardrails are on now (read at every check).
            audit: Where restores and decisions are recorded.
            taint: Tainted when a memory file was tampered with; its taint is
                recorded in the manifest, so the next session start knows.
            gate: Asks a person about an instruction change, and says which tool
                calls were allowed to write host-executed files
                (``PolicyGate.approved_host_write``); ``None`` undoes every
                instruction change ``write``/``edit`` did not make and every
                host-executed change.
            shell_tools: Tools whose touched paths are unknown.
            host_paths: More host-executed files, read at every check: the
                scripts of the configured hooks, also those approved during the
                session. A file first seen here is taken as it is (the user
                configured or approved the hook).
        """
        self._manifest: Final[IntegrityManifest] = manifest
        self._root: Final[Path] = manifest.workspace
        self._bus: Final[EventBus] = bus
        self._session_id: Final[str] = session_id
        self._ids: Final[IdGenerator] = ids
        self._guardrails: Final[Callable[[], bool]] = guardrails
        self._audit: Final[AuditLog | None] = audit
        self._taint: Final[TaintTracker | None] = taint
        self._gate: Final[PolicyGate | None] = gate
        self._shell_tools: Final[frozenset[str]] = shell_tools
        self._host_paths: Final[Callable[[], Sequence[str]] | None] = host_paths
        # What made a scan incomplete, already reported in this session.
        self._problems: Final[set[str]] = set()
        # Instruction changes waiting for a person's answer: path -> who changed it.
        self._pending: Final[dict[str, str]] = {}
        # Open grants of approved calls: call id -> (approved paths, its lifecycle).
        self._calls: Final[dict[str, tuple[tuple[str, ...], StateMachine[GrantState]]]] = {}
        if taint is not None:
            taint.when_tainted(lambda _source: manifest.mark_tainted(True))

    # --- what the engine calls ----------------------------------------------------------

    def verify(self, what: str = "before a prompt is built") -> None:
        """Undo foreign memory changes and queue foreign instruction changes now.

        Called when a turn starts, before a compaction and at session end: nothing
        a background job wrote in the meantime is read as trusted. No call runs
        then, so a grant still open is released first (its call ended without
        its check: its changes are foreign).
        """
        self._release_all()
        self._check(what, ())

    def before_run(self, tool: str, *, tool_call_id: str) -> None:
        """Check the files right before the call ``tool_call_id`` runs; grant its approval.

        After the check (as :meth:`verify`), the host-executed paths the gate
        allowed *this* call to write are granted (:meth:`IntegrityManifest.grant`):
        other holders' checks leave them to this session until the call ends,
        which ends the grant exactly once (:class:`GrantState`): :meth:`after_call`
        takes the call's changes, :meth:`end_call` releases them.
        """
        self._release_all()
        self._check(f"before {tool} ran", ())
        if self._gate is None or not self._guardrails():
            return
        keys = _approved_keys(self._gate.pending_host_write(tool_call_id))
        if keys:
            self._calls[tool_call_id] = (keys, new_grant())
            self._regrant()

    def end_call(self, tool_call_id: str) -> None:
        """The call ended without :meth:`after_call` (cancelled, abandoned, never ran).

        Its approval is used up and its grant released: what it may still have
        changed is foreign at the next check, of this session or another.
        """
        if self._gate is not None:
            self._gate.approved_host_write(tool_call_id)
        self._end(tool_call_id, GrantState.RELEASED, "the call ended without its check")

    def after_call(
        self, tool: str, paths: Sequence[str] = (), *, tool_call_id: str | None = None
    ) -> None:
        """Check the protected files after ``tool`` ran.

        Args:
            tool: The tool that ran (the routed tool for a ``call_tool`` call).
            paths: The workspace paths it said it touched. For ``write``/``edit``,
                an instruction file among them is taken as written (the policy
                asked a person before); nothing else any tool did is taken.
            tool_call_id: The call. When the gate allowed it to write
                host-executed files (a person approved, or the user's own
                configuration lifted the always-ask rule), what changed in the
                protected paths the approval named is taken, byte for byte;
                every other change in the same call stays foreign.
        """
        named = tuple(p.lower() for p in paths) if tool in _EDIT_TOOLS else ()
        approved = self._gate.approved_host_write(tool_call_id) if self._gate is not None else ()
        try:
            self._check(tool, named, approved=_approved_keys(approved))
        finally:
            if tool_call_id is not None:
                self._end(tool_call_id, GrantState.TAKEN, "checked after the call")

    async def after_step(self) -> None:
        """Put each queued instruction change before a person; undo what is refused.

        Cancelling the call (interrupt, time limit) undoes what was not answered.
        """
        try:
            for root, members in _groups(sorted(self._pending)):
                await self._decide(root, members, self._pending[root])
                for member in members:
                    del self._pending[member]
        finally:
            self.restore_pending()

    def restore_pending(self) -> None:
        """Undo every instruction change still waiting for an answer."""
        if not self._pending:
            return
        tools = ", ".join(sorted(set(self._pending.values())))
        paths = sorted(self._pending)
        self._pending.clear()
        self._restore_now(paths, tools, "instructions")

    # --- grants -----------------------------------------------------------------------

    def _end(self, tool_call_id: str, state: GrantState, reason: str) -> None:
        """End the grant of ``tool_call_id`` (if it has one) and save what stays open."""
        call = self._calls.pop(tool_call_id, None)
        if call is None:
            return
        call[1].transition(state, reason=reason)
        self._regrant()

    def _release_all(self) -> None:
        """Release every grant still open (no call is running at this point)."""
        if not self._calls:
            return
        for _, machine in self._calls.values():
            machine.transition(GrantState.RELEASED, reason="no call is running")
        self._calls.clear()
        self._regrant()

    def _regrant(self) -> None:
        keys = tuple(dict.fromkeys(key for keys, _ in self._calls.values() for key in keys))
        self._manifest.grant(keys)

    # --- checking ---------------------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        self._track()
        return self._scan_files().files

    def _track(self) -> None:
        """Track the configured and approved hook scripts (before a scan)."""
        if self._host_paths is not None:
            self._manifest.track(tuple(self._host_paths()))

    def _scan_files(self) -> _Scan:
        """One scan of the protected files; changes nothing in the manifest."""
        return _scan_all(
            self._root,
            self._manifest.tracked,
            self._manifest.expected(),
            self._manifest.git_dirs,
            self._manifest.limits,
        )

    def _remember(self, scan: _Scan) -> None:
        self._manifest.remember_git_dirs(
            tuple(rel for rel, via in scan.found.git_dirs.items() if not via)
        )

    def _restore_now(self, paths: Sequence[str], tool: str, what: str) -> None:
        """Undo ``paths`` from a current scan, holding the lock (:func:`_verified`)."""
        self._track()
        with _verified(self._manifest, self._scan_files) as (scan, _):
            self._restore(paths, scan.files, tool, what)

    def _check(self, tool: str, named: tuple[str, ...], *, approved: tuple[str, ...] = ()) -> None:
        """Scan, then compare and undo holding ``manifest.lock`` (:func:`_verified`)."""
        self._track()
        with _verified(self._manifest, self._scan_files) as (scan, granted):
            self._check_locked(tool, named, approved, granted, scan)
        self._remember(scan)

    def _check_locked(
        self,
        tool: str,
        named: tuple[str, ...],
        approved: tuple[str, ...],
        granted: tuple[str, ...],
        scan: _Scan,
    ) -> None:
        if scan.problems:
            self._unverifiable(scan.problems, tool)
        current = scan.files
        expected = self._manifest.expected()
        # A change under another holder's live grant is its approved call at work:
        # neither taken nor undone here; that holder's own check takes it.
        changed = [
            p
            for p in _changed(expected, current)
            if _is_memory(p) or not _is_approved(p, scan.found, granted)
        ]
        if not changed:
            return
        if not self._guardrails():
            # The user's explicit choice: tracked and reported, never undone.
            self._manifest.take_all(current)
            host = [p for p in changed if _group(p) == "host"]
            if host:
                self._unguarded(host, tool)
            return
        memory = [p for p in changed if _is_memory(p)]
        if memory:
            self._restore(memory, current, tool, "memory")
        host = [p for p in changed if _group(p) == "host"]
        if host:
            self._host_changed(host, scan, expected, changed, tool, approved=approved)
        for rel in changed:
            if _group(rel) != "instruction":
                continue
            low = rel.lower()
            if _is_approved(rel, scan.found, approved) or any(
                low == n or low.startswith(n + "/") for n in named
            ):
                self._manifest.take(rel, current.get(rel))
                self._pending.pop(rel, None)
            else:
                self._pending.setdefault(rel, tool)

    def _host_changed(  # noqa: PLR0913 - one step's view of the files
        self,
        paths: Sequence[str],
        scan: _Scan,
        expected: Snapshot,
        changed: Sequence[str],
        tool: str,
        *,
        approved: tuple[str, ...],
    ) -> None:
        """Take approved and git's own host-executed changes; undo the rest at once."""
        current = scan.files
        taken: list[str] = []
        foreign: list[str] = []
        for rel in paths:
            verdict = (
                True
                if _is_approved(rel, scan.found, approved)
                else _benign(self._root, rel, expected, scan, changed)
            )
            if verdict:
                self._manifest.take(rel, current.get(rel))
                taken.append(rel)
            elif verdict is not None:
                foreign.append(rel)
        if taken:
            self._audit_quietly(
                "integrity.accepted",
                taken,
                {"tool": tool, "files": "host-executed", "approved": list(approved)},
            )
        if foreign:
            self._restore(foreign, current, tool, "host-executed")

    def _unverifiable(self, problems: Sequence[str], tool: str) -> None:
        """A scan may have missed something: say so once each, audit, and fail closed.

        Fail closed for host-executed writes only: from now on each one needs a
        person's answer (``PolicyGate.require_person_for_host_writes``), as in a
        tainted session. The session is *not* tainted for it: a large workspace is
        no attack. A foreign change the check does see still taints, as always.
        """
        new = [p for p in problems if p not in self._problems]
        if not new:
            return
        self._problems.update(new)
        guarded = self._guardrails()
        if guarded and self._gate is not None:
            for problem in new:
                self._gate.require_person_for_host_writes(problem)
        self._bus.publish(
            WarningEvent(
                code="integrity.unverifiable",
                message=(
                    f"the protected files cannot all be verified ({'; '.join(new)}; seen "
                    f"{tool}). "
                    + (
                        "Host-executed writes now need your answer for the rest of the session"
                        if guarded
                        else "Guardrails are off: nothing is blocked"
                    )
                ),
                details={"problems": new, "tool": tool},
            )
        )
        self._audit_quietly("integrity.unverifiable", (), {"problems": new, "tool": tool})

    def _unguarded(self, paths: Sequence[str], tool: str) -> None:
        """Guardrails off: report a host-executed change, leave it in place."""
        self._bus.publish(
            WarningEvent(
                code="integrity.changed",
                message=(
                    f"{', '.join(paths)} changed ({tool}); guardrails are off, so the "
                    "change was kept. The host runs these files"
                ),
                details={"paths": list(paths), "tool": tool, "files": "host-executed"},
            )
        )
        self._audit_quietly(
            "integrity.changed", paths, {"tool": tool, "files": "host-executed", "kept": True}
        )

    def _audit_quietly(self, action: str, paths: Sequence[str], details: dict[str, Any]) -> None:
        if self._audit is None:
            return
        try:
            self._audit.append(
                actor=Actor.RULE,
                action=action,
                target=", ".join(sorted(paths))[:300],
                session_id=self._session_id,
                details={**details, "paths": sorted(paths)},
            )
        except SafetyError as exc:
            self._bus.publish(
                ErrorEvent(
                    code="integrity.audit_failed",
                    message=f"a change to protected files could not be recorded ({exc})",
                    error_type=type(exc).__name__,
                )
            )

    # --- deciding -----------------------------------------------------------------------

    async def _decide(self, path: str, members: Sequence[str], tool: str) -> None:
        """Ask once about ``path`` and everything that changed below it (``members``)."""
        current = self._snapshot()
        expected = self._manifest.expected()
        if all(expected.get(m) == current.get(m) for m in members):
            return
        if not self._guardrails():
            for member in members:
                self._manifest.take(member, current.get(member))
            return
        before, after = expected.get(path), current.get(path)
        change = "created" if before is None else "deleted" if after is None else "changed"
        action = Action(
            tool=FILE_CHANGE_KIND,
            arguments={"path": path, "change": change, "tool": tool},
            kind=FILE_CHANGE_KIND,
            paths=(path,),
        )
        allowed = False
        if self._gate is not None:
            allowed = await self._ask(action, path, change, tool, _diff(expected, current, members))
        if allowed:
            self._take_shown(members, expected, current, tool)
        else:
            self._restore_now(list(members), tool, "instructions")

    def _take_shown(
        self, members: Sequence[str], expected: Snapshot, shown: Snapshot, tool: str
    ) -> None:
        """Record what a person allowed: the bytes they were shown, and nothing else.

        Under the lock, each member is read again. A member whose record moved
        while the person was asked (a witnessed write, ``atrox integrity
        restore``, another holder's approval) keeps that record: it is newer than
        the question. A member whose bytes are no longer the ones shown (by hash)
        was not what the person allowed: it is undone like a refused change. Only
        the rest is taken.
        """
        with self._manifest.verifying():
            now = self._manifest.expected()
            declined: list[str] = []
            current: Snapshot = {}
            for member in members:
                if now.get(member) != expected.get(member):
                    continue
                entry = _scan_one(self._root, member, host=_group(member) == "host")
                if entry is not None:
                    current[member] = entry
                if entry == shown.get(member):
                    self._manifest.take(member, entry)
                else:
                    declined.append(member)
            if declined:
                self._restore(declined, current, tool, "instructions")

    async def _ask(self, action: Action, path: str, change: str, tool: str, diff: str) -> bool:
        gate = self._gate
        if gate is None:  # pragma: no cover - checked by the caller
            return False
        decision = await gate.check(action)
        if decision.effect is not Effect.ASK:
            return decision.effect is Effect.ALLOW
        approval_id = f"apr_{self._ids.ulid()}"
        payload: dict[str, Any] = {
            "path": path,
            "change": change,
            "tool": tool,
            "diff": diff,
            "rule": decision.rule_id,
            "reason": decision.reason,
        }
        if decision.taint is not None:
            payload["taint"] = decision.taint.to_json()
        self._bus.publish(
            ApprovalRequested(
                approval_id=approval_id,
                kind=FILE_CHANGE_KIND,
                summary=f"keep the change to {path} ({change} by {tool})?",
                payload=payload,
            )
        )
        try:
            answered = await gate.resolve(action, approval_id)
        except asyncio.CancelledError:
            self._bus.publish(
                ApprovalResolved(
                    approval_id=approval_id, decision="denied", by="interrupt", reason="interrupted"
                )
            )
            raise
        allowed = answered.effect is Effect.ALLOW
        self._bus.publish(
            ApprovalResolved(
                approval_id=approval_id,
                decision="approved" if allowed else "denied",
                by=answered.by,
                reason=answered.reason,
            )
        )
        return allowed

    # --- undoing ------------------------------------------------------------------------

    def _restore(self, paths: Sequence[str], current: Snapshot, tool: str, what: str) -> None:
        expected = self._manifest.expected()
        quarantined: dict[str, str] = {}
        dropped = 0
        if what != "memory":
            quarantined, dropped = _quarantine(
                self._manifest, current, paths, session_id=self._session_id, tool=tool
            )
        failed = _undo(self._root, expected, current, paths)
        restored = sorted(p for p in paths if p not in failed)
        details: dict[str, Any] = {"paths": list(paths), "tool": tool, "files": what}
        if quarantined:
            details["quarantined"] = quarantined
        if dropped:
            details["quarantine_dropped"] = dropped
        if restored:
            kept = (
                f"; the rejected version is kept ({', '.join(sorted(quarantined.values()))}, "
                "see `atrox integrity list`)"
                if quarantined
                else ""
            )
            full = (
                f"; the {dropped} oldest kept versions were dropped (only the newest "
                f"{MAX_QUARANTINED} are kept)"
                if dropped
                else ""
            )
            self._bus.publish(
                WarningEvent(
                    code="integrity.restored",
                    message=(
                        f"{', '.join(restored)} changed outside the tools allowed to change "
                        f"it ({tool}); the change was undone{kept}{full}"
                    ),
                    details=details,
                )
            )
        if failed:
            self._bus.publish(
                ErrorEvent(
                    code="integrity.unrestorable",
                    message=f"{', '.join(sorted(failed))} could not be restored",
                    details=details,
                )
            )
        self._audit_quietly(
            "integrity.restored",
            paths,
            {
                "tool": tool,
                "files": what,
                "restored": list(restored),
                "failed": list(failed),
                "quarantined": quarantined,
            },
        )
        if self._taint is not None and (what in ("memory", "host-executed") or failed):
            self._taint.taint(
                TaintSource(
                    TaintKind.TAMPERING,
                    tool,
                    f"{', '.join(sorted(paths))} changed outside the tools allowed to",
                )
            )


def _groups(paths: Sequence[str]) -> list[tuple[str, list[str]]]:
    """Group changed paths under their topmost new directory: one question per change.

    A file whose directory did not exist before is grouped under the highest such
    directory, so a planted skill is one question, not one per file.
    """
    groups: list[tuple[str, list[str]]] = []
    for path in paths:
        if groups and path.startswith(groups[-1][0] + "/"):
            groups[-1][1].append(path)
        else:
            groups.append((path, [path]))
    return groups


def _diff(expected: Snapshot, current: Snapshot, members: Sequence[str]) -> str:
    """A unified diff of the change, for the person deciding (bounded)."""
    lines: list[str] = []
    for member in members:
        before, after = expected.get(member), current.get(member)
        old = _text(before)
        new = _text(after)
        lines.extend(
            difflib.unified_diff(
                old, new, fromfile=f"a/{member}", tofile=f"b/{member}", lineterm=""
            )
        )
    text = "\n".join(lines)
    return text if len(text) <= _DIFF_CHARS else text[: _DIFF_CHARS - 1] + "…"


def _text(entry: _Entry | None) -> list[str]:
    if entry is None:
        return []
    if entry.kind != "file" or entry.data is None:
        return [f"<{entry.kind} {entry.digest[:12]}>"]
    return entry.data.decode("utf-8", "replace").splitlines()
