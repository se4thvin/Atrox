"""Shadow-git snapshots of the workspace: the store behind ``/undo`` and ``/rewind``.

Before every write step (file edits *and* shell commands) the engine calls
:meth:`SnapshotStore.snapshot`. Snapshots are always on, including with guardrails
off: they block nothing and are how a user gets a workspace back after a bad run
(``docs/DESIGN.md`` section 9).

**Where the data lives.** In a git repository of its own under the ATROX home,
``<home>/snapshots/<hash of the resolved workspace path>/git``. It is outside the
workspace and is never mounted into the sandbox, so the agent cannot read, edit or
delete its own undo history. Git is always run with ``GIT_DIR``, ``GIT_WORK_TREE``
and ``GIT_INDEX_FILE`` pointing there: the user's ``.git`` (if the workspace is a
repository) and its index are never opened. The workspace is a host directory (the
container only bind-mounts it), so all of this runs on the host.

**What a snapshot is.** ``git diff-files`` and ``git ls-files --others`` list what
changed (a ``stat`` per tracked file against the shadow index, and one walk of the
tree for new files), ``git update-index`` stages exactly those paths, then
``write-tree`` and ``commit-tree``. Each snapshot is a parentless commit under its
own ref, ``refs/atrox/snapshots/<id>``, with its metadata (session, turn, tool call,
reason) as canonical JSON in the commit message. Unchanged files cost a ``stat`` and
no I/O; identical content is stored once.

**What is captured.** Every file in the workspace except what the *store's own*
exclude list names (``node_modules/``, ``.venv/``, ``__pycache__/``,
``.agent/logs/`` and the harness's own history, ``.agent/log/``,
``.agent/progress.md`` and ``.agent/inbox/``, by default) and files larger than
``max_file_bytes``. The exclude
list comes from the user's configuration only. Nothing inside the workspace can
change it: ``.gitignore`` files are deliberately **not** honoured, because the agent
can write them, and because ignored files (``.env``, local databases) are exactly
the ones the user's own git cannot bring back. ``.git`` directories are never
captured, but the *files* of nested repositories and submodules are (git alone would
record only a commit pointer). Content is stored byte for byte: line-ending
conversion, filters and ``ident`` are switched off whatever ``.gitattributes`` says.
Of the permission bits, git keeps the executable bit (POSIX). Anything excluded is
neither saved nor touched by a restore.

**Links.** Nothing is ever read, written or deleted *through* a link. Every snapshot
first finds the links in the workspace: symbolic links, and on Windows also
junctions and volume mount points, which git itself would walk like ordinary
directories. Paths beneath a link are never staged, and index entries left beneath
a path that has become a link are dropped. On POSIX a symbolic link is stored as a
link (its target text). On Windows links are left out of snapshots altogether,
since git cannot recreate them reliably there. A restore is refused, with or
without ``force``, if any path it would change lies beneath a link: remove the link
and retry.

On file systems that fold case (Windows, default macOS), renaming a file only by
case is not seen as a change.

**Restore** first snapshots the current state (so a restore can itself be undone),
then moves the tracked files to the target with git's checkout rules: it refuses to
overwrite a file that is in the way but in no snapshot, instead of destroying it
(``force`` overrides that, for restores a person asked for).

**Undo** is a cursor over the *step* snapshots. Each snapshot taken before a write
step is an undo target; undoing restores it and steps the cursor back, a new write
step resets it. See :func:`undo_targets`.

**Concurrency.** Every operation holds the store's file lock, so two processes on
one workspace take turns. A git process killed by a timeout or a crash can leave an
``index.lock`` behind; since the store lock is held whenever git runs, such a file is
stale by definition and is removed when the lock is next taken.

Needs git 2.32 or newer on the host (2.37 or newer for fast bulk adds).
"""

import asyncio
import contextlib
import hashlib
import json
import os
import re
import stat
import sys
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import Any, Final, NewType

from atrox.core.clock import Clock
from atrox.core.errors import (
    LockTimeout,
    NothingToUndo,
    SandboxError,
    SnapshotError,
    SnapshotNotFound,
)
from atrox.core.fsutil import atomic_write_text
from atrox.core.ids import IdGenerator, SessionId, ToolCallId, TurnId
from atrox.core.serialization import canonical_json
from atrox.safety._git import Git, decode_path, encode_path, stderr_text
from atrox.safety._lock import LOCK_POLL_S, FileLock
from atrox.sandbox.process import ProcessRunner

__all__ = [
    "DEFAULT_EXCLUDES",
    "FileChange",
    "GcReport",
    "RestoreResult",
    "RetentionPolicy",
    "Snapshot",
    "SnapshotDiff",
    "SnapshotId",
    "SnapshotKind",
    "SnapshotMeta",
    "SnapshotOptions",
    "SnapshotStore",
    "StoreSize",
    "store_dir_for",
    "undo_targets",
    "workspace_id_for",
]

SnapshotId = NewType("SnapshotId", str)
"""Identifies one snapshot: ``snap_<ulid>``; ids sort in creation order."""

_ID_RE: Final[re.Pattern[str]] = re.compile(r"^snap_[0-9A-HJKMNP-TV-Z]{26}$")
_SNAPSHOT_REFS: Final[str] = "refs/atrox/snapshots/"
_APPLIED_REFS: Final[str] = "refs/atrox/applied/"
_SEED_NAME: Final[str] = ".atrox-seed"
_STORE_VERSION: Final[int] = 1
_MAX_NESTING: Final[int] = 32
_MAX_WARNING_CHARS: Final[int] = 2000
_KIB: Final[int] = 1024
_MAX_LISTED: Final[int] = 5
# From this many changed paths on, blobs go into one pack instead of loose objects.
_BULK_ADD_PATHS: Final[int] = 256
# `git update-index` keeps one pack open across a whole run from this version on.
_BULK_GIT_VERSION: Final[tuple[int, int]] = (2, 37)
# Unreadable files tolerated (and reported as warnings) in one snapshot.
_MAX_UNREADABLE: Final[int] = 50
_LS_FILES_CHUNK: Final[int] = 200
_UNPROCESSED: Final[str] = "fatal: Unable to process path "
DEFAULT_EXCLUDES: Final[tuple[str, ...]] = (
    "node_modules/",
    ".venv/",
    "__pycache__/",
    ".agent/logs/",
    # The record of what happened: an undo must not rewind it.
    ".agent/log/",
    ".agent/progress.md",
    ".agent/inbox/",
    # What the agent learned: an undo of the work must not delete a fact.
    ".agent/notes/",
    ".agent/MEMORY.md",
)
"""What snapshots leave out unless the user's configuration says otherwise."""
_CONFIG_MARK: Final[str] = "# --- managed by atrox: do not edit below ---"
# The work tree's own .gitattributes must not change what is stored or restored.
_ATTRIBUTES: Final[str] = "* -text -eol -filter -ident -working-tree-encoding\n"


class SnapshotKind(StrEnum):
    """Why a snapshot was taken."""

    STEP = "step"
    """Taken before a write step; an undo target."""
    MANUAL = "manual"
    """A checkpoint that undo skips (session start, user request)."""
    PRE_RESTORE = "pre_restore"
    """The state just before a restore; written by the store itself."""


@dataclass(frozen=True, slots=True)
class SnapshotMeta:
    """Who asked for a snapshot.

    Attributes:
        session_id: The session taking the snapshot.
        turn_id: The user turn it belongs to.
        tool_call_id: The tool call about to write.
        kind: ``STEP`` for a write step (the default), ``MANUAL`` for a checkpoint
            undo should skip. ``PRE_RESTORE`` is reserved for the store.
        extra: Further string fields kept with the snapshot.
    """

    session_id: SessionId | None = None
    turn_id: TurnId | None = None
    tool_call_id: ToolCallId | None = None
    kind: SnapshotKind = SnapshotKind.STEP
    extra: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """One stored snapshot.

    Attributes:
        id: Its id.
        kind: Why it was taken.
        reason: Free text from the caller ("before bash: npm install").
        created: When it was taken (UTC).
        session_id: The session that took it.
        turn_id: The turn it belongs to.
        tool_call_id: The tool call it preceded.
        restored_to: For ``PRE_RESTORE``: the snapshot the restore went to.
        applied: For ``PRE_RESTORE``: true once that (full) restore completed.
        changes: Paths that differed from the previous snapshot when it was taken.
        warnings: Problems git reported while adding files (an unreadable file, for
            example). A snapshot with warnings may be missing those files.
        extra: Further fields from the caller.
        commit: The commit object in the shadow repository.
        tree: Its tree object; equal trees mean equal content.
    """

    id: SnapshotId
    kind: SnapshotKind
    reason: str
    created: datetime
    session_id: SessionId | None
    turn_id: TurnId | None
    tool_call_id: ToolCallId | None
    restored_to: SnapshotId | None
    applied: bool
    changes: int
    warnings: tuple[str, ...]
    extra: Mapping[str, str]
    commit: str
    tree: str


@dataclass(frozen=True, slots=True)
class FileChange:
    """One file in a diff.

    Attributes:
        path: Path relative to the workspace, with ``/`` separators.
        added: Lines added, or ``None`` for a binary file.
        deleted: Lines deleted, or ``None`` for a binary file.
    """

    path: str
    added: int | None
    deleted: int | None


@dataclass(frozen=True, slots=True)
class SnapshotDiff:
    """The difference between two snapshots.

    Attributes:
        files: Per-file line counts (complete, never capped).
        patch: Unified diff text, at most ``SnapshotOptions.diff_max_bytes`` long.
        truncated: True if ``patch`` was cut at the cap.
    """

    files: tuple[FileChange, ...]
    patch: str
    truncated: bool


@dataclass(frozen=True, slots=True)
class RestoreResult:
    """What a restore, undo or rewind did.

    Attributes:
        restored: The snapshot the workspace now matches.
        undo_snapshot: The snapshot of the state just before; restore it to take the
            restore back.
    """

    restored: SnapshotId
    undo_snapshot: SnapshotId


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """Which snapshots :meth:`SnapshotStore.gc` keeps.

    A snapshot is removed if it is not among the newest ``keep_last_per_session`` of
    its session, *or* if it is older than ``max_age``. The newest snapshot of the
    store is always kept.

    Attributes:
        keep_last_per_session: Snapshots kept per session (at least 1).
        max_age: Age limit; ``None`` keeps snapshots of any age.
    """

    keep_last_per_session: int = 200
    max_age: timedelta | None = timedelta(days=30)


@dataclass(frozen=True, slots=True)
class GcReport:
    """The result of a garbage collection.

    Attributes:
        removed: Ids of the snapshots that were dropped.
        bytes_before: Size of the store's objects before.
        bytes_after: Size after packing and pruning.
    """

    removed: tuple[SnapshotId, ...]
    bytes_before: int
    bytes_after: int


@dataclass(frozen=True, slots=True)
class StoreSize:
    """How much a store holds.

    Attributes:
        bytes: Disk space of the stored objects (loose and packed).
        objects: Number of stored objects.
        snapshots: Number of snapshots.
    """

    bytes: int
    objects: int
    snapshots: int


@dataclass(frozen=True, slots=True)
class SnapshotOptions:
    """Settings of a :class:`SnapshotStore`.

    Attributes:
        max_file_bytes: Files larger than this are left out of snapshots (and left
            alone by restores). ``None`` captures files of any size.
        excludes: The complete list of patterns snapshots leave out, in
            ``.gitignore`` syntax, relative to the workspace root. This is the only
            ignore list there is: the composition root must fill it from *user-level*
            configuration, never from a project file or anything else inside the
            workspace, or the agent could decide what undo covers.
        git_executable: The git program.
        git_timeout_s: Deadline of one git call.
        bulk_timeout_s: Deadline of the calls that scale with the amount of data:
            adding many files (the first snapshot of a large tree), the checkout of
            a restore, and the repack in :meth:`SnapshotStore.gc`.
        lock_timeout_s: How long an operation waits for another process's operation.
        diff_max_bytes: Cap on the patch text of :meth:`SnapshotStore.diff`.
    """

    max_file_bytes: int | None = 50 * 1024 * 1024
    excludes: tuple[str, ...] = DEFAULT_EXCLUDES
    git_executable: str = "git"
    git_timeout_s: float = 120.0
    bulk_timeout_s: float = 900.0
    lock_timeout_s: float = 60.0
    diff_max_bytes: int = 256 * 1024


@dataclass(frozen=True, slots=True)
class _Change:
    """One path that differs from the index: ``?`` untracked, ``C`` changed, ``R`` removed."""

    tag: str
    path: str


@dataclass(frozen=True, slots=True)
class _Taken:
    id: SnapshotId
    commit: str
    tree: str = ""


@dataclass(frozen=True, slots=True)
class _Staged:
    """The work tree as staged for a snapshot: its tree and what was staged."""

    tree: str
    counted: frozenset[str]
    warnings: tuple[str, ...]


def workspace_id_for(workspace: Path) -> str:
    """Return the stable id of a workspace: a hash of its resolved path.

    Case-folded where the file system is, so one directory always has one id. The
    snapshot store is keyed by it and audit records carry it.
    """
    resolved = os.path.normcase(str(workspace.resolve()))
    return hashlib.sha256(resolved.encode("utf-8", "surrogateescape")).hexdigest()[:20]


def store_dir_for(home: Path, workspace: Path) -> Path:
    """Return the snapshot store directory for ``workspace`` under the ATROX home."""
    return home / "snapshots" / workspace_id_for(workspace)


def undo_targets(
    snapshots: Sequence[Snapshot], session: SessionId | None = None
) -> tuple[Snapshot, ...]:
    """Return the snapshots successive undos would restore, nearest first.

    ``snapshots`` is the store's history, oldest first. The rules:

    * a ``STEP`` snapshot (of ``session``, if given) is an undo target;
    * a completed restore to snapshot *T* puts the cursor just before *T*: the next
      undo goes to the step before the one just undone, and a restore of a
      ``PRE_RESTORE`` snapshot ("redo") makes the undone step undoable again;
    * everything else is skipped.

    So ``[s1, s2]`` undoes to ``s2`` then ``s1``; after the first undo and a new
    step ``s3``, it undoes to ``s3`` and then ``s1`` (``s2`` was already undone).
    """
    index = {snapshot.id: position for position, snapshot in enumerate(snapshots)}
    targets: list[Snapshot] = []
    position = len(snapshots) - 1
    while position >= 0:
        snapshot = snapshots[position]
        if snapshot.kind is SnapshotKind.STEP and session in (None, snapshot.session_id):
            targets.append(snapshot)
            position -= 1
        elif (
            snapshot.kind is SnapshotKind.PRE_RESTORE
            and snapshot.applied
            and snapshot.restored_to in index
        ):
            position = min(index[snapshot.restored_to], position) - 1
        else:
            position -= 1
    return tuple(targets)


class SnapshotStore:
    """Snapshots, restore, undo and retention for one workspace.

    All methods are coroutines and safe to call from several tasks or processes;
    they run one at a time per workspace. Paths in arguments and results are
    relative to the workspace and use ``/``.
    """

    def __init__(  # noqa: PLR0913 - constructor injection, all keyword-only
        self,
        *,
        workspace: Path,
        home: Path,
        runner: ProcessRunner,
        clock: Clock,
        ids: IdGenerator,
        options: SnapshotOptions | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        """Create a store for ``workspace``; nothing touches the disk until first use.

        Args:
            workspace: The workspace directory on the host.
            home: The ATROX home; the store goes under ``<home>/snapshots``.
            runner: Runs git (the composition root passes the sandbox layer's
                ``AsyncioProcessRunner``).
            clock: Time source for timestamps, lock waits and retention.
            ids: Makes snapshot ids.
            options: Limits and timeouts.
            environ: Environment git inherits ``PATH`` and friends from; defaults to
                the process environment. ``GIT_*`` variables in it are ignored.

        Raises:
            SnapshotError: If the store would lie inside the workspace.
        """
        self._options: Final[SnapshotOptions] = (
            options if options is not None else SnapshotOptions()
        )
        self._workspace: Final[Path] = workspace.resolve()
        self._store: Final[Path] = store_dir_for(home.resolve(), self._workspace)
        if self._store.is_relative_to(self._workspace):
            raise SnapshotError(
                f"the snapshot store ({self._store}) must be outside the workspace "
                f"({self._workspace}): the agent could otherwise rewrite its own history"
            )
        self._git_dir: Final[Path] = self._store / "git"
        self._clock: Final[Clock] = clock
        self._ids: Final[IdGenerator] = ids
        self._git: Final[Git] = Git(
            runner,
            executable=self._options.git_executable,
            git_dir=self._git_dir,
            work_tree=self._workspace,
            empty_config=self._store / "empty",
            base_env=environ if environ is not None else os.environ,
            timeout_s=self._options.git_timeout_s,
        )

    @property
    def workspace(self) -> Path:
        """The resolved workspace directory."""
        return self._workspace

    @property
    def store_dir(self) -> Path:
        """The directory that holds this workspace's shadow repository."""
        return self._store

    # --- public API ------------------------------------------------------------------

    async def snapshot(self, reason: str, meta: SnapshotMeta | None = None) -> SnapshotId:
        """Capture the current state of the workspace.

        Args:
            reason: Why, in a few words; shown by ``/rewind``.
            meta: Who is asking (session, turn, tool call) and the snapshot kind.

        Returns:
            The id of the new snapshot. :meth:`list` gives its details, including any
            warnings about files that could not be read. A ``STEP`` snapshot whose
            content equals the latest snapshot's (also a ``STEP``) is not stored
            again: that snapshot's id is returned, so undo never lands on a state
            that is the same as the one before it.

        Raises:
            SnapshotError: If git fails or times out.
            LockTimeout: If another process held the store for too long.
        """
        details = meta if meta is not None else SnapshotMeta()
        if details.kind is SnapshotKind.PRE_RESTORE:
            raise SnapshotError("PRE_RESTORE snapshots are taken by restore() only")
        async with self._locked():
            staged = await self._stage_tree()
            if details.kind is SnapshotKind.STEP:
                snapshots = await self._all()
                latest = snapshots[-1] if snapshots else None
                if (
                    latest is not None
                    and latest.kind is SnapshotKind.STEP
                    and latest.tree == staged.tree
                ):
                    # Nothing changed since the last step snapshot: the step in
                    # between wrote nothing, so there is nothing to undo for it.
                    return latest.id
            return (await self._record(staged, reason, details, details.kind, None)).id

    async def list(self, session: SessionId | None = None) -> tuple[Snapshot, ...]:
        """Return the stored snapshots, oldest first.

        Args:
            session: Only snapshots of this session; ``None`` for all.
        """
        async with self._locked():
            snapshots = await self._all()
        if session is None:
            return snapshots
        return tuple(snapshot for snapshot in snapshots if snapshot.session_id == session)

    async def diff(self, a: SnapshotId, b: SnapshotId) -> SnapshotDiff:
        """Describe what changed from snapshot ``a`` to snapshot ``b``.

        Returns:
            Per-file line counts and a unified diff, the latter capped at
            ``SnapshotOptions.diff_max_bytes``.

        Raises:
            SnapshotNotFound: If either id is unknown.
        """
        async with self._locked():
            known = {snapshot.id: snapshot for snapshot in await self._all()}
            old, new = _require(known, a), _require(known, b)
            common = ("diff-tree", "-r", "--no-renames", "--no-ext-diff", "--no-textconv")
            counts = await self._git.run(*common, "--numstat", "-z", old.tree, new.tree)
            patch = await self._git.run(
                *common,
                "-p",
                "--no-color",
                old.tree,
                new.tree,
                max_output_bytes=self._options.diff_max_bytes,
                allow_truncated=True,
            )
        files: list[FileChange] = []
        for item in counts.stdout.split(b"\0"):
            added, _, rest = item.partition(b"\t")
            deleted, _, path = rest.partition(b"\t")
            if path:
                files.append(FileChange(decode_path(path), _count(added), _count(deleted)))
        return SnapshotDiff(
            files=tuple(files),
            patch=patch.stdout.decode("utf-8", "replace"),
            truncated=patch.truncated,
        )

    async def restore(
        self,
        snapshot_id: SnapshotId,
        paths: Iterable[str] | None = None,
        *,
        meta: SnapshotMeta | None = None,
        force: bool = False,
    ) -> RestoreResult:
        """Bring the workspace (or some paths of it) back to a snapshot.

        The current state is snapshotted first, so the restore can be taken back by
        restoring ``RestoreResult.undo_snapshot``. Files that no snapshot covers
        (ignored, excluded, too large) are left alone; if one of them is in the way
        of a file to restore, the restore fails without changing anything, unless
        ``force`` is set.

        Args:
            snapshot_id: The snapshot to go back to.
            paths: Files or directories, relative to the workspace, to restore;
                ``None`` restores everything. Under a restored directory, files that
                the snapshot does not have are deleted.
            meta: Session, turn and tool call to record on the pre-restore snapshot.
            force: Overwrite files that are in the way even though no snapshot holds
                their current content. **That content is lost for good**: it cannot
                be undone. Only for a restore a *person* asked for and confirmed
                (``/rewind --force``). The engine and every agent-facing tool must
                never pass it: undo exists to recover from the agent, and must not
                become a way for the agent to destroy data.

        Raises:
            SnapshotNotFound: If ``snapshot_id`` is unknown.
            SnapshotError: If a path is outside the workspace, git fails, or
                (without ``force``) a file in no snapshot would be overwritten.
        """
        selected = None if paths is None else [_relative(path) for path in paths]
        if selected is not None and not selected:
            raise SnapshotError("restore() needs at least one path, or None for all")
        async with self._locked():
            target = _require({s.id: s for s in await self._all()}, snapshot_id)
            return await self._restore(target, selected, meta, force=force)

    async def undo(
        self, session: SessionId | None = None, *, meta: SnapshotMeta | None = None
    ) -> RestoreResult:
        """Undo the last write step: restore the snapshot taken just before it.

        Same as ``rewind(1)``. Calling it again undoes the step before that.

        Raises:
            NothingToUndo: If no write step is left to undo.
        """
        return await self.rewind(1, session, meta=meta)

    async def rewind(
        self,
        steps: int,
        session: SessionId | None = None,
        *,
        meta: SnapshotMeta | None = None,
        force: bool = False,
    ) -> RestoreResult:
        """Undo the last ``steps`` write steps in one restore.

        Step snapshots with the same content as the workspace has now are passed
        over (the steps after them wrote nothing), so an undo always changes the
        workspace when it can.

        Args:
            steps: How many write steps to go back (at least 1).
            session: Only count this session's steps; ``None`` counts all.
            meta: Recorded on the pre-restore snapshot.
            force: As for :meth:`restore`; only for a restore a person asked for.

        Raises:
            NothingToUndo: If fewer than ``steps`` steps can be undone; its
                ``available`` says how many can.
            SnapshotError: If ``steps`` is less than 1, or the restore fails.
        """
        if steps < 1:
            raise SnapshotError(f"rewind needs a positive step count, got {steps}")
        async with self._locked():
            staged = await self._stage_tree()
            targets = list(undo_targets(await self._all(), session))
            while targets and targets[0].tree == staged.tree:
                targets.pop(0)
            if len(targets) < steps:
                raise NothingToUndo(
                    f"asked to undo {steps} step(s) but only {len(targets)} can be undone",
                    available=len(targets),
                )
            target = targets[steps - 1]
            before = await self._record(
                staged,
                f"before restore to {target.id}",
                meta if meta is not None else SnapshotMeta(),
                SnapshotKind.PRE_RESTORE,
                target.id,
            )
            return await self._restore(target, None, meta, force=force, before=before)

    async def gc(self, policy: RetentionPolicy | None = None) -> GcReport:
        """Drop snapshots the retention policy no longer keeps and reclaim the space.

        Also packs the store, which keeps snapshots fast after many small writes;
        call it at session start or end.

        Raises:
            SnapshotError: If git fails, or the policy keeps fewer than one snapshot.
        """
        rules = policy if policy is not None else RetentionPolicy()
        if rules.keep_last_per_session < 1:
            raise SnapshotError("keep_last_per_session must be at least 1")
        async with self._locked():
            snapshots = await self._all()
            before = (await self._size(len(snapshots))).bytes
            doomed = _expired(snapshots, rules, self._clock.now())
            if doomed:
                commands = "".join(
                    f"delete {_SNAPSHOT_REFS}{snapshot.id}\n"
                    + (f"delete {_APPLIED_REFS}{snapshot.id}\n" if snapshot.applied else "")
                    for snapshot in doomed
                )
                await self._git.run("update-ref", "--stdin", stdin=commands.encode("ascii"))
            await self._git.run(
                "gc", "--quiet", "--prune=now", timeout_s=self._options.bulk_timeout_s
            )
            after = (await self._size(len(snapshots) - len(doomed))).bytes
        return GcReport(
            removed=tuple(snapshot.id for snapshot in doomed),
            bytes_before=before,
            bytes_after=after,
        )

    async def size(self) -> StoreSize:
        """Report the disk space and the number of snapshots of this store."""
        async with self._locked():
            return await self._size(len(await self._all()))

    # --- locking and set-up ----------------------------------------------------------

    @contextlib.asynccontextmanager
    async def _locked(self) -> AsyncIterator[None]:
        """Hold the store lock, with the repository initialised and free of stale locks."""
        lock = FileLock(self._store / "lock")
        deadline = self._clock.monotonic() + self._options.lock_timeout_s
        try:
            while not lock.try_acquire():
                if self._clock.monotonic() >= deadline:
                    raise LockTimeout(
                        f"the snapshot store of {self._workspace} is in use by another process"
                    )
                await self._clock.sleep(LOCK_POLL_S)
        except OSError as exc:
            raise SnapshotError(f"cannot create the snapshot store {self._store}: {exc}") from exc
        try:
            self._remove_stale_git_locks()
            await self._ensure_repository()
            yield
        except SandboxError as exc:
            raise SnapshotError(f"cannot run git: {exc}") from exc
        except OSError as exc:
            raise SnapshotError(f"snapshot store I/O failed: {exc}") from exc
        finally:
            lock.release()

    def _remove_stale_git_locks(self) -> None:
        stale = [self._git_dir / name for name in ("index.lock", "HEAD.lock", "packed-refs.lock")]
        heads = self._git_dir / "refs" / "heads"
        if heads.is_dir():
            stale.extend(heads.glob("*.lock"))
        for path in stale:
            with contextlib.suppress(OSError):
                path.unlink()

    async def _ensure_repository(self) -> None:
        marker = self._store / "store.json"
        if marker.exists():
            return
        if not self._workspace.is_dir():
            raise SnapshotError(f"the workspace {self._workspace} is not a directory")
        atomic_write_text(self._store / "empty", "")
        await self._git.run("init", "--quiet", "--initial-branch=atrox")
        config = self._git_dir / "config"
        text = config.read_text(encoding="utf-8").split(_CONFIG_MARK)[0].rstrip("\n")
        atomic_write_text(config, f"{text}\n{_CONFIG_MARK}\n{self._config_text()}")
        atomic_write_text(self._git_dir / "info" / "attributes", _ATTRIBUTES)
        blob = await self._git.run("hash-object", "-w", "--stdin")
        atomic_write_text(
            marker,
            canonical_json(
                {
                    "version": _STORE_VERSION,
                    "workspace": str(self._workspace),
                    "empty_blob": blob.stdout.decode("ascii").strip(),
                }
            )
            + "\n",
        )

    def _config_text(self) -> str:
        empty = _config_quote(self._store / "empty")
        lines = [
            "[core]",
            "\tautocrlf = false",
            "\tsafecrlf = false",
            "\tlogAllRefUpdates = false",
            "\tquotePath = false",
            "\tlongPaths = true",
            "\tfscache = true",
            "\tpreloadIndex = true",
            "\tfsmonitor = false",
            f"\thooksPath = {_config_quote(self._store / 'no-hooks')}",
            f"\texcludesFile = {empty}",
            f"\tattributesFile = {empty}",
        ]
        if os.name != "nt":
            lines += ["\tfileMode = true", "\tsymlinks = true"]
        lines += [
            "[index]",
            "\tversion = 4",
            "[gc]",
            "\tauto = 0",
            "[maintenance]",
            "\tauto = false",
            "[advice]",
            "\taddEmbeddedRepo = false",
            "[commit]",
            "\tgpgSign = false",
        ]
        return "\n".join(lines) + "\n"

    def _sync_excludes(self, oversize: Iterable[str], links: Iterable[str]) -> bool:
        """Write the store's exclude file if its content changed; say whether it did.

        The file holds the configured patterns plus one exact pattern per file over
        the size limit and (on Windows) per link. It is passed to git explicitly;
        git's standard ignore sources, the workspace's ``.gitignore`` files among
        them, are never consulted.
        """
        exact = sorted({*oversize, *(links if os.name == "nt" else ())})
        lines = ["# managed by atrox", *self._options.excludes]
        lines += [_literal_pattern(path) for path in exact if "\n" not in path]
        wanted = "\n".join(lines) + "\n"
        target = self._store / "excludes"
        try:
            if target.read_text(encoding="utf-8") == wanted:
                return False
        except (OSError, ValueError):
            pass
        atomic_write_text(target, wanted)
        return True

    def _read_list(self, name: str) -> tuple[str, ...]:
        """Read one of the store's JSON lists of paths (empty if missing)."""
        try:
            data = json.loads((self._store / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return ()
        if not isinstance(data, list):
            return ()
        return tuple(item for item in data if isinstance(item, str))

    def _write_list(self, name: str, paths: Iterable[str]) -> None:
        atomic_write_text(self._store / name, canonical_json(sorted(paths)) + "\n")

    def _empty_blob(self) -> str:
        data = json.loads((self._store / "store.json").read_text(encoding="utf-8"))
        return str(data["empty_blob"])

    # --- taking a snapshot -----------------------------------------------------------

    async def _changes(self) -> tuple[_Change, ...]:
        """List changed, removed and untracked paths, by the store's excludes only.

        Two read-only git calls, run side by side: ``diff-files`` compares the index
        with the work tree (multi-threaded ``lstat``; much faster than ``ls-files
        --modified`` on large trees), and ``ls-files --others`` walks the tree for
        untracked files, with the store's exclude file as its only ignore source.
        """
        tracked, others = await asyncio.gather(
            self._git.run("diff-files", "-z", "--name-status", "--no-renames"),
            self._git.run(
                "ls-files", "-z", "--others", f"--exclude-from={self._store / 'excludes'}"
            ),
        )
        fields = tracked.stdout.split(b"\0")
        changes = [
            _Change("R" if status == b"D" else "C", decode_path(raw))
            for status, raw in zip(fields[0::2], fields[1::2], strict=False)
            if raw
        ]
        changes += [_Change("?", decode_path(raw)) for raw in others.stdout.split(b"\0") if raw]
        return tuple(changes)

    async def _take(
        self,
        reason: str,
        meta: SnapshotMeta,
        kind: SnapshotKind,
        restored_to: SnapshotId | None,
    ) -> _Taken:
        """Snapshot the work tree; the caller holds the lock."""
        staged = await self._stage_tree()
        return await self._record(staged, reason, meta, kind, restored_to)

    async def _stage_tree(self) -> "_Staged":
        """Bring the index in line with the work tree and write its tree object."""
        # The search for links and git's listing run side by side. The listing uses
        # the links known from the last snapshot; if the search finds a different
        # set (and links are excluded on this platform), it is listed once more.
        known_links = self._read_list("links.json")
        oversize = frozenset(self._read_list("oversize.json"))
        self._sync_excludes(oversize, known_links)
        links, changes = await asyncio.gather(
            asyncio.to_thread(
                _find_links, self._workspace, _prunable_names(self._options.excludes)
            ),
            self._changes(),
        )
        if self._sync_excludes(oversize, links):
            changes = await self._changes()
        changes = await self._seed_nested_repositories(changes)
        now_oversize = await self._oversize(changes, oversize)
        if now_oversize != oversize:
            self._write_list("oversize.json", now_oversize)
            if self._sync_excludes(now_oversize, links):
                # A file that shrank below the limit is only listed with the new excludes.
                changes = await self._changes()

        link_set = frozenset(links)
        beneath = [change.path for change in changes if _beneath_link(change.path, link_set)]
        dropped = [c.path for c in changes if c.tag != "?" and c.path in now_oversize]
        if links and (beneath or tuple(links) != known_links):
            dropped += await self._tracked_at_links(links)
        if dropped:
            await self._git.run(
                "update-index",
                "--force-remove",
                "-z",
                "--stdin",
                stdin=b"".join(encode_path(path) + b"\0" for path in dropped),
            )
        if tuple(links) != known_links:
            self._write_list("links.json", links)

        skip = {*beneath, *dropped, *now_oversize}
        # Tracked paths first: a file that became a directory (or the reverse) has to
        # leave the index before the paths that take its place are added.
        stage = [
            c.path
            for c in sorted(changes, key=lambda change: change.tag == "?")
            if c.path not in skip and not c.path.endswith("/")
        ]
        warnings = await self._stage(stage) if stage else ()
        tree = (await self._git.run("write-tree")).stdout.decode("ascii").strip()
        return _Staged(tree=tree, counted=frozenset({*stage, *dropped}), warnings=warnings)

    async def _record(
        self,
        staged: "_Staged",
        reason: str,
        meta: SnapshotMeta,
        kind: SnapshotKind,
        restored_to: SnapshotId | None,
    ) -> _Taken:
        """Store the staged tree as a snapshot; the caller holds the lock."""
        tree, counted, warnings = staged.tree, staged.counted, staged.warnings
        snapshot_id = SnapshotId(f"snap_{self._ids.ulid()}")
        now = self._clock.now()
        record: dict[str, Any] = {
            "v": _STORE_VERSION,
            "id": snapshot_id,
            "kind": kind.value,
            "reason": reason,
            "created": now.isoformat(timespec="microseconds"),
            "session_id": meta.session_id,
            "turn_id": meta.turn_id,
            "tool_call_id": meta.tool_call_id,
            "restored_to": restored_to,
            "changes": sum(1 for name in counted if not name.endswith("/" + _SEED_NAME)),
            "warnings": list(warnings),
            "extra": dict(meta.extra),
        }
        message = f"atrox snapshot {snapshot_id}\n\n{canonical_json(record)}\n"
        stamp = f"@{int(now.timestamp())} +0000"
        made = await self._git.run(
            "commit-tree",
            tree,
            stdin=message.encode("utf-8"),
            env={"GIT_AUTHOR_DATE": stamp, "GIT_COMMITTER_DATE": stamp},
        )
        commit = made.stdout.decode("ascii").strip()
        await self._git.run(
            "update-ref",
            "--stdin",
            stdin=f"create {_SNAPSHOT_REFS}{snapshot_id} {commit}\n".encode(),
        )
        return _Taken(snapshot_id, commit, tree)

    async def _stage(self, paths: Sequence[str]) -> tuple[str, ...]:
        """Bring the index entries of ``paths`` in line with the work tree.

        ``git update-index`` takes the exact list of paths, so no ignore rule of any
        kind is involved. It stops at the first file it cannot read; that file is
        then left out (and reported as a warning) and the rest is staged again.

        Git normally writes one loose object file per new blob, which is slow for
        thousands of files (minutes on Windows). For a bulk add, blobs are streamed
        into a single pack instead: git does that for files above
        ``core.bigFileThreshold``, so the threshold is lowered for this one call
        (where git keeps one pack open for the whole run). It is not lowered in
        general, because each such call makes a pack of its own and many tiny packs
        would slow every later lookup until the next ``gc``.

        Returns:
            One warning per file that could not be read.

        Raises:
            SnapshotError: If git fails for any other reason, or too many files are
                unreadable.
        """
        bulk = len(paths) >= _BULK_ADD_PATHS and await self._bulk_capable()
        remaining = list(paths)
        warnings: list[str] = []
        while True:
            result = await self._git.run(
                "update-index",
                "--add",
                "--remove",
                "-z",
                "--stdin",
                stdin=b"".join(encode_path(path) + b"\0" for path in remaining),
                check=False,
                timeout_s=self._options.bulk_timeout_s if bulk else None,
                env={
                    "GIT_CONFIG_COUNT": "1",
                    "GIT_CONFIG_KEY_0": "core.bigFileThreshold",
                    "GIT_CONFIG_VALUE_0": "1",
                }
                if bulk
                else None,
            )
            if result.exit_code == 0:
                return tuple(warnings)
            message = stderr_text(result)
            failed = next(
                (
                    line.removeprefix(_UNPROCESSED)
                    for line in reversed(message.splitlines())
                    if line.startswith(_UNPROCESSED)
                ),
                None,
            )
            if failed not in remaining or len(warnings) >= _MAX_UNREADABLE:
                raise SnapshotError(
                    f"git update-index failed with status {result.exit_code}: {message}"
                )
            remaining.remove(failed)
            warnings.append(f"not captured: {failed}: {message[-_MAX_WARNING_CHARS:]}")

    async def _bulk_capable(self) -> bool:
        """True if this git keeps one pack open across an ``update-index`` run."""
        result = await self._git.run("version")
        match = re.search(rb"(\d+)\.(\d+)", result.stdout)
        return match is not None and (int(match.group(1)), int(match.group(2))) >= (
            _BULK_GIT_VERSION
        )

    async def _seed_nested_repositories(self, changes: tuple[_Change, ...]) -> tuple[_Change, ...]:
        """Make git treat nested repositories as plain directories.

        Git does not look inside a directory that has its own ``.git``: it lists it
        as one untracked path ending in ``/``. It only does so while the index has
        nothing under the directory, so each nested repository gets one placeholder
        index entry and is then listed file by file like any directory. The
        placeholder names no real file, shows up as removed, and is dropped again
        when the changes are staged.
        """
        seeded: set[str] = set()
        for _ in range(_MAX_NESTING):
            nested = [
                change.path
                for change in changes
                if change.tag == "?" and change.path.endswith("/") and change.path not in seeded
            ]
            if not nested:
                break
            blob = self._empty_blob()
            lines = b"".join(
                f"100644 {blob}\t".encode("ascii") + encode_path(path + _SEED_NAME) + b"\0"
                for path in nested
            )
            await self._git.run("update-index", "--add", "-z", "--index-info", stdin=lines)
            seeded.update(nested)
            changes = await self._changes()
        return changes

    async def _oversize(
        self, changes: Sequence[_Change], previous: frozenset[str]
    ) -> frozenset[str]:
        """Return the files over the size limit among the changes and the known ones."""
        limit = self._options.max_file_bytes
        if limit is None:
            return frozenset()
        candidates = [change.path for change in changes if not change.path.endswith("/")]
        return await asyncio.to_thread(_oversize, self._workspace, [*candidates, *previous], limit)

    async def _tracked_at_links(self, links: Sequence[str]) -> tuple[str, ...]:
        """Return the index entries that lie beneath a link (and, on Windows, at one).

        They are left over from before the path became a link. Keeping them would
        make git read, and a later restore delete, files *through* the link.
        """
        found: list[str] = []
        for start in range(0, len(links), _LS_FILES_CHUNK):
            chunk = links[start : start + _LS_FILES_CHUNK]
            specs = [f"{link}/" for link in chunk]
            if os.name == "nt":
                specs += chunk
            result = await self._git.run("ls-files", "-z", "--", *specs)
            found += [decode_path(item) for item in result.stdout.split(b"\0") if item]
        return tuple(found)

    # --- reading the history ---------------------------------------------------------

    async def _all(self) -> tuple[Snapshot, ...]:
        result = await self._git.run(
            "for-each-ref",
            "--format=%(refname)%00%(objectname)%00%(tree)%00%(contents)%01",
            "refs/atrox/",
        )
        applied: set[str] = set()
        rows: list[tuple[str, str, str, str]] = []
        for chunk in result.stdout.decode("utf-8", "replace").split("\x01"):
            parts = chunk.lstrip("\n").split("\0")
            if len(parts) != len(("ref", "commit", "tree", "message")):
                continue
            ref, commit, tree, message = parts
            if ref.startswith(_APPLIED_REFS):
                applied.add(ref.removeprefix(_APPLIED_REFS))
            elif ref.startswith(_SNAPSHOT_REFS):
                rows.append((ref.removeprefix(_SNAPSHOT_REFS), commit, tree, message))
        snapshots = [
            snapshot
            for name, commit, tree, message in rows
            if (snapshot := _decode(name, commit, tree, message, name in applied)) is not None
        ]
        return tuple(sorted(snapshots, key=lambda snapshot: snapshot.id))

    async def _size(self, snapshots: int) -> StoreSize:
        result = await self._git.run("count-objects", "-v")
        numbers: dict[str, int] = {}
        for line in result.stdout.decode("ascii", "replace").splitlines():
            key, _, value = line.partition(": ")
            if value.strip().isdigit():
                numbers[key] = int(value)
        return StoreSize(
            bytes=(numbers.get("size", 0) + numbers.get("size-pack", 0)) * _KIB,
            objects=numbers.get("count", 0) + numbers.get("in-pack", 0),
            snapshots=snapshots,
        )

    # --- restoring -------------------------------------------------------------------

    async def _restore(
        self,
        target: Snapshot,
        paths: Sequence[str] | None,
        meta: SnapshotMeta | None,
        *,
        force: bool = False,
        before: _Taken | None = None,
    ) -> RestoreResult:
        """Restore ``target``; the caller holds the lock.

        ``before`` is the pre-restore snapshot if the caller has taken it already.
        """
        if before is None:
            before = await self._take(
                f"before restore to {target.id}",
                meta if meta is not None else SnapshotMeta(),
                SnapshotKind.PRE_RESTORE,
                target.id,
            )
        try:
            await self._clear_the_way(before, target, paths, force=force)
            if paths is None:
                # A two-tree merge is what `git checkout` does: it moves every tracked
                # file from `before` to `target`, and stops before touching anything
                # if a file that is in neither would be overwritten.
                await self._git.run(
                    "read-tree",
                    "-m",
                    "-u",
                    before.commit,
                    target.commit,
                    timeout_s=self._options.bulk_timeout_s,
                )
                done = f"create {_APPLIED_REFS}{before.id} {before.commit}\n"
                await self._git.run("update-ref", "--stdin", stdin=done.encode("ascii"))
            else:
                await self._git.run(
                    "restore",
                    f"--source={target.commit}",
                    "--staged",
                    "--worktree",
                    "--pathspec-from-file=-",
                    "--pathspec-file-nul",
                    stdin=b"\0".join(encode_path(path) for path in paths),
                    timeout_s=self._options.bulk_timeout_s,
                )
        except SnapshotError as exc:
            raise SnapshotError(
                f"restore to {target.id} failed: {exc}. The state before the attempt is "
                f"saved as {before.id}."
            ) from exc
        return RestoreResult(restored=target.id, undo_snapshot=before.id)

    async def _clear_the_way(
        self, before: _Taken, target: Snapshot, paths: Sequence[str] | None, *, force: bool
    ) -> None:
        """Fail if the restore would go through a link or over an unsaved file.

        Two checks on the paths that differ between ``before`` (the state just
        captured) and the target:

        * No changed path may lie beneath a link (symbolic link, junction, mount
          point). Git would create or delete files through it, outside the
          workspace. This is refused even with ``force``.
        * A path the target has and ``before`` has not must not exist in the
          workspace. If it does, it is a file snapshots leave out (excluded or over
          the size limit) and overwriting it could not be undone. With ``force``
          such files are deleted first, so the restore behaves the same on every
          git version.
        """
        listed = await self._git.run(
            "diff-tree",
            "-r",
            "-z",
            "--no-renames",
            "--name-status",
            before.commit,
            target.commit,
            "--",
            *(paths if paths is not None else ()),
        )
        fields = [decode_path(item) for item in listed.stdout.split(b"\0") if item]
        changed = list(zip(fields[0::2], fields[1::2], strict=False))
        through = await asyncio.to_thread(
            _link_ancestors, self._workspace, [name for _, name in changed]
        )
        if through:
            raise SnapshotError(
                f"would change files beneath a link ({_shown(through)}); nothing is written "
                "or deleted through links: remove the link and retry"
            )
        added = [name for status, name in changed if status == "A"]
        leaving = frozenset(name for status, name in changed if status == "D")
        blocked = await asyncio.to_thread(_unsaved, self._workspace, added, leaving)
        if blocked and force:
            await asyncio.to_thread(_remove_files, self._workspace, blocked)
        elif blocked:
            raise SnapshotError(
                f"would overwrite files that are in no snapshot ({_shown(blocked)}); "
                "move them away and retry"
            )


def _shown(paths: Sequence[str]) -> str:
    """Name the first few of ``paths`` for an error message."""
    more = f" and {len(paths) - _MAX_LISTED} more" if len(paths) > _MAX_LISTED else ""
    return ", ".join(paths[:_MAX_LISTED]) + more


def _is_link(info: os.stat_result) -> bool:
    """True for a symbolic link and, on Windows, a junction or volume mount point.

    ``info`` must come from ``lstat`` (or ``DirEntry.stat(follow_symlinks=False)``).
    Other reparse points (cloud placeholders, deduplicated files) are ordinary files
    to every program and are not links.
    """
    if stat.S_ISLNK(info.st_mode):
        return True
    if sys.platform == "win32":
        return bool(info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT) and (
            info.st_reparse_tag in (stat.IO_REPARSE_TAG_SYMLINK, stat.IO_REPARSE_TAG_MOUNT_POINT)
        )
    else:
        return False


def _entry_kind(entry: "os.DirEntry[str]") -> tuple[bool, bool]:
    """Return ``(is a link, is a real directory)`` for a directory entry.

    Answered from what the directory listing already returned, without a system
    call per file: the entry type on POSIX, the file attributes on Windows.
    """
    if sys.platform == "win32":
        info = entry.stat(follow_symlinks=False)
        return _is_link(info), stat.S_ISDIR(info.st_mode)
    else:
        if entry.is_symlink():
            return True, False
        return False, entry.is_dir(follow_symlinks=False)


def _find_links(workspace: Path, prune: frozenset[str]) -> list[str]:
    """Return every link in the workspace, sorted, without ever entering one.

    ``.git`` directories and directories named in ``prune`` (excluded from snapshots
    anyway) are not searched.
    """
    links: list[str] = []
    pending = [""]
    while pending:
        parent = pending.pop()
        try:
            entries = os.scandir(workspace / parent if parent else workspace)
        except OSError:
            continue
        with entries:
            for entry in entries:
                try:
                    linked, directory = _entry_kind(entry)
                except OSError:
                    continue
                if linked:
                    links.append(f"{parent}/{entry.name}" if parent else entry.name)
                elif directory and entry.name != ".git" and entry.name not in prune:
                    pending.append(f"{parent}/{entry.name}" if parent else entry.name)
    return sorted(links)


def _prunable_names(excludes: Sequence[str]) -> frozenset[str]:
    """Return the plain directory names among the exclude patterns (``name/``)."""
    return frozenset(
        pattern[:-1]
        for pattern in excludes
        if pattern.endswith("/") and not set(pattern[:-1]) & set("/*?[]!\\")
    )


def _beneath_link(path: str, links: frozenset[str]) -> bool:
    """True if a proper ancestor of ``path`` is one of ``links``."""
    if not links:
        return False
    parts = path.rstrip("/").split("/")
    return any("/".join(parts[:end]) in links for end in range(1, len(parts)))


def _link_ancestors(workspace: Path, paths: Sequence[str]) -> list[str]:
    """Return the directories above ``paths`` that are links on disk right now."""
    checked: dict[str, bool] = {}
    for path in paths:
        parts = path.split("/")
        for end in range(1, len(parts)):
            ancestor = "/".join(parts[:end])
            if ancestor not in checked:
                try:
                    checked[ancestor] = _is_link(os.lstat(workspace / ancestor))
                except (OSError, ValueError):
                    checked[ancestor] = False
    return sorted(ancestor for ancestor, linked in checked.items() if linked)


def _require(known: Mapping[SnapshotId, Snapshot], snapshot_id: SnapshotId) -> Snapshot:
    if _ID_RE.match(snapshot_id) is None or snapshot_id not in known:
        raise SnapshotNotFound(f"no snapshot {snapshot_id!r}")
    return known[snapshot_id]


def _decode(name: str, commit: str, tree: str, message: str, applied: bool) -> Snapshot | None:
    """Rebuild a snapshot from its ref name and commit message; ``None`` if foreign."""
    if _ID_RE.match(name) is None:
        return None
    try:
        data = json.loads(message.strip().rsplit("\n", 1)[-1])
        if not isinstance(data, dict) or data.get("id") != name:
            return None
        session, turn, call = (
            _text(data.get(k)) for k in ("session_id", "turn_id", "tool_call_id")
        )
        restored_to = _text(data.get("restored_to"))
        return Snapshot(
            id=SnapshotId(name),
            kind=SnapshotKind(data["kind"]),
            reason=str(data.get("reason", "")),
            created=datetime.fromisoformat(data["created"]),
            session_id=SessionId(session) if session is not None else None,
            turn_id=TurnId(turn) if turn is not None else None,
            tool_call_id=ToolCallId(call) if call is not None else None,
            restored_to=SnapshotId(restored_to) if restored_to is not None else None,
            applied=applied,
            changes=int(data.get("changes", 0)),
            warnings=tuple(str(item) for item in data.get("warnings", ())),
            extra={str(key): str(value) for key, value in dict(data.get("extra", {})).items()},
            commit=commit,
            tree=tree,
        )
    except (ValueError, KeyError, TypeError):
        return None


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _count(field_bytes: bytes) -> int | None:
    return int(field_bytes) if field_bytes.isdigit() else None


def _expired(
    snapshots: Sequence[Snapshot], policy: RetentionPolicy, now: datetime
) -> tuple[Snapshot, ...]:
    """Return the snapshots ``policy`` drops (never the newest one)."""
    seen: dict[SessionId | None, int] = {}
    doomed: list[Snapshot] = []
    for position, snapshot in enumerate(reversed(snapshots)):
        rank = seen.get(snapshot.session_id, 0)
        seen[snapshot.session_id] = rank + 1
        too_many = rank >= policy.keep_last_per_session
        too_old = policy.max_age is not None and now - snapshot.created > policy.max_age
        if position and (too_many or too_old):
            doomed.append(snapshot)
    return tuple(reversed(doomed))


def _oversize(workspace: Path, paths: Sequence[str], limit: int) -> frozenset[str]:
    """Return those of ``paths`` that are regular files larger than ``limit`` bytes."""
    found: set[str] = set()
    for path in paths:
        try:
            info = os.lstat(workspace / path)
        except (OSError, ValueError):
            continue
        if stat.S_ISREG(info.st_mode) and info.st_size > limit:
            found.add(path)
    return frozenset(found)


def _unsaved(workspace: Path, added: Sequence[str], leaving: frozenset[str]) -> list[str]:
    """Return what a restore would destroy without any snapshot holding it.

    ``added`` are the paths the restore creates, ``leaving`` the tracked files it
    deletes. A file or link already at an added path is unsaved. A directory there
    is fine as long as every file in it is one the restore deletes anyway (a
    directory being replaced by a file); any other file inside it is unsaved.
    """
    found: list[str] = []
    for name in added:
        try:
            info = os.lstat(workspace / name)
        except (OSError, ValueError):
            continue
        if not stat.S_ISDIR(info.st_mode) or _is_link(info):
            found.append(name)
            continue
        for directory, subdirs, files in os.walk(workspace / name):
            inside = Path(directory).relative_to(workspace).as_posix()
            linked = [sub for sub in subdirs if _is_link(os.lstat(Path(directory) / sub))]
            subdirs[:] = [sub for sub in subdirs if sub not in linked]
            found += [
                f"{inside}/{entry}"
                for entry in [*files, *linked]
                if f"{inside}/{entry}" not in leaving
            ]
    return found


def _remove_files(workspace: Path, paths: Sequence[str]) -> None:
    """Delete files and links (not directories) so a forced restore can replace them."""
    for path in paths:
        full = workspace / path
        if full.is_symlink() or full.is_file():
            full.unlink()


def _relative(path: str) -> str:
    """Validate a caller's path and return it relative to the workspace, with ``/``."""
    pure = PurePosixPath(path.replace("\\", "/") if os.name == "nt" else path)
    if pure.is_absolute() or ".." in pure.parts or not pure.parts or ":" in pure.parts[0]:
        raise SnapshotError(f"not a path inside the workspace: {path!r}")
    return pure.as_posix()


def _literal_pattern(path: str) -> str:
    """Return a ``.gitignore`` pattern that matches exactly ``path``."""
    escaped = re.sub(r"([\\*?\[\]])", r"\\\1", path)
    if escaped.endswith(" "):
        escaped = escaped[:-1] + "\\ "
    return "/" + escaped


def _config_quote(path: Path) -> str:
    """Quote a path as a git config value."""
    text = path.as_posix().replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'
