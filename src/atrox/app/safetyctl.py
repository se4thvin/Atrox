"""Snapshots and the audit log: the session extension and the ``atrox`` operations.

**Where a snapshot is taken.** Between a tool call's approval and its execution.
The engine asks an approval gate before every call and runs the call only after
the gate allowed it, so the session's gate is wrapped in a :class:`SnapshotGate`:
whenever the wrapped gate allows a call of a tool that is not read-only (``bash``,
``edit``, ``write``, an MCP tool reached directly or through ``call_tool`` ...), the
workspace is snapshotted before the verdict is handed back. The harness's own
bookkeeping (:data:`BOOKKEEPING_TOOLS`) takes none. A denied call takes no
snapshot, a call a person approved takes it after the approval, and with
guardrails off (where the gate allows everything) snapshots are taken all the
same. Neither the engine nor the policy engine knows about it.

A snapshot that fails does not stop the call: snapshots block nothing
(``docs/DESIGN.md`` section 9). The failure is published as a ``warning`` with code
``snapshots.failed``, so the user knows that this step cannot be undone.

Snapshots are taken only when the session works on the host directory itself: the
Docker sandbox (which bind-mounts it) or the host backend. A backend handed in by
a test or an embedding program may keep its files anywhere, so nothing is
snapshotted for it. Git is needed on the host; without it the session says so once
(``snapshots.unavailable``) and runs without undo.

**The audit log** is one hash-chained log for the whole ATROX home,
``<home>/audit`` (:attr:`AppPaths.audit <atrox.app.paths.AppPaths.audit>`). The
policy gate writes every decision to it; the operations here add the user's own
acts: an undo or rewind (``snapshot.restore``) and an approved or revoked project
MCP server (``mcp.server_approved`` / ``mcp.server_revoked``).
"""

import asyncio
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.app.parts import Contribution, SessionParts, Warn
from atrox.app.paths import AppPaths
from atrox.core import AtroxConfig, AtroxError, Clock, IdGenerator, SessionId, SystemClock
from atrox.engine import ApprovalGate, ApprovalOutcome, ApprovalRequest, ApprovalVerdict
from atrox.safety import (
    Actor,
    AuditLog,
    Json,
    RestoreResult,
    SafetyError,
    Snapshot,
    SnapshotDiff,
    SnapshotId,
    SnapshotKind,
    SnapshotMeta,
    SnapshotOptions,
    SnapshotStore,
    StoreSize,
    VerifyReport,
    store_dir_for,
    undo_targets,
    workspace_id_for,
)
from atrox.safety.snapshots import DEFAULT_EXCLUDES
from atrox.sandbox import AsyncioProcessRunner, DockerBackend, HostBackend, ProcessRunner

__all__ = [
    "BOOKKEEPING_TOOLS",
    "RESTORE_ACTION",
    "SNAPSHOT_FAILED",
    "SNAPSHOT_UNAVAILABLE",
    "RewindOutcome",
    "SnapshotGate",
    "SnapshotsOverview",
    "audit_log",
    "git_available",
    "open_snapshot_store",
    "record_user_action",
    "resolve_snapshot",
    "rewind_workspace",
    "snapshot_diff",
    "snapshots_extension",
    "snapshots_overview",
    "verify_audit",
]

SNAPSHOT_FAILED: Final[str] = "snapshots.failed"
"""Warning code: a snapshot before a write step could not be taken."""
SNAPSHOT_UNAVAILABLE: Final[str] = "snapshots.unavailable"
"""Warning code: the session runs without snapshots (no git on the host)."""
RESTORE_ACTION: Final[str] = "snapshot.restore"
"""Audit action of an undo or rewind the user asked for."""

_REASON_CHARS: Final[int] = 120
BOOKKEEPING_TOOLS: Final[frozenset[str]] = frozenset({"todo", "memory_write", "skill"})
"""Tools that are not read-only but change only the harness's own records (the todo
list, a memory note, the cache copy of a skill). No snapshot is taken before them:
an undo is for the work, and undoing "the last step" should not merely take back a
note the agent wrote about it."""


def git_available(env: Mapping[str, str] | None = None, executable: str = "git") -> str | None:
    """Return the path of the git program snapshots would use, or ``None``."""
    path = env.get("PATH") if env is not None and "PATH" in env else None
    return shutil.which(executable, path=path)


def open_snapshot_store(  # noqa: PLR0913 - independent keyword options
    config: AtroxConfig,
    workspace: Path,
    *,
    clock: Clock | None = None,
    ids: IdGenerator | None = None,
    runner: ProcessRunner | None = None,
    env: Mapping[str, str] | None = None,
) -> SnapshotStore:
    """Return the snapshot store of ``workspace`` under the ATROX home of ``config``.

    Args:
        config: The configuration (``paths.home``, ``[snapshots]``).
        workspace: The project directory on this machine.
        clock: The time source; the system clock by default.
        ids: Makes snapshot ids.
        runner: Runs git; the real process runner by default.
        env: Environment git inherits ``PATH`` from. One without ``PATH`` (a test's
            small mapping) is not used; the process environment is, then.

    Raises:
        SnapshotError: If the store would lie inside the workspace.
    """
    clock = clock if clock is not None else SystemClock()
    return SnapshotStore(
        workspace=workspace,
        home=AppPaths.from_config(config).home,
        runner=runner if runner is not None else AsyncioProcessRunner(clock),
        clock=clock,
        ids=ids if ids is not None else IdGenerator(),
        options=SnapshotOptions(excludes=(*DEFAULT_EXCLUDES, *config.snapshots.extra_excludes)),
        environ=env if env is not None and "PATH" in env else None,
    )


class SnapshotGate:
    """An approval gate that snapshots the workspace before every allowed write step.

    See the module docstring for why the gate is the place.
    """

    def __init__(
        self, inner: ApprovalGate, store: SnapshotStore, *, session_id: SessionId, warn: Warn
    ) -> None:
        """Wrap ``inner``.

        Args:
            inner: The gate that decides (the policy gate, or allow-everything).
            store: The workspace's snapshot store.
            session_id: Recorded on every snapshot; undo counts by session.
            warn: Told when a snapshot could not be taken.
        """
        self._inner: Final[ApprovalGate] = inner
        self._store: Final[SnapshotStore] = store
        self._session_id: Final[SessionId] = session_id
        self._warn: Final[Warn] = warn

    @property
    def inner(self) -> ApprovalGate:
        """The gate that decides."""
        return self._inner

    async def check(self, request: ApprovalRequest) -> ApprovalVerdict:
        """Let the wrapped gate decide; snapshot first if it allows a write step."""
        verdict = await self._inner.check(request)
        if verdict.outcome is ApprovalOutcome.ALLOW:
            await self._before(request)
        return verdict

    async def wait(self, request: ApprovalRequest, approval_id: str) -> ApprovalVerdict:
        """Wait for the person's answer; snapshot first if the call was approved."""
        verdict = await self._inner.wait(request, approval_id)
        if verdict.outcome is ApprovalOutcome.ALLOW:
            await self._before(request)
        return verdict

    async def _before(self, request: ApprovalRequest) -> None:
        if request.tool.read_only or request.tool.spec.name in BOOKKEEPING_TOOLS:
            return
        summary = request.summary
        reason = f"before {summary}"
        if len(reason) > _REASON_CHARS:
            reason = reason[: _REASON_CHARS - 1] + "…"
        try:
            await self._store.snapshot(
                reason,
                SnapshotMeta(
                    session_id=self._session_id,
                    turn_id=request.turn_id,
                    tool_call_id=request.call.id,
                    extra={"tool": request.tool.spec.name},
                ),
            )
        except SafetyError as exc:
            self._warn(
                SNAPSHOT_FAILED,
                f"no snapshot could be taken before {request.call.name}, so this step "
                f"cannot be undone: {exc}",
                {"tool": request.call.name, "tool_call_id": request.call.id},
            )


async def snapshots_extension(parts: SessionParts) -> Contribution:
    """The extension that takes a snapshot before every write step of a session."""
    if not parts.config.snapshots.enabled:
        return Contribution()
    if not isinstance(parts.backend, DockerBackend | HostBackend):
        return Contribution()  # the backend's files are not (known to be) the host directory
    if git_available(parts.env) is None:
        parts.warn(
            SNAPSHOT_UNAVAILABLE,
            "git was not found on this machine: no snapshots are taken, so `atrox undo` "
            "cannot bring the workspace back. Install git 2.32 or newer",
            {},
        )
        return Contribution()
    try:
        store = open_snapshot_store(
            parts.config, parts.workspace, clock=parts.clock, ids=parts.ids, env=parts.env
        )
    except SafetyError as exc:
        parts.warn(SNAPSHOT_UNAVAILABLE, f"no snapshots are taken: {exc}", {})
        return Contribution()
    session_id, warn = parts.session_id, parts.warn

    def wrap(gate: ApprovalGate) -> ApprovalGate:
        return SnapshotGate(gate, store, session_id=session_id, warn=warn)

    return Contribution(approval_wrapper=wrap)


# --- the audit log --------------------------------------------------------------------


def audit_log(
    config: AtroxConfig, *, workspace: Path | None = None, clock: Clock | None = None
) -> AuditLog:
    """Return the audit log of the ATROX home of ``config``.

    Args:
        config: The configuration (``paths.home``).
        workspace: Stamped on the records written through the returned object;
            ``None`` for work on the whole log (verify).
        clock: The time source; the system clock by default.
    """
    return AuditLog(
        AppPaths.from_config(config).audit,
        clock=clock if clock is not None else SystemClock(),
        workspace_id=workspace_id_for(workspace) if workspace is not None else None,
    )


def verify_audit(config: AtroxConfig) -> VerifyReport:
    """Check the whole audit log: every record, the chain and the head file.

    Raises:
        AuditError: If the log cannot be read.
        LockTimeout: If another process held the log for too long.
    """
    return audit_log(config).verify()


def record_user_action(  # noqa: PLR0913 - one argument per record field
    config: AtroxConfig,
    workspace: Path,
    action: str,
    target: str,
    *,
    session_id: str | None = None,
    details: Mapping[str, Json] | None = None,
) -> str | None:
    """Write an act of the user to the audit log.

    Returns:
        ``None`` if the record was written, otherwise why it could not be. The
        act itself has happened either way; the caller tells the user.
    """
    try:
        audit_log(config, workspace=workspace).append(
            actor=Actor.USER, action=action, target=target, session_id=session_id, details=details
        )
    except (AtroxError, OSError) as exc:
        return str(exc)
    return None


# --- undo, rewind, listing ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SnapshotsOverview:
    """The snapshots of one workspace, for ``atrox snapshots list`` and ``atrox doctor``.

    Attributes:
        store_dir: Where the workspace's shadow repository is.
        snapshots: Every snapshot, oldest first; empty if there is no store yet.
        undoable: Ids of the snapshots successive undos would restore, nearest first.
        size: Disk space and object count; ``None`` if there is no store yet.
    """

    store_dir: Path
    snapshots: tuple[Snapshot, ...] = ()
    undoable: tuple[SnapshotId, ...] = ()
    size: StoreSize | None = None


def _store_of(config: AtroxConfig, workspace: Path) -> tuple[Path, bool]:
    """Return the store directory of ``workspace`` and whether a store is there."""
    directory = store_dir_for(AppPaths.from_config(config).home, workspace.resolve())
    return directory, (directory / "git").is_dir()


async def snapshots_overview(
    config: AtroxConfig, workspace: Path, *, env: Mapping[str, str] | None = None
) -> SnapshotsOverview:
    """List the snapshots of ``workspace`` without creating a store.

    Raises:
        SafetyError: If git fails or the store is in use for too long.
    """
    directory, exists = await asyncio.to_thread(_store_of, config, workspace)
    if not exists:
        return SnapshotsOverview(store_dir=directory)
    store = open_snapshot_store(config, workspace, env=env)
    snapshots = await store.list()
    return SnapshotsOverview(
        store_dir=directory,
        snapshots=snapshots,
        undoable=tuple(snapshot.id for snapshot in undo_targets(snapshots)),
        size=await store.size(),
    )


@dataclass(frozen=True, slots=True)
class RewindOutcome:
    """What an undo or rewind did (``Session.undo`` / ``Session.rewind``).

    Attributes:
        result: The snapshot restored and the one taken of the state it replaced
            (an undo of the undo restores that one).
        restored: The snapshot the workspace now matches.
        audit_problem: Why the audit record could not be written; ``None`` if it was.
    """

    result: RestoreResult
    restored: Snapshot
    audit_problem: str | None = None


async def rewind_workspace(
    config: AtroxConfig,
    workspace: Path,
    steps: int,
    *,
    force: bool = False,
    env: Mapping[str, str] | None = None,
) -> tuple[RestoreResult, Snapshot, str | None]:
    """Undo the last ``steps`` write steps of ``workspace`` (``atrox undo`` is one step).

    The steps of every session on the workspace count, newest first. The restore is
    recorded in the audit log as the user's act.

    Args:
        config: The configuration.
        workspace: The project directory on this machine.
        steps: How many write steps to go back (at least 1).
        force: Overwrite files that are in the way although no snapshot holds
            them. Their content is lost; only for a restore a person asked for.
        env: Environment git inherits ``PATH`` from.

    Returns:
        What the restore did, the snapshot the workspace now matches, and why the
        audit record could not be written (``None`` if it was).

    Raises:
        NothingToUndo: If fewer than ``steps`` steps can be undone.
        SafetyError: If the restore fails; the workspace is then unchanged.
    """
    store = open_snapshot_store(config, workspace, env=env)
    meta = SnapshotMeta(kind=SnapshotKind.MANUAL, extra={"by": "user"})
    if force:
        snapshots = await store.list()
        targets = undo_targets(snapshots)
        if steps < 1 or len(targets) < steps:
            # Let the store word the refusal.
            result = await store.rewind(steps, meta=meta)
        else:
            result = await store.restore(targets[steps - 1].id, meta=meta, force=True)
    else:
        result = await store.rewind(steps, meta=meta)
    restored = next(snapshot for snapshot in await store.list() if snapshot.id == result.restored)
    problem = await asyncio.to_thread(
        record_user_action,
        config,
        workspace,
        RESTORE_ACTION,
        result.restored,
        session_id=restored.session_id,
        details={"steps": steps, "undo_snapshot": result.undo_snapshot, "force": force},
    )
    return result, restored, problem


def resolve_snapshot(snapshots: tuple[Snapshot, ...], text: str) -> Snapshot:
    """Return the snapshot ``text`` names: a full id, or an unambiguous end of one.

    Raises:
        AtroxError: If no snapshot, or more than one, matches.
    """
    wanted = text.strip()
    matches = [
        snapshot
        for snapshot in snapshots
        if snapshot.id == wanted or (wanted and snapshot.id.endswith(wanted.upper()))
    ]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise AtroxError(f"no snapshot matches {text!r} (see `atrox snapshots list`)")
    raise AtroxError(f"{text!r} matches {len(matches)} snapshots; give more of the id")


async def snapshot_diff(
    config: AtroxConfig,
    workspace: Path,
    first: str,
    second: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> tuple[Snapshot, Snapshot, SnapshotDiff]:
    """Describe what changed between two snapshots of ``workspace``.

    Args:
        config: The configuration.
        workspace: The project directory on this machine.
        first: The older snapshot (an id or an unambiguous end of one).
        second: The newer one; ``None`` compares ``first`` with the snapshot taken
            after it (that is: what the step ``first`` preceded changed, as far
            as a later snapshot recorded it).
        env: Environment git inherits ``PATH`` from.

    Raises:
        AtroxError: If a snapshot is not found or there is nothing to compare with.
        SafetyError: If git fails.
    """
    _, exists = await asyncio.to_thread(_store_of, config, workspace)
    if not exists:
        raise AtroxError(f"{workspace} has no snapshots yet")
    store = open_snapshot_store(config, workspace, env=env)
    snapshots = await store.list()
    old = resolve_snapshot(snapshots, first)
    if second is not None:
        new = resolve_snapshot(snapshots, second)
    else:
        later = snapshots[snapshots.index(old) + 1 :]
        if not later:
            raise AtroxError(
                f"{old.id} is the newest snapshot; there is no later one to compare it with"
            )
        new = later[0]
    return old, new, await store.diff(old.id, new.id)
