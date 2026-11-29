"""Layer L3: ``atrox.safety``.

Policy engine, taint tracking, snapshots and the audit log. Independent of
the other L3 packages.

* :mod:`~atrox.safety.snapshots` - ``SnapshotStore``: shadow-git snapshots of the
  workspace, restore, undo/rewind, retention.
* :mod:`~atrox.safety.audit` - ``AuditLog``: the append-only, hash-chained audit log.
* :mod:`~atrox.safety.errors` - the layer's exceptions.

Both stores live under the ATROX home on the host, outside the workspace and outside
the sandbox, and both stay on when guardrails are off.
"""

from atrox.safety.audit import (
    GENESIS_HASH,
    RECOVERY_ACTION,
    Actor,
    AuditHead,
    AuditIssue,
    AuditLog,
    AuditOptions,
    AuditRecord,
    Decision,
    IssueKind,
    Json,
    VerifyReport,
)
from atrox.safety.errors import (
    AuditError,
    LockTimeout,
    NothingToUndo,
    SafetyError,
    SnapshotError,
    SnapshotNotFound,
)
from atrox.safety.snapshots import (
    FileChange,
    GcReport,
    RestoreResult,
    RetentionPolicy,
    Snapshot,
    SnapshotDiff,
    SnapshotId,
    SnapshotKind,
    SnapshotMeta,
    SnapshotOptions,
    SnapshotStore,
    StoreSize,
    store_dir_for,
    undo_targets,
)

__all__ = [
    "GENESIS_HASH",
    "RECOVERY_ACTION",
    "Actor",
    "AuditError",
    "AuditHead",
    "AuditIssue",
    "AuditLog",
    "AuditOptions",
    "AuditRecord",
    "Decision",
    "FileChange",
    "GcReport",
    "IssueKind",
    "Json",
    "LockTimeout",
    "NothingToUndo",
    "RestoreResult",
    "RetentionPolicy",
    "SafetyError",
    "Snapshot",
    "SnapshotDiff",
    "SnapshotError",
    "SnapshotId",
    "SnapshotKind",
    "SnapshotMeta",
    "SnapshotNotFound",
    "SnapshotOptions",
    "SnapshotStore",
    "StoreSize",
    "VerifyReport",
    "store_dir_for",
    "undo_targets",
]
