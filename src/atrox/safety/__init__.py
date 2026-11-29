"""Layer L3: ``atrox.safety``.

Policy engine, taint tracking, snapshots and the audit log. Independent of
the other L3 packages.

* :mod:`~atrox.safety.policy` - ``Policy`` (the deterministic deny/ask/allow
  decision), ``PolicyGate`` (modes, session approvals, asking a person, auditing),
  the guardrails master switch and the denial limits.
* :mod:`~atrox.safety.rules` - the permission rule language and its matcher.
* :mod:`~atrox.safety.commands` - which shell commands always need a person.
* :mod:`~atrox.safety.shell` - the conservative shell reader behind both.
* :mod:`~atrox.safety.paths` - files the host later runs, the memory files, and
  real path locations.
* :mod:`~atrox.safety.taint` - ``TaintTracker``: whether the session has read
  untrusted content (web, MCP servers, network fetches, an untrusted workspace).
* :mod:`~atrox.safety.integrity` - ``DurableFiles``: the memory, instruction and
  host-executed files (git config and hooks with git's indirection files, editor,
  CI and agent configuration), verified before and after every tool call and
  restored when changed without leave.
* :mod:`~atrox.safety.quarantine` - ``Quarantine``: the rejected versions those
  restores threw away, kept for the user (``atrox integrity``).
* :mod:`~atrox.safety.snapshots` - ``SnapshotStore``: shadow-git snapshots of the
  workspace, restore, undo/rewind, retention.
* :mod:`~atrox.safety.audit` - ``AuditLog``: the append-only, hash-chained audit log.

The layer's exceptions (``SafetyError`` and its subclasses) are defined in
:mod:`atrox.core.errors` and re-exported here.

Both stores live under the ATROX home on the host, outside the workspace and outside
the sandbox, and both stay on when guardrails are off.
"""

from atrox.core.errors import (
    AuditError,
    LockTimeout,
    NothingToUndo,
    SafetyError,
    SnapshotError,
    SnapshotNotFound,
)
from atrox.safety.audit import (
    ARCHIVE_ACTION,
    GENESIS_HASH,
    RECOVERY_ACTION,
    Actor,
    ArchivePolicy,
    ArchiveReport,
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
from atrox.safety.commands import (
    EXPLORE_COMMANDS_HINT,
    Finding,
    classify_command,
    read_only_refusal,
)
from atrox.safety.integrity import (
    FILE_CHANGE_KIND,
    INSTRUCTION_NAMES,
    INSTRUCTION_PATHS,
    MEMORY_PATHS,
    DurableFiles,
    IntegrityManifest,
    ScanLimits,
    StartReport,
    check_at_start,
    restore_quarantined,
)
from atrox.safety.paths import PathResolver, SandboxPathResolver, host_executed
from atrox.safety.policy import (
    BUILTIN_RULES,
    DEFAULT_MEMORY_TOOLS,
    ApprovalChoice,
    ApprovalOrigin,
    ApprovalPrompt,
    ApprovalResponder,
    ApprovalResponse,
    BuiltinRule,
    DenialLimits,
    DenialTracker,
    PermissionMode,
    Policy,
    PolicyDecision,
    PolicyGate,
    PolicyStatus,
    SessionRule,
    UnattendedResponder,
)
from atrox.safety.quarantine import (
    MAX_QUARANTINED,
    Quarantine,
    QuarantinedFile,
    QuarantineListing,
)
from atrox.safety.rules import Action, Effect, Pattern, Rule, RuleSource, parse_pattern
from atrox.safety.snapshots import (
    DEFAULT_EXCLUDES,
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
    workspace_id_for,
)
from atrox.safety.taint import (
    DEFAULT_TRUSTED_TOOLS,
    TaintKind,
    TaintSource,
    TaintSources,
    TaintState,
    TaintTracker,
    inbox_occupied,
)

__all__ = [
    "ARCHIVE_ACTION",
    "BUILTIN_RULES",
    "DEFAULT_EXCLUDES",
    "DEFAULT_MEMORY_TOOLS",
    "DEFAULT_TRUSTED_TOOLS",
    "EXPLORE_COMMANDS_HINT",
    "FILE_CHANGE_KIND",
    "GENESIS_HASH",
    "INSTRUCTION_NAMES",
    "INSTRUCTION_PATHS",
    "MAX_QUARANTINED",
    "MEMORY_PATHS",
    "RECOVERY_ACTION",
    "Action",
    "Actor",
    "ApprovalChoice",
    "ApprovalOrigin",
    "ApprovalPrompt",
    "ApprovalResponder",
    "ApprovalResponse",
    "ArchivePolicy",
    "ArchiveReport",
    "AuditError",
    "AuditHead",
    "AuditIssue",
    "AuditLog",
    "AuditOptions",
    "AuditRecord",
    "BuiltinRule",
    "Decision",
    "DenialLimits",
    "DenialTracker",
    "DurableFiles",
    "Effect",
    "FileChange",
    "Finding",
    "GcReport",
    "IntegrityManifest",
    "IssueKind",
    "Json",
    "LockTimeout",
    "NothingToUndo",
    "PathResolver",
    "Pattern",
    "PermissionMode",
    "Policy",
    "PolicyDecision",
    "PolicyGate",
    "PolicyStatus",
    "Quarantine",
    "QuarantineListing",
    "QuarantinedFile",
    "RestoreResult",
    "RetentionPolicy",
    "Rule",
    "RuleSource",
    "SafetyError",
    "SandboxPathResolver",
    "ScanLimits",
    "SessionRule",
    "Snapshot",
    "SnapshotDiff",
    "SnapshotError",
    "SnapshotId",
    "SnapshotKind",
    "SnapshotMeta",
    "SnapshotNotFound",
    "SnapshotOptions",
    "SnapshotStore",
    "StartReport",
    "StoreSize",
    "TaintKind",
    "TaintSource",
    "TaintSources",
    "TaintState",
    "TaintTracker",
    "UnattendedResponder",
    "VerifyReport",
    "check_at_start",
    "classify_command",
    "host_executed",
    "inbox_occupied",
    "parse_pattern",
    "read_only_refusal",
    "restore_quarantined",
    "store_dir_for",
    "undo_targets",
    "workspace_id_for",
]
