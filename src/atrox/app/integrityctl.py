"""The quarantine of rejected file versions: ``atrox integrity list|show|restore``.

The integrity check (``atrox.safety.integrity``) keeps every version of a
host-executed or instruction file it undid (``atrox.safety.quarantine``). These
functions let the user look at them and put one back. Restoring is the user's
explicit act: it is recorded in the audit log before the file is written, and the
bytes are taken into the workspace's manifest as approved.

Outside a session, a restore is refused while a session is using the workspace: that
session's check would take the restored file for a foreign change. Inside one,
``Session.restore_quarantined`` uses the session's own manifest.
"""

from pathlib import Path

from atrox.app.paths import AppPaths
from atrox.app.safetyctl import audit_log
from atrox.core import AtroxConfig
from atrox.safety import (
    IntegrityManifest,
    QuarantinedFile,
    QuarantineListing,
    SafetyError,
    ScanLimits,
    restore_quarantined,
    workspace_id_for,
)

__all__ = [
    "integrity_manifest",
    "quarantine_listing",
    "quarantined_version",
    "restore_quarantined_version",
    "scan_limits",
]


def integrity_manifest(config: AtroxConfig, workspace: Path) -> IntegrityManifest:
    """Open the integrity manifest of ``workspace`` under the ATROX home of ``config``.

    Raises:
        SafetyError: If the stored manifest is damaged.
    """
    directory = AppPaths.from_config(config).integrity / workspace_id_for(workspace)
    return IntegrityManifest(directory, workspace, limits=scan_limits(config))


def scan_limits(config: AtroxConfig) -> ScanLimits:
    """The caps of the integrity check's scans, from the user's ``[integrity]``."""
    caps = config.integrity
    return ScanLimits(
        tree_entries=caps.max_tree_entries,
        hash_seconds=caps.max_hash_seconds,
        git_dirs=caps.max_git_dirs,
        includes=caps.max_includes,
        nested_directories=caps.max_nested_directories,
    )


def quarantine_listing(config: AtroxConfig, workspace: Path) -> QuarantineListing:
    """The rejected versions kept for ``workspace``, oldest first.

    Raises:
        SafetyError: If the manifest or the quarantine index is damaged.
    """
    return integrity_manifest(config, workspace).quarantine.listing()


def quarantined_version(
    config: AtroxConfig, workspace: Path, file_id: str
) -> tuple[QuarantinedFile, bytes]:
    """The record and the bytes of the version ``file_id``.

    Raises:
        SafetyError: If there is no such version or its bytes are damaged.
    """
    return integrity_manifest(config, workspace).quarantine.data(file_id)


def restore_quarantined_version(
    config: AtroxConfig, workspace: Path, file_id: str, *, by: str = "user"
) -> QuarantinedFile:
    """Put the version ``file_id`` back at its path (outside a session).

    Raises:
        SafetyError: If a session is using the workspace, there is no such
            version, the audit log cannot be written or the file cannot be.
    """
    manifest = integrity_manifest(config, workspace)
    if manifest.session_running():
        raise SafetyError(
            "an ATROX session is using this workspace; restore from that session, or end it first"
        )
    return restore_quarantined(
        manifest, file_id, audit=audit_log(config, workspace=workspace), by=by
    )
