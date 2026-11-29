"""Pinned trust for project-defined MCP servers.

A stdio MCP server is a command that runs on the user's machine with the user's
rights (version 1 of ATROX starts user-configured servers on the host, as other
harnesses do; running them in containers is a later option). A server defined in
the user's own ``~/.atrox/mcp.json`` was put there by the user. A server defined by
a *project* file (``.mcp.json``, ``.atrox/mcp.json``) was put there by whoever
wrote the repository, by a ``git pull``, or by an agent in an earlier session, so
it starts only after the user has approved it.

Approval is pinned to the definition, not given to the project as a whole. What
is stored is a fingerprint (see ``config.definition_fingerprint``): a SHA-256 over
the server's transport, command, arguments, environment (names and values),
working directory, URL, headers and OAuth settings, exactly as written in the
file, with ``${VAR}`` references unexpanded. Any change to any of them gives a
different fingerprint, and the server goes back to waiting for approval, flagged
as changed.

The approvals live in ``<atrox home>/mcp/trust.json``, outside every project, so
a repository cannot approve itself::

    {"version": 1,
     "projects": {"/home/u/work/demo": {"docs": "9f2c...", "db": "41aa..."}}}

A missing or damaged file means nothing is approved. This module only keeps the
record; asking the user is the front end's job::

    store = McpTrustStore(home)
    loaded = load_mcp_config(home=home, project_dir=project, env=os.environ)
    for pending in loaded.pending_trust:        # show pending.config, ask
        store.approve(project, pending.config.name, pending.fingerprint)
"""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from atrox.core.fsutil import atomic_write_text

__all__ = ["TRUST_FILE", "McpTrustStore"]

TRUST_FILE: Final[tuple[str, ...]] = ("mcp", "trust.json")
"""Path of the approvals file below the ATROX home directory."""

_VERSION: Final[int] = 1
_MAX_BYTES: Final[int] = 4 * 1024 * 1024


class McpTrustStore:
    """The record of which project server definitions the user has approved."""

    def __init__(self, home: Path, *, file: tuple[str, ...] = TRUST_FILE) -> None:
        """Use ``<home>/mcp/trust.json``; the file is created on the first approval.

        Args:
            home: The ATROX home directory.
            file: The approvals file below ``home``. Other project-defined commands
                (hooks) keep their approvals in a file of their own, in the same
                format.
        """
        self._path: Final[Path] = home.joinpath(*file)

    @property
    def path(self) -> Path:
        """The approvals file."""
        return self._path

    def approved(self, project_dir: Path) -> Mapping[str, str]:
        """Return ``{server name: approved fingerprint}`` for one project."""
        return dict(self._read().get(_project_key(project_dir), {}))

    def is_approved(self, project_dir: Path, name: str, fingerprint: str) -> bool:
        """Return whether exactly this definition of ``name`` was approved for the project."""
        return self.approved(project_dir).get(name) == fingerprint

    def approve(self, project_dir: Path, name: str, fingerprint: str) -> None:
        """Record the user's approval of one server definition.

        Args:
            project_dir: The project the definition belongs to.
            name: The server's name.
            fingerprint: ``PendingServer.fingerprint`` of the definition shown to
                the user.

        Raises:
            OSError: The approvals file cannot be written.
        """
        projects = self._read()
        projects.setdefault(_project_key(project_dir), {})[name] = fingerprint
        self._write(projects)

    def revoke(self, project_dir: Path, name: str | None = None) -> None:
        """Forget the approval of one server, or of every server of the project.

        Raises:
            OSError: The approvals file cannot be written.
        """
        projects = self._read()
        key = _project_key(project_dir)
        if key not in projects:
            return
        if name is None:
            del projects[key]
        else:
            projects[key].pop(name, None)
            if not projects[key]:
                del projects[key]
        self._write(projects)

    def _read(self) -> dict[str, dict[str, str]]:
        try:
            with self._path.open("rb") as handle:
                raw = handle.read(_MAX_BYTES + 1)
            data: Any = json.loads(raw) if len(raw) <= _MAX_BYTES else None
        except (OSError, ValueError, RecursionError):
            return {}  # missing or damaged: nothing is approved
        projects = data.get("projects") if isinstance(data, dict) else None
        if not isinstance(projects, dict):
            return {}
        return {
            str(project): {
                str(name): fingerprint
                for name, fingerprint in servers.items()
                if isinstance(fingerprint, str)
            }
            for project, servers in projects.items()
            if isinstance(servers, dict)
        }

    def _write(self, projects: Mapping[str, Mapping[str, str]]) -> None:
        document = {"version": _VERSION, "projects": projects}
        atomic_write_text(self._path, json.dumps(document, indent=2, sort_keys=True) + "\n")


def _project_key(project_dir: Path) -> str:
    """The project's resolved path, in the case-insensitive form on Windows."""
    try:
        resolved = project_dir.resolve()
    except OSError:
        resolved = project_dir.absolute()
    return os.path.normcase(str(resolved))
