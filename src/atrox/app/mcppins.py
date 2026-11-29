"""The MCP tool definitions the user approved, kept between sessions.

A server can change a tool's description or schema between two sessions as easily
as during one. ``docs/DESIGN.md`` section 8 promises that any change disables the
tool until the user approves it, so the approved definition hash of every tool is
kept in ``<home>/mcp/tool-pins.json``::

    {"version": 1,
     "servers": {"user/fetch": {"approved": {"mcp__fetch__fetch": "<sha256>"},
                                "pending": {"mcp__fetch__fetch": {
                                     "approved": "<sha256>", "proposed": "<sha256>"}}}}}

The key of a server is ``user/<name>`` for one of the user's own file and
``<workspace id>/<name>`` for an approved project server. The first time a tool is
seen its definition is taken as approved (the user approved the server; there is
nothing earlier to compare with). A tool seen with another hash later is disabled
and recorded under ``pending`` until it is approved, in the session
(``Session.approve_tool_change``) or with ``atrox mcp trust --tool``.

The file is written atomically; two sessions writing at once can lose one of the
two updates, which costs at most a repeated approval.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atrox.core.fsutil import atomic_write_text

__all__ = ["PINS_FILE", "PendingTool", "ToolPins", "server_key"]

PINS_FILE: Final[str] = "tool-pins.json"
_VERSION: Final[int] = 1


def server_key(name: str, *, project: str | None) -> str:
    """Return the key of a server: ``user/<name>`` or ``<workspace id>/<name>``."""
    return f"{project if project is not None else 'user'}/{name}"


@dataclass(frozen=True, slots=True)
class PendingTool:
    """A tool whose definition changed and waits for approval.

    Attributes:
        key: The server's key (:func:`server_key`).
        tool: The model-facing tool name.
        approved: The hash approved before; empty if unknown.
        proposed: The hash of the new definition.
    """

    key: str
    tool: str
    approved: str
    proposed: str

    @property
    def server(self) -> str:
        """The server's name."""
        return self.key.split("/", 1)[-1]


class ToolPins:
    """The approved tool definition hashes, per server, in ``<home>/mcp``."""

    def __init__(self, home: Path) -> None:
        """Use ``<home>/mcp/tool-pins.json``; created on the first write."""
        self.path: Final[Path] = home / "mcp" / PINS_FILE

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            # A damaged file pins nothing: the tools are taken as offered, and the
            # next write replaces it.
            return {}
        servers = data.get("servers") if isinstance(data, dict) else None
        return servers if isinstance(servers, dict) else {}

    def _write(self, servers: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({"version": _VERSION, "servers": servers}, indent=2, sort_keys=True)
        atomic_write_text(self.path, text + "\n")

    def approved(self, keys: Mapping[str, str]) -> dict[str, str]:
        """Return ``{tool: approved hash}`` of the servers ``{server name: key}``."""
        servers = self._read()
        pinned: dict[str, str] = {}
        for key in keys.values():
            entry = servers.get(key)
            tools = entry.get("approved") if isinstance(entry, dict) else None
            if isinstance(tools, dict):
                pinned.update({str(k): str(v) for k, v in tools.items()})
        return pinned

    def pending(self, keys: Mapping[str, str] | None = None) -> tuple[PendingTool, ...]:
        """Return the changes waiting for approval (of ``keys`` only, if given)."""
        wanted = set(keys.values()) if keys is not None else None
        found: list[PendingTool] = []
        for key, entry in sorted(self._read().items()):
            if wanted is not None and key not in wanted:
                continue
            tools = entry.get("pending") if isinstance(entry, dict) else None
            if not isinstance(tools, dict):
                continue
            for tool, change in sorted(tools.items()):
                if isinstance(change, dict) and change.get("proposed"):
                    found.append(
                        PendingTool(
                            key=key,
                            tool=str(tool),
                            approved=str(change.get("approved", "")),
                            proposed=str(change["proposed"]),
                        )
                    )
        return tuple(found)

    def record_seen(self, key: str, hashes: Mapping[str, str]) -> None:
        """Take tools of ``key`` that have no approved hash yet as approved."""
        servers = self._read()
        entry = servers.setdefault(key, {})
        approved = entry.setdefault("approved", {})
        new = {tool: digest for tool, digest in hashes.items() if tool not in approved}
        if new:
            approved.update(new)
            self._write(servers)

    def record_change(self, key: str, tool: str, approved: str, proposed: str) -> None:
        """Record that ``tool`` now offers ``proposed`` instead of ``approved``."""
        servers = self._read()
        entry = servers.setdefault(key, {})
        entry.setdefault("pending", {})[tool] = {"approved": approved, "proposed": proposed}
        self._write(servers)

    def approve(self, key: str, tool: str, digest: str) -> None:
        """Make ``digest`` the approved definition of ``tool`` and drop its pending change."""
        servers = self._read()
        entry = servers.setdefault(key, {})
        entry.setdefault("approved", {})[tool] = digest
        pending = entry.get("pending")
        if isinstance(pending, dict):
            pending.pop(tool, None)
        self._write(servers)
