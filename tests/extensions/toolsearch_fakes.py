"""Fakes for the tool-search tests: a recording tool and a source that can change."""

from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from atrox.core import ToolResult, ToolSpec
from atrox.extensions.toolsearch import ToolEntry
from atrox.sandbox.backend import WORKSPACE_ROOT

ISSUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "repo": {"type": "string", "description": "owner/name"},
        "title": {"type": "string"},
        "labels": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["repo", "title"],
    "additionalProperties": False,
}


class FakeTool:
    """A tool in the shape of the ``Tool`` protocol that records its runs."""

    def __init__(
        self,
        name: str,
        description: str = "",
        parameters: Mapping[str, Any] | None = None,
        *,
        read_only: bool = False,
    ) -> None:
        self.spec = ToolSpec(
            name=name,
            description=description or f"Does {name}.",
            parameters=dict(parameters) if parameters is not None else {"type": "object"},
        )
        self.read_only = read_only
        self.is_outward_facing = True
        self.runs: list[dict[str, Any]] = []

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        del workspace_root
        return [str(args["path"])] if "path" in args else []

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        del ctx
        self.runs.append(dict(args))
        return ToolResult.ok(f"{self.spec.name} ran")


def entry(  # noqa: PLR0913 - one keyword per field a test may set
    name: str,
    description: str = "",
    parameters: Mapping[str, Any] | None = None,
    *,
    source: str | None = None,
    kind: str = "mcp",
    always_load: bool = False,
    definition_hash: str = "",
) -> ToolEntry:
    """Build an entry; the source defaults to the ``mcp__<source>__`` part of the name."""
    parts = name.split("__")
    return ToolEntry(
        tool=FakeTool(name, description, parameters),
        source=source if source is not None else (parts[1] if len(parts) > 2 else "local"),
        kind=kind,
        always_load=always_load,
        definition_hash=definition_hash,
    )


class MutableSource:
    """A ``ToolSource`` whose tools a test replaces with :meth:`set`."""

    def __init__(self, entries: Sequence[ToolEntry] = ()) -> None:
        self._entries: tuple[ToolEntry, ...] = tuple(entries)
        self._revision = 0
        self.reads = 0

    def revision(self) -> int:
        return self._revision

    def entries(self) -> Sequence[ToolEntry]:
        self.reads += 1
        return self._entries

    def set(self, entries: Sequence[ToolEntry]) -> None:
        self._entries = tuple(entries)
        self._revision += 1


class Notices:
    """Collects ``notify(code, message, details)`` calls."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, str, dict[str, Any]]] = []

    def __call__(self, code: str, message: str, details: Mapping[str, Any]) -> None:
        self.seen.append((code, message, dict(details)))

    @property
    def codes(self) -> list[str]:
        return [code for code, _, _ in self.seen]


def github(count: int = 5) -> list[ToolEntry]:
    """Return ``count`` tools of an MCP server called ``github``."""
    catalogue = [
        ("create_issue", "Create a new issue in a repository. Needs write access.", ISSUE_SCHEMA),
        ("list_issues", "List the issues of a repository.", None),
        ("get_pull_request", "Get one pull request with its review state.", None),
        ("merge_pull_request", "Merge a pull request.", None),
        ("search_code", "Search code across repositories.", None),
        ("create_branch", "Create a branch from a commit.", None),
    ]
    return [
        entry(f"mcp__github__{name}", description, schema)
        for name, description, schema in catalogue[:count]
    ]
