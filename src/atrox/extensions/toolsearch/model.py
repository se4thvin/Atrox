"""Value types of the tool catalogue: entries, sources, settings, availability.

``extensions`` and ``tools`` are L3 peers (``docs/ARCHITECTURE.md`` section 2.2), so
this package does not name ``atrox.tools.base.Tool``. :class:`CatalogueTool` has the
same members; an object that satisfies one satisfies the other, and a test in
``tests/extensions`` keeps the two in step.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Any, Final, Protocol

from atrox.core.messages import ToolResult, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.core.statemachine import StateMachine
from atrox.sandbox.backend import WORKSPACE_ROOT

__all__ = [
    "AVAILABILITY_TRANSITIONS",
    "CALL_TOOL_NAME",
    "OWN_TOOL_NAMES",
    "TOOL_SEARCH_NAME",
    "Availability",
    "CatalogueTool",
    "ToolEntry",
    "ToolSearchSettings",
    "ToolSource",
    "new_availability_machine",
    "spec_hash",
]


TOOL_SEARCH_NAME: Final[str] = "tool_search"
CALL_TOOL_NAME: Final[str] = "call_tool"
OWN_TOOL_NAMES: Final[frozenset[str]] = frozenset({TOOL_SEARCH_NAME, CALL_TOOL_NAME})
"""Names no source may offer a tool under: they are this package's own tools."""


class CatalogueTool(Protocol):
    """A tool as the catalogue holds it: the members of ATROX's ``Tool`` protocol."""

    @property
    def spec(self) -> ToolSpec:
        """Name, description and argument schema."""
        ...

    @property
    def read_only(self) -> bool:
        """True if the tool never changes anything."""
        ...

    @property
    def is_outward_facing(self) -> bool:
        """True if the tool can act outside the sandbox."""
        ...

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the workspace paths a call with ``args`` reads or writes."""
        ...

    async def run(self, args: Mapping[str, Any], ctx: Any) -> ToolResult:
        """Run the tool; failures the model should see are error results."""
        ...


def spec_hash(spec: ToolSpec) -> str:
    """Return the SHA-256 (hex) of what the model is told about a tool.

    Used for tools whose source has no hash of its own (an MCP tool carries the
    hash of the definition as its server sent it).
    """
    payload = canonical_json(
        {"name": spec.name, "description": spec.description, "parameters": spec.parameters}
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ToolEntry:
    """One tool offered by an extension, with what the loading policy needs.

    Attributes:
        tool: The tool.
        source: Name of where it comes from (the MCP server, the plugin).
        kind: What kind of source that is: ``mcp`` or ``plugin``.
        always_load: The source asked for its tools never to be deferred.
        defer: The source asked for this tool always to be deferred while tool
            search is on, however few tools it offers (its definition holds
            words the prefix should not carry, or it is rarely needed).
        definition_hash: Hash of the tool's definition. A different hash for the
            same name later in the session means the definition changed.
    """

    tool: CatalogueTool
    source: str
    kind: str = "mcp"
    always_load: bool = False
    definition_hash: str = ""
    defer: bool = False

    @property
    def name(self) -> str:
        """The model-facing tool name."""
        return self.tool.spec.name

    @property
    def group(self) -> tuple[str, str]:
        """``(kind, source)``: what the catalogue groups and sorts by."""
        return (self.kind, self.source)

    @property
    def digest(self) -> str:
        """``definition_hash``, or the hash of the spec when the source gave none."""
        return self.definition_hash or spec_hash(self.tool.spec)


class ToolSource(Protocol):
    """Something that offers tools and may change its offer during a session."""

    def revision(self) -> int:
        """Return a number that changes whenever :meth:`entries` would differ."""
        ...

    def entries(self) -> Sequence[ToolEntry]:
        """Return the tools offered right now."""
        ...


@dataclass(frozen=True, slots=True)
class ToolSearchSettings:
    """How tools are split into loaded and deferred, and the bounds of the search.

    Mirrors the ``[tool_search]`` configuration section
    (``atrox.core.config.ToolSearchConfig``).

    Attributes:
        enabled: With ``False`` nothing is deferred: every tool is loaded and
            there is no ``tool_search``.
        always_load: Tool-name patterns (``fnmatch`` style, e.g.
            ``mcp__github__get_*``) that are always loaded.
        small_source_max_tools: A source offering at most this many tools has all
            of them loaded (deferring three tools saves less than the two extra
            tool definitions cost). ``0`` switches the rule off.
        catalogue_max_tokens: Largest catalogue put into the prompt prefix.
        summary_chars: Longest one-line summary of a tool in the catalogue.
        max_results: Definitions ``tool_search`` returns when the model gives no
            ``max_results``.
        max_results_limit: Largest ``max_results`` accepted; larger values are
            lowered to it.
        result_max_tokens: Largest ``tool_search`` result. Kept below the tier-0
            output cap, so a result is never cut in the middle of a schema.
        pinned_max_tokens: Total size of the ``tool_search`` results of a session
            that are pinned (never masked by tier 1). ``0`` pins nothing.
    """

    enabled: bool = True
    always_load: tuple[str, ...] = ()
    small_source_max_tools: int = 3
    catalogue_max_tokens: int = 1000
    summary_chars: int = 80
    max_results: int = 5
    max_results_limit: int = 10
    result_max_tokens: int = 1500
    pinned_max_tokens: int = 3000


class Availability(Enum):
    """Whether a catalogued tool can be called right now."""

    ACTIVE = "active"
    CHANGED = "changed"
    REMOVED = "removed"


AVAILABILITY_TRANSITIONS: Final[Mapping[Availability, frozenset[Availability]]] = {
    Availability.ACTIVE: frozenset({Availability.CHANGED, Availability.REMOVED}),
    Availability.CHANGED: frozenset({Availability.ACTIVE, Availability.REMOVED}),
    Availability.REMOVED: frozenset({Availability.ACTIVE, Availability.CHANGED}),
}
"""``ACTIVE`` -> ``CHANGED`` when the source sends a different definition (back to
``ACTIVE`` on approval, or when the approved definition returns); -> ``REMOVED``
when the source no longer lists the tool (back when it is listed again)."""


def new_availability_machine(tool_name: str) -> StateMachine[Availability]:
    """Return an availability machine in ``ACTIVE``, named ``tool:<name>``."""
    return StateMachine(Availability.ACTIVE, AVAILABILITY_TRANSITIONS, name=f"tool:{tool_name}")
