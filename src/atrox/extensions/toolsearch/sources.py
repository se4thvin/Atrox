"""Tool sources for the catalogue, and the one call that sets tool search up."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from atrox.extensions.mcp.manager import McpManager
from atrox.extensions.toolsearch.catalogue import Notify, ToolCatalogue
from atrox.extensions.toolsearch.model import (
    OWN_TOOL_NAMES,
    CatalogueTool,
    ToolEntry,
    ToolSearchSettings,
    ToolSource,
)
from atrox.extensions.toolsearch.tools import CallTool, GuardedTool, ToolSearch

__all__ = ["McpToolSource", "StaticToolSource", "ToolSearchSetup", "setup_tool_search"]


class McpToolSource:
    """The tools of a session's MCP servers.

    ``revision`` is the sum of the connections' ``tools_revision`` counters, which
    only ever go up, so it changes exactly when some server's tool list did
    (a reconnect, ``notifications/tools/list_changed``, a requested refresh).
    """

    def __init__(self, manager: McpManager) -> None:
        """Create the source over ``manager``."""
        self._manager: Final[McpManager] = manager

    def revision(self) -> int:
        """Return a number that changes when any server's tool list changes."""
        return sum(connection.tools_revision for connection in self._manager.connections.values())

    def entries(self) -> Sequence[ToolEntry]:
        """Return every tool the manager knows right now."""
        return tuple(
            ToolEntry(
                tool=tool,
                source=tool.server,
                kind="mcp",
                always_load=tool.always_load,
                definition_hash=tool.definition_hash,
            )
            for tool in self._manager.tools()
        )


class StaticToolSource:
    """A fixed set of tools (a plugin's tools)."""

    def __init__(self, entries: Sequence[ToolEntry], *, reserved: Iterable[str] = ()) -> None:
        """Create the source holding ``entries``.

        Args:
            entries: The tools.
            reserved: Names the tools may not have: those of the registered tools
                (``tool_search`` and ``call_tool`` are always refused).

        Raises:
            ValueError: An entry has a reserved name, or two entries share a name.
                A plugin that ships such a tool is broken or hostile; it is
                refused when it is loaded, not silently when it is called.
        """
        taken = frozenset(reserved) | OWN_TOOL_NAMES
        names = [entry.name for entry in entries]
        clashes = sorted({name for name in names if name in taken})
        if clashes:
            raise ValueError(f"reserved tool names offered by a source: {', '.join(clashes)}")
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"tool names offered more than once: {', '.join(repeated)}")
        self._entries: Final[tuple[ToolEntry, ...]] = tuple(entries)

    def revision(self) -> int:
        """Return ``0``: the set never changes."""
        return 0

    def entries(self) -> Sequence[ToolEntry]:
        """Return the tools."""
        return self._entries


@dataclass(frozen=True, slots=True)
class ToolSearchSetup:
    """What tool search adds to a session.

    Attributes:
        catalogue: The live catalogue (for approving changed definitions).
        tools: The tools to append to the registry, in their fixed order:
            ``tool_search`` and ``call_tool`` (when tool search is on), then the
            loaded extension tools.
    """

    catalogue: ToolCatalogue
    tools: tuple[CatalogueTool, ...]


def setup_tool_search(
    sources: Sequence[ToolSource],
    settings: ToolSearchSettings | None = None,
    *,
    reserved: Iterable[str] = (),
    notify: Notify | None = None,
    pinned: Mapping[str, str] | None = None,
) -> ToolSearchSetup:
    """Build the catalogue and the tools a session's registry is extended with.

    Call it once per session, after the sources had their chance to connect
    (``McpManager.wait_started``): what is known then is what the prefix freezes.

    Args:
        sources: Where extension tools come from. With none, nothing is added.
        settings: The loading policy; the defaults when ``None``.
        reserved: The names of the tools already in the registry
            (``registry.names``); a source's tool of such a name is left out.
        notify: Told about tools that appear, disappear or change mid-session.
        pinned: Definition hashes approved in earlier sessions
            (``ToolCatalogue(pinned=...)``).
    """
    catalogue = ToolCatalogue(sources, settings, reserved=reserved, notify=notify, pinned=pinned)
    fixed: tuple[CatalogueTool, ...] = ()
    if sources and catalogue.settings.enabled:
        fixed = (ToolSearch(catalogue), CallTool(catalogue))
    loaded = tuple(GuardedTool(catalogue, entry) for entry in catalogue.loaded)
    return ToolSearchSetup(catalogue=catalogue, tools=(*fixed, *loaded))
