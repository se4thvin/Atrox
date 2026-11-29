"""The tool catalogue and ``tool_search`` (``docs/DESIGN.md`` sections 5 and 8).

A local model with a 32-49K window cannot carry dozens of MCP tool definitions in
every request, and its prompt cache does not survive a change to the tool list.
So a session's extension tools are split once, at its start:

* **loaded** tools (marked ``alwaysLoad``, matched by a configured pattern, or
  from a source with very few tools) have their definitions in the prompt prefix;
* **deferred** tools are listed one line each in a capped catalogue, which is
  part of the description of ``tool_search``.

``tool_search`` returns full definitions as a tool result and ``call_tool`` runs a
deferred tool by name, so the prefix (system prompt and tool definitions) is
byte-identical for the whole session whatever is searched, called, added, removed
or changed. ``tools`` explains why definitions are not appended to the request's
tool list.

* ``model``: entries, sources, settings, the availability state machine.
* ``catalogue``: loading policy, catalogue text, live index, mid-session changes.
* ``search``: keyword and fuzzy ranking.
* ``tools``: ``tool_search``, ``call_tool`` and the guard around loaded tools.
* ``sources``: the MCP source and :func:`setup_tool_search`.
"""

from atrox.extensions.toolsearch.catalogue import (
    NOTICE_ADDED,
    NOTICE_APPROVED,
    NOTICE_DEFINITION_CHANGED,
    NOTICE_NAME_REJECTED,
    NOTICE_REMOVED,
    NOTICE_RESTORED,
    LoadPlan,
    Notify,
    ToolCatalogue,
    plan_loading,
    render_catalogue,
    source_label,
    summarize,
)
from atrox.extensions.toolsearch.model import (
    AVAILABILITY_TRANSITIONS,
    CALL_TOOL_NAME,
    TOOL_SEARCH_NAME,
    Availability,
    CatalogueTool,
    ToolEntry,
    ToolSearchSettings,
    ToolSource,
    new_availability_machine,
    spec_hash,
)
from atrox.extensions.toolsearch.search import Match, parameter_names, rank, words
from atrox.extensions.toolsearch.sources import (
    McpToolSource,
    StaticToolSource,
    ToolSearchSetup,
    setup_tool_search,
)
from atrox.extensions.toolsearch.tools import (
    ERROR_TOOL_UNAVAILABLE,
    PINNED_METADATA_KEY,
    SELECT_PREFIX,
    CallTool,
    GuardedTool,
    RoutedCall,
    ToolSearch,
    render_definition,
)

__all__ = [
    "AVAILABILITY_TRANSITIONS",
    "CALL_TOOL_NAME",
    "ERROR_TOOL_UNAVAILABLE",
    "NOTICE_ADDED",
    "NOTICE_APPROVED",
    "NOTICE_DEFINITION_CHANGED",
    "NOTICE_NAME_REJECTED",
    "NOTICE_REMOVED",
    "NOTICE_RESTORED",
    "PINNED_METADATA_KEY",
    "SELECT_PREFIX",
    "TOOL_SEARCH_NAME",
    "Availability",
    "CallTool",
    "CatalogueTool",
    "GuardedTool",
    "LoadPlan",
    "Match",
    "McpToolSource",
    "Notify",
    "RoutedCall",
    "StaticToolSource",
    "ToolCatalogue",
    "ToolEntry",
    "ToolSearch",
    "ToolSearchSettings",
    "ToolSearchSetup",
    "ToolSource",
    "new_availability_machine",
    "parameter_names",
    "plan_loading",
    "rank",
    "render_catalogue",
    "render_definition",
    "setup_tool_search",
    "source_label",
    "spec_hash",
    "summarize",
    "words",
]
