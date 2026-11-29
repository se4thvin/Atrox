"""``tool_search`` and ``call_tool``: deferred tools without touching the prompt prefix.

Why a deferred tool is not simply added to the request's ``tools``: chat templates
render the tool definitions at the *start* of the prompt (Qwen: inside the system
turn, before the system prompt itself). One more definition moves every later
token, so a local server re-reads the whole context; a hosted API drops its
cached prefix the same way. Instead the prefix holds two fixed tools:

* ``tool_search(query, max_results)`` returns the full definitions of matching
  deferred tools as an ordinary tool result, appended to the history like any
  other. Its description carries the frozen catalogue.
* ``call_tool(name, arguments)`` runs a deferred tool by name.

The engine does not run ``call_tool`` as a tool of its own: it asks
:meth:`CallTool.route` for the real tool and arguments and puts *those* before the
approval gate, so a policy rule written for ``mcp__github__create_issue`` applies
however the tool was reached. The answer of :meth:`CallTool.route` also carries a
re-check (:meth:`RoutedCall.stale`) that the engine runs after the verdict, right
before the tool runs: approval can take minutes, and a tool that was removed,
disabled or redefined meanwhile (even one whose new definition was approved in
between: the gate decided about the old one) is not run.

A call that cannot be routed (unknown, removed or changed tool, arguments that do
not fit) is answered with a message the model can act on; for bad arguments that
message repeats the definition, so a model whose
``tool_search`` result has been masked or compacted away can still recover.

A result that holds definitions is *pinned* (``pinned: True`` in its metadata,
the key the context layer documents as ``PINNED_METADATA_KEY``; the layers may
not import each other, so the name is repeated here and a test keeps the two
equal): tier-1 masking leaves it alone, so the definitions stay readable while
the model uses the tools. Pinned text cannot be reclaimed by masking, so a
session pins at most ``ToolSearchSettings.pinned_max_tokens`` of results, and a
result that shows no definition that is not pinned already (the same search again)
is not pinned; such results are ordinary ones. The count is not reduced by a compaction and starts
again in a resumed session; both only make the bound looser or tighter, and a
model that lost a definition gets it back from the feedback described above.

A deferred tool does not have to be "loaded" by a search first: knowing a name
from the catalogue is enough to call it. That keeps this module free of
per-session load state that a resumed session would have lost.

:class:`GuardedTool` wraps the tools that *are* in the prefix. Their definitions
cannot change mid-session either, so a call to one whose server removed or
changed it is refused in the same words.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.extensions.toolsearch.catalogue import ToolCatalogue, source_label, summarize
from atrox.extensions.toolsearch.model import (
    CALL_TOOL_NAME,
    TOOL_SEARCH_NAME,
    CatalogueTool,
    ToolEntry,
)
from atrox.extensions.toolsearch.search import rank
from atrox.providers.schema import validate_arguments
from atrox.providers.tokens import estimate_text_tokens
from atrox.sandbox.backend import WORKSPACE_ROOT

__all__ = [
    "CALL_TOOL_NAME",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_TOOL_UNAVAILABLE",
    "PINNED_METADATA_KEY",
    "SELECT_PREFIX",
    "TOOL_SEARCH_NAME",
    "CallTool",
    "GuardedTool",
    "RoutedCall",
    "ToolSearch",
    "render_definition",
]

SELECT_PREFIX: Final[str] = "select:"
"""A query that starts with this names exact tools, separated by commas."""

PINNED_METADATA_KEY: Final[str] = "pinned"
"""Result-metadata key that marks a result as lasting guidance for the context
layer (same value as ``atrox.context.PINNED_METADATA_KEY``)."""

ERROR_INVALID_ARGUMENTS: Final[str] = "invalid_arguments"
"""The arguments do not fit (same value as the built-in tools use)."""
ERROR_TOOL_UNAVAILABLE: Final[str] = "tool_unavailable"
"""The named tool is unknown, was removed, or changed and awaits approval."""

_COMPACT_DESCRIPTION_CHARS: Final[int] = 300
_COMPACT_PARAMETER_CHARS: Final[int] = 80
_USAGE: Final[str] = (
    'Run one with call_tool: {"name": "<tool name>", "arguments": {...}} '
    "(arguments must match the tool's JSON Schema)."
)


def render_definition(entry: ToolEntry, *, compact: bool = False) -> str:
    """Return a tool's full definition as text for the model.

    Args:
        entry: The tool.
        compact: Cut the description and list the top-level parameters instead
            of the whole schema (for a definition too large to show in full).
    """
    spec = entry.tool.spec
    head = f"### {spec.name} ({source_label(*entry.group)})"
    if not compact:
        return (
            f"{head}\n{spec.description.strip()}\n"
            f"Arguments (JSON Schema): {canonical_json(spec.parameters)}"
        )
    description = " ".join(spec.description.split())
    if len(description) > _COMPACT_DESCRIPTION_CHARS:
        description = description[: _COMPACT_DESCRIPTION_CHARS - 1] + "…"
    lines = [head, description, "Arguments (shortened; the full schema is too large):"]
    properties = spec.parameters.get("properties")
    required = spec.parameters.get("required")
    for name, sub in (properties if isinstance(properties, Mapping) else {}).items():
        kind = sub.get("type", "any") if isinstance(sub, Mapping) else "any"
        about = sub.get("description", "") if isinstance(sub, Mapping) else ""
        must = ", required" if isinstance(required, list) and name in required else ""
        note = summarize(about, _COMPACT_PARAMETER_CHARS) if isinstance(about, str) else ""
        lines.append(f"- {name} ({canonical_json(kind)}{must})" + (f": {note}" if note else ""))
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class RoutedCall:
    """Where a ``call_tool`` call really goes.

    Attributes:
        tool: The tool to run; ``None`` when the call cannot be routed.
        arguments: The arguments for that tool, checked against its schema.
        error: Why the call cannot be routed, written for the model.
        malformed: Whether that is the model's mistake (a name that does not
            exist, arguments that do not fit). ``False`` for a tool that was
            removed or awaits approval: writing the call more carefully would
            not help, so it must not count towards malformed-call recovery.

        name: The name of the tool the call stands for, when it names one the
            catalogue knows (also when that tool cannot be used right now).
        check: Returns why the call must not run any more; see :meth:`stale`.
    """

    tool: CatalogueTool | None
    arguments: Mapping[str, Any]
    error: str | None = None
    malformed: bool = False
    name: str | None = None
    check: Callable[[], str | None] | None = None

    def stale(self) -> str | None:
        """Return why the routed tool must not run any more, or ``None`` if it may.

        To be asked immediately before running the tool: it compares the tool
        with what the catalogue holds *now*.
        """
        return self.check() if self.check is not None else None


def _unroutable(error: str, *, malformed: bool = True, name: str | None = None) -> RoutedCall:
    return RoutedCall(None, {}, error, malformed, name)


class _CatalogueBound:
    """What the two fixed tools share: a spec, the safety facts, and no paths of their own."""

    def __init__(self, catalogue: ToolCatalogue, spec: ToolSpec, *, read_only: bool) -> None:
        self.spec: Final[ToolSpec] = spec
        self.read_only: Final[bool] = read_only
        self.is_outward_facing: Final[bool] = not read_only
        self._catalogue: Final[ToolCatalogue] = catalogue

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return ``[]``: neither tool touches the workspace itself."""
        del args, workspace_root
        return []


class ToolSearch(_CatalogueBound):
    """The ``tool_search`` tool: find deferred tools and return their definitions."""

    def __init__(self, catalogue: ToolCatalogue) -> None:
        """Create the tool; its description freezes ``catalogue.text``."""
        settings = catalogue.settings
        listing = (
            "Deferred tools (as of the start of the session; tool_search also finds "
            f"tools added since):\n{catalogue.text}"
            if catalogue.text
            else "No deferred tools are known yet; servers may add some during the session."
        )
        super().__init__(
            catalogue,
            ToolSpec(
                name=TOOL_SEARCH_NAME,
                description=(
                    "Find tools that are available but not in your tool list, and get "
                    "their full definitions. Search with keywords (what you want to do, "
                    f"a tool or server name), or use `{SELECT_PREFIX}<name>[,<name>]` for "
                    f"exact tools. Then run a found tool with `{CALL_TOOL_NAME}`.\n\n{listing}"
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                f"Keywords, or `{SELECT_PREFIX}<name>[,<name>]` for exact tools."
                            ),
                        },
                        "max_results": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": settings.max_results_limit,
                            "description": (
                                f"Most definitions to return (default {settings.max_results})."
                            ),
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
            ),
            read_only=True,
        )
        self._pinned_tokens = 0  # size of the results pinned so far in this session
        self._pinned_names: Final[set[str]] = set()  # tools whose definition is pinned

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        """Search the live index and return the matching definitions."""
        del ctx
        checked = validate_arguments(args, self.spec.parameters)
        if not checked.ok:
            return ToolResult.error(
                f"Invalid arguments for {TOOL_SEARCH_NAME}: {'; '.join(checked.errors)}",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        query = str(checked.value["query"]).strip()
        settings = self._catalogue.settings
        limit = min(
            max(1, int(checked.value.get("max_results", settings.max_results))),
            settings.max_results_limit,
        )
        self._catalogue.refresh()
        if query.lower().startswith(SELECT_PREFIX):
            return self._select(query[len(SELECT_PREFIX) :])
        if not query:
            return ToolResult.error(
                "tool_search needs a query: keywords, or select:<name>.",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        matches = [match.entry for match in rank(self._catalogue.searchable(), query)]
        if not matches:
            return ToolResult.ok(
                f"No deferred tool matches {query!r}. Try other keywords (a verb, a "
                "product or a server name).",
                query=query,
                matches=[],
            )
        shown, more = matches[:limit], matches[limit:]
        count = "1 tool matches" if len(matches) == 1 else f"{len(matches)} tools match"
        head = f"{count} {query!r}, best first."
        return self._result(head, shown, more, (), query)

    def _select(self, names_text: str) -> ToolResult:
        names = list(dict.fromkeys(name.strip() for name in names_text.split(",") if name.strip()))
        if not names:
            return ToolResult.error(
                "select: needs at least one tool name, e.g. select:mcp__server__tool.",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        entries: list[ToolEntry] = []
        notes: list[str] = []
        for name in names:
            found = self._catalogue.resolve(name)
            if isinstance(found, str):
                notes.append(found)
            elif self._catalogue.is_loaded(name):
                notes.append(f"`{name}` is already in your tool list; call it directly.")
            else:
                entries.append(found)
        query = SELECT_PREFIX + ",".join(names)
        if not entries:
            return ToolResult.error("\n".join(notes), error_kind=ERROR_TOOL_UNAVAILABLE)
        return self._result("", entries, (), notes, query)

    def _result(
        self,
        head: str,
        shown: Sequence[ToolEntry],
        more: Sequence[ToolEntry],
        notes: Sequence[str],
        query: str,
    ) -> ToolResult:
        """Assemble definitions within ``result_max_tokens``; the rest by name."""
        budget = self._catalogue.settings.result_max_tokens
        parts = [f"{head} {_USAGE}".strip()]
        used = estimate_text_tokens(parts[0])
        names: list[str] = []
        left_out: list[str] = []
        for entry in shown:
            text = render_definition(entry)
            cost = estimate_text_tokens(text)
            if used + cost > budget and not names:
                text = render_definition(entry, compact=True)
                cost = estimate_text_tokens(text)
            elif used + cost > budget:
                left_out.append(entry.name)
                continue
            parts.append(text)
            names.append(entry.name)
            used += cost
        left_out.extend(entry.name for entry in more)
        parts.extend(notes)
        if left_out:
            parts.append(
                f"Also matching (definitions not shown; get one with {SELECT_PREFIX}<name>): "
                + ", ".join(left_out)
            )
        content = "\n\n".join(parts)
        metadata: dict[str, Any] = {"query": query, "matches": names}
        cost = estimate_text_tokens(content)
        fresh = [name for name in names if name not in self._pinned_names]
        # Nothing new to keep (the same search again): an ordinary, maskable result.
        if fresh and self._pinned_tokens + cost <= self._catalogue.settings.pinned_max_tokens:
            self._pinned_tokens += cost
            self._pinned_names.update(names)
            metadata[PINNED_METADATA_KEY] = True
        return ToolResult.ok(content, **metadata)


class CallTool(_CatalogueBound):
    """The ``call_tool`` tool: run a deferred tool by name."""

    def __init__(self, catalogue: ToolCatalogue) -> None:
        """Create the dispatcher over ``catalogue``."""
        super().__init__(
            catalogue,
            ToolSpec(
                name=CALL_TOOL_NAME,
                description=(
                    f"Run a deferred tool: one found with `{TOOL_SEARCH_NAME}`, not one in "
                    "your tool list (call those directly). `name` is the exact tool name; "
                    "`arguments` is a JSON object that matches the tool's definition."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "The exact tool name."},
                        "arguments": {
                            "type": "object",
                            "description": "The tool's arguments; {} if it takes none.",
                        },
                    },
                    "required": ["name"],
                    "additionalProperties": False,
                },
            ),
            read_only=False,
        )

    def route(self, arguments: Mapping[str, Any]) -> RoutedCall:
        """Return the tool and arguments a ``call_tool`` call stands for.

        A call that cannot be routed comes back with ``tool`` set to ``None`` and
        the reason in ``error``. The only exceptions that escape are those of a
        failing tool source; the engine turns them into a failed call.
        """
        outer = validate_arguments(arguments, self.spec.parameters)
        if not outer.ok:
            flattened = (
                " Put the tool's own arguments inside `arguments`, not next to `name`."
                if set(arguments) - {"name", "arguments"}
                else ""
            )
            return _unroutable(
                f"Invalid arguments for {CALL_TOOL_NAME}: {'; '.join(outer.errors)}. "
                f'Expected {{"name": "<tool name>", "arguments": {{...}}}}.{flattened}'
            )
        name = str(outer.value["name"]).strip()
        self._catalogue.refresh()
        found = self._catalogue.resolve(name)
        if isinstance(found, str):
            known = self._catalogue.availability(name) is not None
            return _unroutable(found, malformed=not known, name=name if known else None)
        if self._catalogue.is_loaded(name):
            return _unroutable(
                f"`{name}` is in your tool list; call it directly, not through {CALL_TOOL_NAME}.",
                name=name,
            )
        inner = validate_arguments(outer.value.get("arguments") or {}, found.tool.spec.parameters)
        if not inner.ok:
            return _unroutable(
                f"Invalid arguments for {name}: {'; '.join(inner.errors)}.\n\n"
                f"{render_definition(found)}\n\n"
                f"Call {CALL_TOOL_NAME} again with corrected `arguments`.",
                name=name,
            )
        routed_digest = found.digest

        def check() -> str | None:
            self._catalogue.refresh()
            current = self._catalogue.resolve(name)
            if isinstance(current, str):
                return f"{current} This call was approved, but it was not run."
            if current.digest != routed_digest:
                return (
                    f"The tool `{name}` changed after this call was approved, so the call "
                    f"was not run. Look at its definition again ({TOOL_SEARCH_NAME} with "
                    f"{SELECT_PREFIX}{name}) and call it again if it still fits."
                )
            return None

        return RoutedCall(found.tool, inner.value, name=name, check=check)

    def hint(self, name: str) -> str | None:
        """Return how to call ``name`` if it is a deferred tool called directly."""
        self._catalogue.refresh()
        if self._catalogue.availability(name) is None or self._catalogue.is_loaded(name):
            return None
        return (
            f"`{name}` is a deferred tool and cannot be called directly. Call it through "
            f'{CALL_TOOL_NAME}: {{"name": "{name}", "arguments": {{...}}}}. Use '
            f"{TOOL_SEARCH_NAME} with {SELECT_PREFIX}{name} to see its definition."
        )

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        """Route and run in one step, for a caller that does not route itself."""
        routed = self.route(args)
        if routed.tool is None:
            return ToolResult.error(
                routed.error or "The call could not be routed.",
                error_kind=ERROR_INVALID_ARGUMENTS if routed.malformed else ERROR_TOOL_UNAVAILABLE,
            )
        return await routed.tool.run(routed.arguments, ctx)


class GuardedTool:
    """A loaded extension tool that refuses to run once it was removed or changed.

    Its ``spec`` is the definition from the start of the session, for good: the
    prompt prefix cannot follow a server that changes a tool.
    """

    def __init__(self, catalogue: ToolCatalogue, entry: ToolEntry) -> None:
        """Wrap ``entry`` (one of ``catalogue.loaded``)."""
        self.spec: Final[ToolSpec] = entry.tool.spec
        self.read_only: Final[bool] = entry.tool.read_only
        self.is_outward_facing: Final[bool] = entry.tool.is_outward_facing
        self._catalogue: Final[ToolCatalogue] = catalogue
        self._initial: Final[CatalogueTool] = entry.tool

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return what the wrapped tool reports."""
        return self._initial.touches_paths(args, workspace_root)

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        """Run the tool as its source offers it now, or say why it cannot run."""
        self._catalogue.refresh()
        found = self._catalogue.resolve(self.spec.name)
        if isinstance(found, str):
            return ToolResult.error(found, error_kind=ERROR_TOOL_UNAVAILABLE)
        return await found.tool.run(args, ctx)

    def __repr__(self) -> str:
        """Return ``<GuardedTool name>``."""
        return f"<GuardedTool {self.spec.name}>"
