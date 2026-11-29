"""The tool catalogue: which tools are loaded, which are deferred, and their state.

At the start of a session :class:`ToolCatalogue` reads every source once and
freezes two things for the prompt prefix (``docs/ARCHITECTURE.md`` section 6.2):

* :attr:`ToolCatalogue.loaded`: the tools whose definitions are sent with every
  request (:func:`plan_loading`: marked ``alwaysLoad``, matched by a configured
  name pattern, or from a source with very few tools);
* :attr:`ToolCatalogue.text`: one line per *deferred* tool, grouped by source and
  capped (:func:`render_catalogue`).

Neither changes afterwards, whatever the sources do. What does change is the live
index behind ``tool_search`` and ``call_tool``, brought up to date by
:meth:`ToolCatalogue.refresh`:

* a tool that appears becomes searchable and callable at once. That is the same
  trust a server gets at session start, and it means a server can get around the
  hash check below by removing ``x`` and adding ``x_v2``; the ``tools.added``
  notice carries the new tool's hash so that a policy can choose to ask first;
* a tool that disappears is ``REMOVED``: calling it gives a clear error;
* a tool whose definition hash changes is ``CHANGED``: it is disabled until
  :meth:`ToolCatalogue.approve` accepts the new definition. The catalogue only
  reports the change (``notify``); whether to approve is the policy layer's call.

Names are checked as well: a source may not offer a tool under a *reserved* name
(this package's own tools and the names the caller passes as ``reserved``, i.e.
the tools already in the registry). Such an entry is dropped and reported
(``tools.name_rejected``), at session start and later, so nothing can be reached
through ``call_tool`` under the name of ``bash`` or another registered tool and
inherit the policy rules written for it.

Everything here is deterministic: tools are ordered by source kind, source name
and tool name, never by the order servers happened to connect in.
"""

import difflib
import fnmatch
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from atrox.core.statemachine import StateMachine
from atrox.extensions.toolsearch.model import (
    CALL_TOOL_NAME,
    OWN_TOOL_NAMES,
    Availability,
    ToolEntry,
    ToolSearchSettings,
    ToolSource,
    new_availability_machine,
)
from atrox.providers.tokens import estimate_text_tokens

__all__ = [
    "NOTICE_ADDED",
    "NOTICE_APPROVED",
    "NOTICE_DEFINITION_CHANGED",
    "NOTICE_NAME_REJECTED",
    "NOTICE_REMOVED",
    "NOTICE_RESTORED",
    "LoadPlan",
    "Notify",
    "ToolCatalogue",
    "plan_loading",
    "render_catalogue",
    "source_label",
    "summarize",
]

NOTICE_ADDED: Final[str] = "tools.added"
"""A source offers a tool it did not offer when the session started."""
NOTICE_REMOVED: Final[str] = "tools.removed"
"""A source no longer offers a tool."""
NOTICE_RESTORED: Final[str] = "tools.restored"
"""A removed or changed tool is back with its approved definition."""
NOTICE_DEFINITION_CHANGED: Final[str] = "tools.definition_changed"
"""A tool's definition changed; it is disabled until the change is approved."""
NOTICE_APPROVED: Final[str] = "tools.definition_approved"
"""A changed definition was approved; the tool is usable again."""

NOTICE_NAME_REJECTED: Final[str] = "tools.name_rejected"
"""A source offered a tool under a reserved name; the tool was left out."""

Notify = Callable[[str, str, Mapping[str, Any]], None]
"""Called as ``notify(code, message, details)``; the app publishes a warning event."""

_ELLIPSIS: Final[str] = "…"
_KIND_LABELS: Final[Mapping[str, str]] = {"mcp": "MCP server", "plugin": "Plugin"}
_LEVEL_SUMMARIES: Final[int] = 0
_LEVEL_NAMES: Final[int] = 1
_LEVEL_COUNT: Final[int] = 2
_MAX_SUGGESTIONS: Final[int] = 3


def source_label(kind: str, source: str) -> str:
    """Return how a source is named to the model, e.g. ``MCP server `github```."""
    return f"{_KIND_LABELS.get(kind, kind)} `{source}`"


def summarize(description: str, limit: int) -> str:
    """Return a one-line summary of ``description`` of at most ``limit`` characters.

    The first non-empty line, cut at its first sentence end, with runs of
    whitespace collapsed; a cut for length is marked with ``…``.
    """
    line = next((" ".join(part.split()) for part in description.splitlines() if part.strip()), "")
    ends = [index for mark in (". ", "! ", "? ") if (index := line.find(mark)) >= 0]
    if ends:
        line = line[: min(ends) + 1]
    if len(line) <= limit:
        return line
    return line[: max(0, limit - 1)].rstrip() + _ELLIPSIS


def _ordered(entries: Sequence[ToolEntry]) -> list[ToolEntry]:
    """Sort by source kind, source name and tool name; the first of a name wins."""
    unique: dict[str, ToolEntry] = {}
    for entry in sorted(entries, key=lambda entry: (entry.kind, entry.source, entry.name)):
        unique.setdefault(entry.name, entry)
    return list(unique.values())


@dataclass(frozen=True, slots=True)
class LoadPlan:
    """The split of a session's extension tools.

    Attributes:
        loaded: Tools whose definitions go into the prompt prefix, in order.
        deferred: Tools listed in the catalogue and reached through ``tool_search``.
    """

    loaded: tuple[ToolEntry, ...]
    deferred: tuple[ToolEntry, ...]


def plan_loading(entries: Sequence[ToolEntry], settings: ToolSearchSettings) -> LoadPlan:
    """Decide which tools are loaded with every request and which are deferred.

    A tool is loaded when tool search is off, when its source is marked
    ``alwaysLoad``, when its name matches one of ``settings.always_load``, or when
    its source offers at most ``settings.small_source_max_tools`` tools, unless
    its entry asks to be deferred (``ToolEntry.defer``; tool search off still
    loads it). Both halves keep the catalogue order (source kind, source name,
    tool name).
    """
    ordered = _ordered(entries)
    sizes: dict[tuple[str, str], int] = {}
    for entry in ordered:
        sizes[entry.group] = sizes.get(entry.group, 0) + 1
    loaded: list[ToolEntry] = []
    deferred: list[ToolEntry] = []
    for entry in ordered:
        wanted = (
            entry.always_load
            or sizes[entry.group] <= settings.small_source_max_tools
            or any(fnmatch.fnmatchcase(entry.name, pattern) for pattern in settings.always_load)
        )
        keep = not settings.enabled or (wanted and not entry.defer)
        (loaded if keep else deferred).append(entry)
    return LoadPlan(tuple(loaded), tuple(deferred))


def _group_text(
    group: tuple[str, str], entries: Sequence[ToolEntry], level: int, summary_chars: int
) -> str:
    label = source_label(*group)
    count = f"{len(entries)} tool{'s' if len(entries) != 1 else ''}"
    if level == _LEVEL_COUNT:
        return f"{label}: {count} (not listed; find them with tool_search)"
    if level == _LEVEL_NAMES:
        return f"{label} ({count}): " + ", ".join(entry.name for entry in entries)
    lines = [f"{label} ({count}):"]
    for entry in entries:
        summary = summarize(entry.tool.spec.description, summary_chars)
        lines.append(f"- {entry.name}: {summary}" if summary else f"- {entry.name}")
    return "\n".join(lines)


def render_catalogue(deferred: Sequence[ToolEntry], settings: ToolSearchSettings) -> str:
    """Render the deferred tools as the compact catalogue of the prompt prefix.

    One line per tool (name and a summary of at most ``settings.summary_chars``
    characters) under one heading per source. When that is more than
    ``settings.catalogue_max_tokens``, the most expensive source is shortened,
    first to its tool names and then to a count, and so on until the text fits;
    if even one count per source is too much, a single total is left. The same
    tools always give the same text. Empty when nothing is deferred.
    """
    groups: dict[tuple[str, str], list[ToolEntry]] = {}
    for entry in _ordered(deferred):
        groups.setdefault(entry.group, []).append(entry)
    if not groups:
        return ""
    levels = dict.fromkeys(groups, _LEVEL_SUMMARIES)
    while True:
        texts = {
            group: _group_text(group, entries, levels[group], settings.summary_chars)
            for group, entries in groups.items()
        }
        text = "\n".join(texts.values())
        if estimate_text_tokens(text) <= settings.catalogue_max_tokens:
            return text
        candidates = [group for group in groups if levels[group] < _LEVEL_COUNT]
        if not candidates:
            total = sum(len(entries) for entries in groups.values())
            return (
                f"{total} tools from {len(groups)} sources (not listed; find them with tool_search)"
            )
        # The longest block first; ties go to the first source in catalogue order.
        costliest = max(candidates, key=lambda group: estimate_text_tokens(texts[group]))
        levels[costliest] += 1


class _Slot:
    """One catalogued tool: its approved definition, a pending one, its state."""

    def __init__(self, entry: ToolEntry, *, loaded: bool) -> None:
        self.entry: ToolEntry = entry
        self.pending: ToolEntry | None = None
        self.loaded: Final[bool] = loaded
        self.machine: Final[StateMachine[Availability]] = new_availability_machine(entry.name)


class ToolCatalogue:
    """The extension tools of one session: frozen prefix parts and a live index.

    Attributes:
        settings: The loading policy and the bounds of the search.
        loaded: The tools in the prompt prefix, as offered at session start.
        text: The catalogue of deferred tools for the prompt prefix.
    """

    def __init__(
        self,
        sources: Sequence[ToolSource],
        settings: ToolSearchSettings | None = None,
        *,
        reserved: Iterable[str] = (),
        notify: Notify | None = None,
        pinned: Mapping[str, str] | None = None,
    ) -> None:
        """Read the sources once and freeze the prefix parts.

        Args:
            sources: Where the tools come from (MCP manager, plugins).
            settings: Loading policy; the defaults when ``None``.
            reserved: Names no source may use: those of the tools already in the
                registry (``default_registry().names`` plus what other extensions
                add). ``tool_search`` and ``call_tool`` are always reserved.
            notify: Told about tools that appear, disappear or change later, and
                about entries dropped for their name.
            pinned: ``{tool name: definition hash}`` the user approved in an
                earlier session. A tool offered now with another hash starts
                disabled (``CHANGED``) until :meth:`approve`; a
                ``tools.definition_changed`` notice says so. Tools not named here
                are taken as offered.
        """
        self.settings: Final[ToolSearchSettings] = settings or ToolSearchSettings()
        self._sources: Final[tuple[ToolSource, ...]] = tuple(sources)
        self._notify: Final[Notify | None] = notify
        self._reserved: Final[frozenset[str]] = frozenset(reserved) | OWN_TOOL_NAMES
        self._rejected: Final[set[tuple[str, str, str]]] = set()
        self._revision: tuple[int, ...] = self._revisions()
        plan = plan_loading(self._collect(), self.settings)
        self.loaded: Final[tuple[ToolEntry, ...]] = plan.loaded
        self.text: Final[str] = render_catalogue(plan.deferred, self.settings)
        self._slots: Final[dict[str, _Slot]] = {
            **{entry.name: _Slot(entry, loaded=True) for entry in plan.loaded},
            **{entry.name: _Slot(entry, loaded=False) for entry in plan.deferred},
        }
        for name, approved in sorted((pinned or {}).items()):
            slot = self._slots.get(name)
            if slot is None or slot.entry.digest == approved:
                continue
            slot.pending = slot.entry
            slot.machine.transition(Availability.CHANGED, reason="definition changed")
            self._tell(
                NOTICE_DEFINITION_CHANGED,
                slot.entry,
                "changed its definition since you approved it and is disabled until the "
                "change is approved",
                approved_hash=approved,
                definition_hash=slot.entry.digest,
            )

    # --- views ----------------------------------------------------------------------

    def is_loaded(self, name: str) -> bool:
        """Return True if ``name`` is one of the tools in the prompt prefix."""
        slot = self._slots.get(name)
        return slot is not None and slot.loaded

    def availability(self, name: str) -> Availability | None:
        """Return the state of the tool called ``name``; ``None`` if it is unknown."""
        slot = self._slots.get(name)
        return slot.machine.state if slot is not None else None

    def searchable(self) -> tuple[ToolEntry, ...]:
        """Return the usable deferred tools, in catalogue order."""
        return tuple(
            _ordered(
                [
                    slot.entry
                    for slot in self._slots.values()
                    if not slot.loaded and slot.machine.state is Availability.ACTIVE
                ]
            )
        )

    def definition_hashes(self) -> dict[str, tuple[str, str]]:
        """Return ``{tool name: (source, definition hash)}`` of the usable tools.

        Tools that are disabled (changed and not approved, or removed) are left out.
        """
        return {
            name: (slot.entry.source, slot.entry.digest)
            for name, slot in sorted(self._slots.items())
            if slot.machine.state is Availability.ACTIVE
        }

    def pending_changes(self) -> dict[str, str]:
        """Return ``{tool name: new definition hash}`` of the changes awaiting approval."""
        return {
            name: slot.pending.digest
            for name, slot in sorted(self._slots.items())
            if slot.machine.state is Availability.CHANGED and slot.pending is not None
        }

    def resolve(self, name: str) -> ToolEntry | str:
        """Return the usable tool called ``name``, or the reason it cannot be used.

        The reason is written for the model: unknown name (with close names),
        removed by its source, or changed and waiting for approval.
        """
        if name in self._reserved:
            return f"`{name}` is in your tool list; call it directly, not through {CALL_TOOL_NAME}."
        slot = self._slots.get(name)
        if slot is None:
            return self._unknown(name)
        where = source_label(*slot.entry.group)
        if slot.machine.state is Availability.REMOVED:
            return (
                f"The tool `{name}` is no longer available: {where} stopped offering it "
                "during this session. Use tool_search to look for another tool, or "
                "continue without it."
            )
        if slot.machine.state is Availability.CHANGED:
            return (
                f"The tool `{name}` is disabled: {where} changed its definition during "
                "this session, and the new definition has not been approved yet. Do not "
                "retry; continue without it, or tell the user that it needs approval."
            )
        return slot.entry

    def _unknown(self, name: str) -> str:
        usable = sorted(
            known
            for known, slot in self._slots.items()
            if slot.machine.state is Availability.ACTIVE
        )
        close = [known for known in usable if known.endswith(f"__{name}")]
        close += [
            known
            for known in difflib.get_close_matches(name, usable, n=_MAX_SUGGESTIONS)
            if known not in close
        ]
        text = f"There is no tool named `{name}`."
        if close:
            text += " Did you mean: " + ", ".join(close[:_MAX_SUGGESTIONS]) + "?"
        return text + " Use tool_search to find tools by keyword."

    # --- changes --------------------------------------------------------------------

    def refresh(self) -> None:
        """Bring the live index up to date with the sources.

        Cheap when no source reports a new revision. Never touches :attr:`loaded`
        or :attr:`text`.
        """
        revision = self._revisions()
        if revision == self._revision:
            return
        self._revision = revision
        current = {entry.name: entry for entry in self._collect()}
        for name, entry in current.items():
            slot = self._slots.get(name)
            if slot is None:
                self._slots[name] = _Slot(entry, loaded=False)
                self._tell(
                    NOTICE_ADDED,
                    entry,
                    "is new and can be found with tool_search",
                    definition_hash=entry.digest,
                )
            else:
                self._seen(slot, entry)
        for name, slot in self._slots.items():
            if name not in current and slot.machine.state is not Availability.REMOVED:
                slot.pending = None
                slot.machine.transition(Availability.REMOVED, reason="no longer listed")
                self._tell(NOTICE_REMOVED, slot.entry, "is no longer offered")

    def approve(self, name: str, definition_hash: str | None = None) -> bool:
        """Accept the changed definition of ``name``, making the tool usable again.

        Args:
            name: The tool.
            definition_hash: The hash that was reviewed. When given and the
                pending definition has a different one (it changed again), nothing
                is approved.

        Returns:
            Whether a pending change was approved.
        """
        slot = self._slots.get(name)
        if slot is None or slot.pending is None or slot.machine.state is not Availability.CHANGED:
            return False
        if definition_hash is not None and definition_hash != slot.pending.digest:
            return False
        slot.entry, slot.pending = slot.pending, None
        slot.machine.transition(Availability.ACTIVE, reason="definition approved")
        self._tell(
            NOTICE_APPROVED,
            slot.entry,
            "has an approved new definition",
            definition_hash=slot.entry.digest,
        )
        return True

    def _seen(self, slot: _Slot, entry: ToolEntry) -> None:
        """Take in the current listing of a tool the catalogue already knows."""
        state = slot.machine.state
        if entry.digest == slot.entry.digest:
            slot.entry, slot.pending = entry, None
            if state is not Availability.ACTIVE:
                slot.machine.transition(Availability.ACTIVE, reason="approved definition is back")
                self._tell(NOTICE_RESTORED, entry, "is available again")
            return
        reported = slot.pending is not None and slot.pending.digest == entry.digest
        slot.pending = entry
        if state is not Availability.CHANGED:
            slot.machine.transition(Availability.CHANGED, reason="definition changed")
        elif reported:
            return
        self._tell(
            NOTICE_DEFINITION_CHANGED,
            entry,
            "changed its definition and is disabled until the change is approved",
            approved_hash=slot.entry.digest,
            definition_hash=entry.digest,
        )

    def _tell(self, code: str, entry: ToolEntry, what: str, **details: Any) -> None:
        if self._notify is None:
            return
        where = source_label(*entry.group)
        self._notify(
            code,
            f"{where}: tool `{entry.name}` {what}",
            {"tool": entry.name, "source": entry.source, "kind": entry.kind, **details},
        )

    def _revisions(self) -> tuple[int, ...]:
        return tuple(source.revision() for source in self._sources)

    def _collect(self) -> list[ToolEntry]:
        """Return what the sources offer now, without entries under a reserved name."""
        kept: list[ToolEntry] = []
        for source in self._sources:
            for entry in source.entries():
                if entry.name not in self._reserved:
                    kept.append(entry)
                    continue
                key = (entry.kind, entry.source, entry.name)
                if key not in self._rejected:
                    self._rejected.add(key)
                    self._tell(
                        NOTICE_NAME_REJECTED,
                        entry,
                        "was left out: the name belongs to a tool that is already registered",
                    )
        return _ordered(kept)
