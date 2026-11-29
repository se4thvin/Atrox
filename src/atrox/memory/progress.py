"""``progress.md``: the handoff between sessions and across compactions.

One entry per session, newest first, at most ten sessions::

    # Progress

    Handoff notes, newest first. Written by the harness; one entry per session.

    ## ses_01JDK4... · 2026-11-28T12:40:00Z · model · session_end
    ### Done
    - Cache layer moved to SQLite; 14 tests pass
    ### Next
    - Remove the Postgres settings from config.py
    ### Blockers
    - none
    ### Gotchas
    - The cache tests need `CACHE_DIR` set

The model supplies only the *content* of an update, as short text with the four
section names (:func:`parse_update` reads it leniently and decides whether it is
usable). The harness owns everything else: it builds the entry, merges it with the
session's earlier entry by fixed rules (:func:`merge_entry`), rotates old sessions
out and writes the file. If the model's text is not usable, the harness writes an
entry it derives from the action log and the todo list (:func:`fallback_update`),
marked ``harness`` instead of ``model``, so a handoff is never missing and never
free-form.

Merging instead of replacing is deliberate: an update written before a compaction
and one written at session end describe the same session, and a model asked to
"update" a summary tends to drop what it no longer has in view. ``Done`` and
``Gotchas`` accumulate (de-duplicated, capped); ``Next`` and ``Blockers`` describe
the present and are replaced.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from atrox.core.fsutil import atomic_write_text
from atrox.memory.actionlog import Action
from atrox.memory.errors import MemoryStoreError
from atrox.memory.layout import AGENT_DIR, PROGRESS_FILE, TASKS_FILE, AgentDir, MemoryLimits
from atrox.memory.notes import find_secret, one_line

__all__ = [
    "PROGRESS_HEADER",
    "SECTIONS",
    "HandoffReason",
    "ProgressEntry",
    "ProgressFile",
    "ProgressUpdate",
    "Todo",
    "fallback_update",
    "merge_entry",
    "parse_progress",
    "parse_update",
    "progress_prompt",
    "read_todos",
    "render_progress",
]

HandoffReason = Literal["compaction", "session_end"]
"""Why a handoff entry is written."""

SECTIONS: Final[tuple[str, ...]] = ("Done", "Next", "Blockers", "Gotchas")
"""The four sections of an entry, in order."""

PROGRESS_HEADER: Final[str] = (
    "# Progress\n\nHandoff notes, newest first. Written by the harness; one entry per session.\n"
)

_AUTHORS: Final[tuple[str, ...]] = ("model", "harness")
_REASONS: Final[tuple[str, ...]] = ("compaction", "session_end")
_SEPARATOR: Final[str] = " · "
_NONE: Final[str] = "none"
_NOTHING: Final[frozenset[str]] = frozenset({"", "none", "none.", "n/a", "nothing", "-", "(none)"})
_ELLIPSIS: Final[str] = "…"
_MAX_FILE_BYTES: Final[int] = 1024 * 1024
# A section heading in the model's update: the name alone on a line, with optional
# markdown decoration (`## Done`, `**Next:**`, `Blockers:`), or followed by text
# after a colon (`Next: run the tests`).
_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*|__)?\s*(done|next(?:\s+steps?)?|blockers?|gotchas?)\s*"
    r"(?:\*\*|__)?\s*(?::\s*(?:\*\*|__)?\s*(.*))?$",
    re.IGNORECASE,
)
_BULLET: Final[re.Pattern[str]] = re.compile(r"^\s*(?:[-*+•]|\d{1,2}[.)])\s+")
_THINK: Final[re.Pattern[str]] = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Leftovers of a tool call or chat template in the answer: the model did not write
# a handoff, it tried to do something else.
_MARKUP: Final[re.Pattern[str]] = re.compile(
    r"<tool_call>|<function=|<\|im_start\|>|</?tool_response>"
)
_MAX_UPDATE_CHARS: Final[int] = 8000


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    """The content of a handoff: four lists of short items.

    Attributes:
        done: What was finished.
        next: What to do next, most important first.
        blockers: What stops the work.
        gotchas: Traps worth knowing about.
    """

    done: tuple[str, ...] = ()
    next: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    gotchas: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProgressEntry:
    """One session's handoff entry.

    Attributes:
        session: Id of the session.
        at: When the entry was last written (note timestamp format).
        author: ``model`` if the content came from the model, ``harness`` if the
            harness derived it from the action log.
        reason: What triggered the last write.
        update: The content.
    """

    session: str
    at: str
    author: str
    reason: str
    update: ProgressUpdate


@dataclass(frozen=True, slots=True)
class Todo:
    """One item of the todo list.

    Attributes:
        content: The task.
        status: ``pending``, ``in_progress`` or ``completed``.
    """

    content: str
    status: str


# --- the model's update ---------------------------------------------------------------


def progress_prompt(previous: ProgressEntry | None, limits: MemoryLimits) -> str:
    """Return the request sent to the model for a handoff update.

    The wording is fixed; only the session's previous entry (if any) is added, so
    the model can carry it forward.
    """
    lines = [
        "[system note] Pause the task and write a short handoff for whoever continues this "
        "work without your context. Do not call a tool. Answer with exactly these four "
        f"sections, each a list of at most {limits.progress_items} short `- ` items "
        "(write `- none` for an empty section):",
        "",
        "Done:",
        "Next:",
        "Blockers:",
        "Gotchas:",
        "",
        "Done = what is finished and checked. Next = the next concrete steps, most important "
        "first. Blockers = what stops you. Gotchas = traps you hit that are not obvious from "
        "the code. Facts only, no plans you have not started, no secrets.",
    ]
    if previous is not None:
        lines += ["", "Your earlier handoff in this session (carry forward what still holds):"]
        lines += _section_lines(previous.update)
    return "\n".join(lines)


def _item(text: str, max_chars: int) -> str:
    cleaned = one_line(text).strip("-*• ").strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1].rstrip() + _ELLIPSIS
    return cleaned


def _section_of(name: str) -> str:
    key = name.lower()
    for section in SECTIONS:
        if key.startswith(section.lower()[:4]):
            return section
    return SECTIONS[0]  # pragma: no cover - the heading pattern only matches the four names


def parse_update(  # noqa: PLR0911 - one return per reason to refuse
    text: str, limits: MemoryLimits
) -> tuple[ProgressUpdate | None, str]:
    """Read the model's handoff text.

    Lenient about form (heading style, bullet style, order, a missing ``Blockers``
    or ``Gotchas`` section), strict about substance: the text must have a ``Done``
    and a ``Next`` section, and at least one of them must say something.
    Over-long items are cut and extra items dropped.

    Returns:
        ``(update, "")`` if the text is usable, else ``(None, reason)``.
    """
    body = _THINK.sub("", text).strip()
    if not body:
        return None, "the answer was empty"
    if len(body) > _MAX_UPDATE_CHARS:
        return None, f"the answer was too long ({len(body)} characters)"
    if _MARKUP.search(body):
        return None, "the answer contained tool-call markup instead of a handoff"
    if find_secret(body) is not None:
        return None, "the answer seemed to contain a secret"

    found: dict[str, list[str]] = {}
    current: list[str] | None = None
    for raw in body.splitlines():
        heading = _HEADING.match(raw)
        if heading is not None and not _BULLET.match(raw):
            current = found.setdefault(_section_of(heading.group(1)), [])
            rest = heading.group(2) or ""
            if rest.strip():
                current.append(rest)
            continue
        if current is not None and raw.strip() and not raw.strip().startswith("```"):
            current.append(_BULLET.sub("", raw))

    missing = [name for name in SECTIONS[:2] if name not in found]
    if missing:
        return None, f"the answer had no {' and no '.join(missing)} section"
    cleaned: dict[str, tuple[str, ...]] = {}
    for name in SECTIONS:
        items = [_item(entry, limits.progress_item_chars) for entry in found.get(name, [])]
        kept = _unique(item for item in items if item.lower() not in _NOTHING)
        cleaned[name] = tuple(kept[: limits.progress_items])
    if not cleaned["Done"] and not cleaned["Next"]:
        return None, "the Done and Next sections were both empty"
    return (
        ProgressUpdate(
            done=cleaned["Done"],
            next=cleaned["Next"],
            blockers=cleaned["Blockers"],
            gotchas=cleaned["Gotchas"],
        ),
        "",
    )


# --- the harness's own update ---------------------------------------------------------


def read_todos(agent_dir: AgentDir) -> tuple[Todo, ...]:
    """Return the todo list from ``tasks/current.json``; empty if it is missing or unusable."""
    try:
        target = agent_dir.path(TASKS_FILE)
        if not target.is_file() or target.stat().st_size > _MAX_FILE_BYTES:
            return ()
        document = json.loads(target.read_bytes().decode("utf-8"))
    except (OSError, ValueError, MemoryStoreError):
        return ()
    raw = document.get("todos") if isinstance(document, dict) else None
    if not isinstance(raw, list):
        return ()
    todos: list[Todo] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        content, status = item.get("content"), item.get("status")
        if isinstance(content, str) and isinstance(status, str) and one_line(content):
            todos.append(Todo(one_line(content), status))
    return tuple(todos)


def fallback_update(
    actions: Sequence[Action], todos: Sequence[Todo], limits: MemoryLimits
) -> ProgressUpdate:
    """Derive a handoff from what the harness knows: the actions and the todo list.

    Used when the model's update is missing or unusable. It states only recorded
    facts: finished todos, how many calls of which tool ran and which files they
    touched; open todos; the error the session ended on, if it did.
    """
    cap, chars = limits.progress_items, limits.progress_item_chars
    done = [_item(todo.content, chars) for todo in todos if todo.status == "completed"][
        -(cap - 2) :
    ]
    if actions:
        counts: dict[str, int] = {}
        for action in actions:
            counts[action.tool] = counts.get(action.tool, 0) + 1
        tools = ", ".join(f"{name} x{counts[name]}" for name in sorted(counts))
        errors = sum(1 for action in actions if action.is_error)
        done.append(_item(f"Ran {len(actions)} tool calls ({tools}); {errors} failed", chars))
        files = _unique(path for action in actions for path in action.files if "more" not in path)
        if files:
            listed = ", ".join(files[:8]) + (f" (+{len(files) - 8} more)" if len(files) > 8 else "")  # noqa: PLR2004
            done.append(_item(f"Files touched: {listed}", chars))
    active = [todo for todo in todos if todo.status == "in_progress"]
    pending = [todo for todo in todos if todo.status == "pending"]
    upcoming = [_item(todo.content, chars) for todo in (*active, *pending)][:cap]
    blockers: list[str] = []
    if actions and actions[-1].is_error:
        blockers.append(_item(f"The last action failed: {actions[-1].brief()}", chars))
    return ProgressUpdate(done=tuple(done), next=tuple(upcoming), blockers=tuple(blockers))


# --- entries and the file -------------------------------------------------------------


def _unique(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    kept: list[str] = []
    for item in items:
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            kept.append(item)
    return kept


def merge_entry(
    previous: ProgressEntry | None, new: ProgressEntry, limits: MemoryLimits
) -> ProgressEntry:
    """Combine a session's earlier entry with a new one, by fixed rules.

    ``Done`` and ``Gotchas`` accumulate: earlier items first, duplicates dropped,
    the most recent ``2 x progress_items`` kept. ``Next`` and ``Blockers`` are
    taken from the new entry; an empty new ``Next`` keeps the earlier one. If the
    new entry is a harness fallback and the earlier one came from the model, the
    entry stays marked ``model``: most of its content still is.
    """
    if previous is None:
        return new
    cap = 2 * limits.progress_items
    old, update = previous.update, new.update
    merged = ProgressUpdate(
        done=tuple(_unique((*old.done, *update.done))[-cap:]),
        next=update.next or old.next,
        blockers=update.blockers,
        gotchas=tuple(_unique((*old.gotchas, *update.gotchas))[-cap:]),
    )
    author = "model" if "model" in (previous.author, new.author) else "harness"
    return ProgressEntry(new.session, new.at, author, new.reason, merged)


def _section_lines(update: ProgressUpdate) -> list[str]:
    lines: list[str] = []
    for name, items in zip(
        SECTIONS, (update.done, update.next, update.blockers, update.gotchas), strict=True
    ):
        lines.append(f"### {name}")
        lines += [f"- {item}" for item in items] or [f"- {_NONE}"]
    return lines


def render_progress(entries: Sequence[ProgressEntry]) -> str:
    """Return the content of ``progress.md`` for ``entries`` (newest first)."""
    blocks = [PROGRESS_HEADER]
    for entry in entries:
        head = _SEPARATOR.join((entry.session, entry.at, entry.author, entry.reason))
        blocks.append("\n".join([f"## {head}", *_section_lines(entry.update)]) + "\n")
    return "\n".join(blocks)


def parse_progress(text: str) -> tuple[ProgressEntry, ...]:
    """Read ``progress.md``. Entries that do not parse are left out."""
    entries: list[ProgressEntry] = []
    head: list[str] | None = None
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None

    def close() -> None:
        if head is not None:
            lists = [tuple(sections.get(name, [])) for name in SECTIONS]
            entries.append(
                ProgressEntry(head[0], head[1], head[2], head[3], ProgressUpdate(*lists))
            )

    for line in text.replace("\r\n", "\n").split("\n"):
        if line.startswith("## "):
            close()
            fields = [one_line(field) for field in line[3:].split(_SEPARATOR)]
            usable = len(fields) == len(_AUTHORS) + 2 and fields[2] in _AUTHORS
            head = fields if usable and fields[3] in _REASONS and fields[0] else None
            sections, current = {}, None
        elif line.startswith("### "):
            name = line[4:].strip()
            current = sections.setdefault(name, []) if name in SECTIONS else None
        elif line.startswith("- ") and current is not None and head is not None:
            item = one_line(line[2:])
            if item and item != _NONE:
                current.append(item)
    close()
    return tuple(entries)


class ProgressFile:
    """Reads and writes ``.agent/progress.md``."""

    def __init__(self, agent_dir: AgentDir, limits: MemoryLimits) -> None:
        """Create the accessor; nothing is touched on disk."""
        self._dir: Final[AgentDir] = agent_dir
        self._limits: Final[MemoryLimits] = limits

    def entries(self) -> tuple[ProgressEntry, ...]:
        """Return the entries, newest first; empty if the file is missing.

        Raises:
            MemoryStoreError: If the file cannot be read.
        """
        target = self._dir.path(PROGRESS_FILE)
        try:
            if not target.is_file():
                return ()
            if target.stat().st_size > _MAX_FILE_BYTES:
                raise MemoryStoreError(f"{AGENT_DIR}/{PROGRESS_FILE} is too large")
            text = target.read_bytes().decode("utf-8", errors="replace")
        except OSError as exc:
            raise MemoryStoreError(f"cannot read {AGENT_DIR}/{PROGRESS_FILE}: {exc}") from exc
        return parse_progress(text)

    def record(self, entry: ProgressEntry) -> tuple[ProgressEntry, tuple[ProgressEntry, ...]]:
        """Write ``entry``, merged with the same session's earlier entry, at the top.

        Returns:
            The entry as written, and the entries of older sessions that were
            rotated out to keep the file at ``progress_sessions`` sessions.

        Raises:
            MemoryStoreError: If the file cannot be read or written.
        """
        existing = self.entries()
        previous = next((item for item in existing if item.session == entry.session), None)
        merged = merge_entry(previous, entry, self._limits)
        others = [item for item in existing if item.session != entry.session]
        keep = max(self._limits.progress_sessions - 1, 0)
        try:
            atomic_write_text(
                self._dir.path(PROGRESS_FILE), render_progress((merged, *others[:keep]))
            )
        except OSError as exc:
            raise MemoryStoreError(f"cannot write {AGENT_DIR}/{PROGRESS_FILE}: {exc}") from exc
        return merged, tuple(others[keep:])
