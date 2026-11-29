"""The memory tools: ``memory_search``, ``memory_read`` and ``memory_write``.

Each class has exactly the shape of the ``Tool`` protocol the engine, the registry
and the safety layer consume (``atrox.tools.base.Tool``): ``spec``, ``read_only``,
``is_outward_facing``, ``touches_paths`` and an async ``run``. ``memory`` and
``tools`` are L3 peers and may not import each other (``docs/ARCHITECTURE.md``
section 2.2), so the classes do not subclass or name that protocol; they satisfy
it structurally, and a test checks that they keep doing so.

Three small tools, on purpose: retrieval (search, read) is what a small model does
well, and the one writing tool takes **one whole note** per call. There is no
append, no delete, no edit-in-place and no way to pass several notes: the schema
has no such arguments, the body may not contain a second note, and
:meth:`MemorySession.write_note <atrox.memory.session.MemorySession.write_note>`
caps how many existing notes a session may change. The harness, not the model,
stamps provenance and dates, rebuilds the index and, in a tainted session, routes
the write to the inbox.

Failures the model should see are error results, never exceptions.
"""

import asyncio
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.memory.errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    MemoryPathError,
    MemoryStoreError,
    NoteValidationError,
)
from atrox.memory.index import superseded_ids
from atrox.memory.layout import (
    AGENT_DIR,
    INBOX_DIR,
    INDEX_FILE,
    NOTES_DIR,
    PROGRESS_FILE,
    AgentDir,
)
from atrox.memory.notes import NOTE_TYPES, Note, NoteDraft, is_note_id, one_line
from atrox.memory.search import SCOPES, Hit, rank, ripgrep_files, scan_files, search_targets
from atrox.memory.session import MemorySession
from atrox.providers.schema import validate_arguments
from atrox.sandbox.backend import WORKSPACE_ROOT

__all__ = [
    "ERROR_CONFLICT",
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_IO",
    "ERROR_NOT_FOUND",
    "ERROR_OUTSIDE_MEMORY",
    "MemoryReadTool",
    "MemorySearchTool",
    "MemoryWriteTool",
    "memory_tools",
]

ERROR_INVALID_ARGUMENTS: Final[str] = "invalid_arguments"
"""The arguments do not fit the schema or the note rules (same value as the built-in tools use)."""
ERROR_NOT_FOUND: Final[str] = "not_found"
"""There is no such note or memory file."""
ERROR_OUTSIDE_MEMORY: Final[str] = "outside_workspace"
"""The path is not a readable memory file (it leaves ``.agent/``, or runs through a link)."""
ERROR_CONFLICT: Final[str] = "memory_conflict"
"""The write contradicts the notes on disk, or exceeds the session's write limits."""
ERROR_IO: Final[str] = "io_error"
"""A memory file could not be read or written."""

_ELLIPSIS: Final[str] = "…"

_SEARCH_SPEC: Final[ToolSpec] = ToolSpec(
    name="memory_search",
    description=(
        "Search your memory files for a word or exact phrase (not a regex; case does not "
        "matter): the notes, the handoff file progress.md and the action log of earlier "
        "sessions. Returns matching lines as `path:line: text`. Use it before asking the "
        "user something you may have been told already, and to see what was done before."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The word or exact phrase to find."},
            "scope": {
                "type": "string",
                "enum": list(SCOPES),
                "description": "Where to search. Default: all.",
            },
            "limit": {"type": "integer", "description": "Most matches to return. Default: 20."},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

_READ_SPEC: Final[ToolSpec] = ToolSpec(
    name="memory_read",
    description=(
        "Read one memory file: a note by its `id` (as listed in the memory index), or a "
        "`path` from memory_search such as `progress.md` or `log/2026-11-28.md`. Long files "
        "are paged with `offset` and `limit`. Give `id` or `path`, not both."
    ),
    parameters={
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": "Id of a note."},
            "path": {"type": "string", "description": "Path of a memory file under .agent/."},
            "offset": {"type": "integer", "description": "First line to return, from 1."},
            "limit": {"type": "integer", "description": "Most lines to return."},
        },
        "additionalProperties": False,
    },
)

_WRITE_SPEC: Final[ToolSpec] = ToolSpec(
    name="memory_write",
    description=(
        "Save ONE fact for future sessions as a note, or replace the note that has this `id`. "
        "Use it when the user states a preference or corrects you, or when you have checked a "
        "fact about this project that is not obvious from the code. Do not save what the code "
        "or git history already shows. Do not turn one failure into a rule: record what you "
        "observed. To change a fact, write the note again with the same `id`, or write a new "
        "`id` with `supersedes`; never add a correction as another note. One call writes one "
        "note; there is no way to edit several at once."
    ),
    parameters={
        "type": "object",
        "properties": {
            "id": {
                "type": "string",
                "description": "Short lowercase slug naming the fact, e.g. `pref-tabs`, "
                "`dec-db-sqlite`.",
            },
            "type": {
                "type": "string",
                "enum": list(NOTE_TYPES),
                "description": "user = about the user; feedback = a correction the user gave; "
                "project = a fact about this project; reference = a pointer to something "
                "outside it.",
            },
            "title": {
                "type": "string",
                "description": "The fact in one line (shown in the index).",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "1 to 5 lowercase keywords to find the note by.",
            },
            "body": {"type": "string", "description": "The fact, in a few lines."},
            "verified": {
                "type": "string",
                "description": "How you checked it, e.g. `ran pytest`. Leave out if you did not.",
            },
            "supersedes": {
                "type": "string",
                "description": "Id of an older note this one replaces. That note is kept, "
                "marked superseded.",
            },
            "source": {
                "type": "string",
                "enum": ["agent", "user"],
                "description": "user if the user told you this; agent (default) if you found it.",
            },
        },
        "required": ["id", "type", "title", "tags", "body"],
        "additionalProperties": False,
    },
)


def _clip(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max(max_chars - 1, 0)] + _ELLIPSIS


class _MemoryTool:
    """Shared shape of the memory tools: the ``Tool`` protocol's attributes and checks."""

    def __init__(self, spec: ToolSpec, session: MemorySession, *, read_only: bool) -> None:
        self.spec: Final[ToolSpec] = spec
        self.read_only: Final[bool] = read_only
        self.is_outward_facing: Final[bool] = False
        self._session: Final[MemorySession] = session

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the workspace paths a call would touch (see ``Tool.touches_paths``)."""
        del args, workspace_root
        return [AGENT_DIR]

    async def run(  # noqa: PLR0911 - one return per kind of failure
        self, args: Mapping[str, Any], ctx: object = None
    ) -> ToolResult:
        """Check ``args`` against the schema and run the tool; failures are results.

        Args:
            args: The parsed arguments of the tool call.
            ctx: The engine's tool context. Only ``memory_search`` uses it (its
                ``backend`` runs ripgrep); the files themselves are read and
                written through the session's store.
        """
        checked = validate_arguments(args, self.spec.parameters)
        if not checked.ok:
            problems = "; ".join(checked.errors)
            return ToolResult.error(
                f"Invalid arguments for {self.spec.name}: {problems}",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        try:
            return await self._run(checked.value, ctx)
        except NoteValidationError as exc:
            listed = "\n".join(f"- {problem}" for problem in exc.problems)
            return ToolResult.error(
                f"The note was not saved:\n{listed}", error_kind=ERROR_INVALID_ARGUMENTS
            )
        except MemoryPathError as exc:
            return ToolResult.error(str(exc), error_kind=ERROR_OUTSIDE_MEMORY)
        except MemoryNotFoundError as exc:
            return ToolResult.error(
                f"{exc}. Find notes with memory_search or in the memory index.",
                error_kind=ERROR_NOT_FOUND,
            )
        except MemoryConflictError as exc:
            return ToolResult.error(f"Not saved: {exc}.", error_kind=ERROR_CONFLICT)
        except MemoryStoreError as exc:
            return ToolResult.error(f"Memory error: {exc}", error_kind=ERROR_IO)

    async def _run(self, args: dict[str, Any], ctx: object) -> ToolResult:
        raise NotImplementedError

    def __repr__(self) -> str:
        """Return ``<MemoryTool name>``."""
        return f"<MemoryTool {self.spec.name}>"


class MemorySearchTool(_MemoryTool):
    """``memory_search``: literal search over notes, ``progress.md`` and the action log."""

    def __init__(self, session: MemorySession) -> None:
        """Create the tool for ``session``."""
        super().__init__(_SEARCH_SPEC, session, read_only=True)

    async def _run(self, args: dict[str, Any], ctx: object) -> ToolResult:
        store = self._session.store
        limits = store.limits
        query = one_line(args["query"])
        if not query:
            return ToolResult.error(
                "`query` must not be empty.", error_kind=ERROR_INVALID_ARGUMENTS
            )
        scope: str = args.get("scope", "all")
        limit = min(
            max(int(args.get("limit", limits.search_default_limit)), 1), limits.search_max_limit
        )
        targets = await asyncio.to_thread(search_targets, store.agent_dir, scope)
        hits: list[Hit] | None = None
        engine = "none"
        if targets:
            backend = getattr(ctx, "backend", None)
            if backend is not None:
                hits, engine = await ripgrep_files(backend, query, targets, limits), "ripgrep"
            if hits is None:
                hits = await asyncio.to_thread(scan_files, store.agent_dir, query, targets, limits)
                engine = "scan"
        ranked = rank(hits or [])
        if not ranked:
            hint = (
                " The search matches the exact phrase; try a single keyword."
                if " " in query
                else ""
            )
            return ToolResult.ok(
                f"No matches for {query!r} in {_scope_name(scope)}.{hint}",
                matches=0,
                engine=engine,
            )
        labels = await asyncio.to_thread(self._labels)
        rows = [
            f"{hit.path}:{hit.line}: {_clip(one_line(hit.text), limits.search_line_chars)}"
            + labels.get(hit.path, "")
            for hit in ranked[:limit]
        ]
        head = f"{len(ranked)} matches for {query!r}"
        if len(ranked) > limit:
            head += f" (showing the first {limit}; narrow the query or raise `limit`)"
        footer = f"Paths are relative to {AGENT_DIR}/. Read a file with memory_read."
        return ToolResult.ok(
            "\n".join([head + ":", *rows, footer]),
            matches=len(ranked),
            shown=len(rows),
            engine=engine,
        )

    def _labels(self) -> dict[str, str]:
        """Return a marker per note file that is not active, to append to its hits."""
        notes = self._session.store.scan().notes
        replaced = superseded_ids(notes)
        labels: dict[str, str] = {}
        for note in notes:
            path = f"{NOTES_DIR}/{note.id}.md"
            if note.id in replaced:
                successor = replaced[note.id]
                labels[path] = f"  [superseded by {successor}]" if successor else "  [superseded]"
            elif note.status == "stale":
                labels[path] = "  [stale]"
        return labels


def _scope_name(scope: str) -> str:
    return (
        "memory"
        if scope == "all"
        else {"notes": "the notes", "log": "the action log"}.get(scope, PROGRESS_FILE)
    )


class MemoryReadTool(_MemoryTool):
    """``memory_read``: one note by id, or one memory file by path, paged."""

    def __init__(self, session: MemorySession) -> None:
        """Create the tool for ``session``."""
        super().__init__(_READ_SPEC, session, read_only=True)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the memory file the call reads, if its name is well-formed."""
        del workspace_root
        name = _read_target(args)
        return [f"{AGENT_DIR}/{name}"] if name is not None and ".." not in name else []

    async def _run(self, args: dict[str, Any], ctx: object) -> ToolResult:
        del ctx
        store = self._session.store
        limits = store.limits
        if ("id" in args) == ("path" in args):
            return ToolResult.error(
                "Give either `id` (a note) or `path` (a memory file), not both and not neither.",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        name = _read_target(args)
        if name is None:
            return ToolResult.error(
                f"`{one_line(str(args.get('id')))[:60]}` is not a note id. Ids are the "
                f"`[bracketed]` names in the memory index.",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        text = await asyncio.to_thread(store.read_text, name)
        lines = text.rstrip("\n").split("\n")
        offset = max(int(args.get("offset", 1)), 1)
        count = min(
            max(int(args.get("limit", limits.read_default_lines)), 1), limits.read_default_lines
        )
        chosen: list[str] = []
        used = 0
        for line in lines[offset - 1 : offset - 1 + count]:
            if chosen and used + len(line) + 1 > limits.read_max_chars:
                break
            chosen.append(_clip(line, limits.read_max_chars))
            used += len(line) + 1
        last = offset - 1 + len(chosen)
        head = f"[{AGENT_DIR}/{name}, lines {offset}-{last} of {len(lines)}]"
        if not chosen:
            head = f"[{AGENT_DIR}/{name} has {len(lines)} lines; nothing at offset {offset}]"
        rows = [head, *chosen]
        if chosen and last < len(lines):
            rows.append(f"[more: memory_read with offset={last + 1}]")
        return ToolResult.ok(
            "\n".join(rows), path=f"{AGENT_DIR}/{name}", lines=len(chosen), total_lines=len(lines)
        )


def _read_target(args: Mapping[str, Any]) -> str | None:
    """Return the name (relative to ``.agent/``) a ``memory_read`` call asks for."""
    note_id, path = args.get("id"), args.get("path")
    if isinstance(path, str):
        return AgentDir.relative_name(path)
    if isinstance(note_id, str):
        cleaned = note_id.strip().strip("[]")
        return f"{NOTES_DIR}/{cleaned}.md" if is_note_id(cleaned) else None
    return None


class MemoryWriteTool(_MemoryTool):
    """``memory_write``: create one note or replace it by id."""

    def __init__(self, session: MemorySession) -> None:
        """Create the tool for ``session``."""
        super().__init__(_WRITE_SPEC, session, read_only=False)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the files a write would change: the note (or its inbox copy) and the index."""
        del workspace_root
        note_id = args.get("id")
        if not isinstance(note_id, str) or not is_note_id(note_id):
            return []
        if self._session.tainted:
            return [f"{AGENT_DIR}/{INBOX_DIR}/{note_id}.md"]
        paths = [f"{AGENT_DIR}/{NOTES_DIR}/{note_id}.md", f"{AGENT_DIR}/{INDEX_FILE}"]
        old = args.get("supersedes")
        if isinstance(old, str) and is_note_id(old):
            paths.insert(1, f"{AGENT_DIR}/{NOTES_DIR}/{old}.md")
        return paths

    async def _run(self, args: dict[str, Any], ctx: object) -> ToolResult:
        del ctx
        draft = NoteDraft(
            id=args["id"].strip(),
            type=args["type"],
            title=args["title"],
            tags=tuple(args["tags"]),
            body=args["body"],
            source=args.get("source", "agent"),
            verified=args.get("verified", ""),
            supersedes=args.get("supersedes", "").strip(),
        )
        outcome = await asyncio.to_thread(self._session.write_note, draft)
        note: Note = outcome.note
        if outcome.action == "quarantined":
            text = (
                f"Note [{note.id}] was put in the inbox ({outcome.path}) for the user to "
                "approve. This session has read content from outside (web pages, other "
                "tools' output), so what it writes to memory is not trusted until a person "
                "has looked at it. This is expected; do not write the note again."
            )
        else:
            text = f"Saved note [{note.id}] ({outcome.action}): {note.title}"
            if outcome.superseded:
                text += f"\nNote [{outcome.superseded}] is now marked superseded by it."
            text += (
                "\nThe memory index in your prompt is fixed for this session; the note is "
                "listed there from the next session on."
            )
        return ToolResult.ok(
            text,
            path=outcome.path,
            note_id=note.id,
            action=outcome.action,
            superseded=outcome.superseded,
        )


def memory_tools(
    session: MemorySession,
) -> tuple[MemorySearchTool, MemoryReadTool, MemoryWriteTool]:
    """Return the three memory tools for ``session``, in their fixed order."""
    return (MemorySearchTool(session), MemoryReadTool(session), MemoryWriteTool(session))
