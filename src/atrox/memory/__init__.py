"""Layer L3: ``atrox.memory``.

File-based memory in the workspace's ``.agent/`` directory, with the structure
enforced by the harness rather than trusted to the model (``docs/DESIGN.md``
section 7). Independent of the other L3 packages.

* ``layout``: the directory, its size limits and safe path resolution.
* ``notes``: the note schema (one fact per file, fixed frontmatter).
* ``store``: :class:`MemoryStore` (replace-by-id, supersede, inbox, generated index).
* ``index``: the generated ``MEMORY.md``.
* ``actionlog``: the append-only daily action log.
* ``progress``: ``progress.md``, the handoff between sessions.
* ``locking``: cross-process locks for the files several sessions write.
* ``search``: literal search over notes, handoff and log.
* ``session``: :class:`MemorySession`, one session's view (frozen index block,
  per-turn block, action record, handoff, taint).
* ``tools``: ``memory_search``, ``memory_read``, ``memory_write``.
* ``garden``: clean-up proposals as a diff.

The names below are the public API of the layer; import them from ``atrox.memory``.
"""

from atrox.memory.actionlog import Action, ActionLog, summarize_args
from atrox.memory.errors import (
    MemoryConflictError,
    MemoryNotFoundError,
    MemoryPathError,
    MemoryStoreError,
    NoteValidationError,
    UnreadableNoteError,
)
from atrox.memory.garden import FileEdit, GardenReport, Proposal, apply_report, garden
from atrox.memory.index import active_notes, render_index
from atrox.memory.layout import (
    AGENT_DIR,
    INBOX_DIR,
    INDEX_FILE,
    LOG_DIR,
    NOTES_DIR,
    PROGRESS_FILE,
    TASKS_FILE,
    AgentDir,
    MemoryLimits,
)
from atrox.memory.notes import (
    NOTE_SOURCES,
    NOTE_STATUSES,
    NOTE_TYPES,
    Note,
    NoteDraft,
    parse_note,
    render_note,
    validate_draft,
)
from atrox.memory.progress import (
    HandoffReason,
    ProgressEntry,
    ProgressFile,
    ProgressUpdate,
    Todo,
    fallback_update,
    parse_progress,
    parse_update,
    progress_prompt,
    render_progress,
)
from atrox.memory.session import (
    MEMORY_FRAMING,
    TAINT_TRANSITIONS,
    MemorySession,
    ModelAsker,
    TaintState,
    always_loaded_block,
)
from atrox.memory.store import InvalidNote, MemoryStore, NoteScan, WriteOutcome
from atrox.memory.tools import MemoryReadTool, MemorySearchTool, MemoryWriteTool, memory_tools

__all__ = [
    "AGENT_DIR",
    "INBOX_DIR",
    "INDEX_FILE",
    "LOG_DIR",
    "MEMORY_FRAMING",
    "NOTES_DIR",
    "NOTE_SOURCES",
    "NOTE_STATUSES",
    "NOTE_TYPES",
    "PROGRESS_FILE",
    "TAINT_TRANSITIONS",
    "TASKS_FILE",
    "Action",
    "ActionLog",
    "AgentDir",
    "FileEdit",
    "GardenReport",
    "HandoffReason",
    "InvalidNote",
    "MemoryConflictError",
    "MemoryLimits",
    "MemoryNotFoundError",
    "MemoryPathError",
    "MemoryReadTool",
    "MemorySearchTool",
    "MemorySession",
    "MemoryStore",
    "MemoryStoreError",
    "MemoryWriteTool",
    "ModelAsker",
    "Note",
    "NoteDraft",
    "NoteScan",
    "NoteValidationError",
    "ProgressEntry",
    "ProgressFile",
    "ProgressUpdate",
    "Proposal",
    "TaintState",
    "Todo",
    "UnreadableNoteError",
    "WriteOutcome",
    "active_notes",
    "always_loaded_block",
    "apply_report",
    "fallback_update",
    "garden",
    "memory_tools",
    "parse_note",
    "parse_progress",
    "parse_update",
    "progress_prompt",
    "render_index",
    "render_note",
    "render_progress",
    "summarize_args",
    "validate_draft",
]
