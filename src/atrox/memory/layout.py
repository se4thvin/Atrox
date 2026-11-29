"""The ``.agent/`` directory: names, size limits and safe path resolution.

Layout (``docs/DESIGN.md`` section 7), relative to the workspace root::

    .agent/
      MEMORY.md            index of the active notes, generated, at most 40 lines
      notes/<id>.md        one fact per file, with frontmatter
      inbox/<id>.md        notes written in tainted sessions, waiting for approval
      tasks/current.json   the todo list (written by the ``todo`` tool)
      progress.md          handoff entries of the last 10 sessions
      log/YYYY-MM-DD.md    append-only action log, written by the harness

The memory layer reads and writes these files **on the host**, through the
workspace directory, not through the sandbox backend. The workspace is a host
directory for every backend (bind-mounted at ``/workspace`` in the container), so
the model's tools see the same files. Host access keeps the harness's own writes
(one log line per tool call, the handoff at session end) free of a process spawn
per write and working when the container is stopped or gone, and it is what the
tier-0 output spill already does.

The price is that code in the sandbox can create links inside ``.agent/``. A link
planted there must never lead a harness write out of the directory, so
:meth:`AgentDir.path` refuses every path whose real location is not exactly where
its name says.
"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.core.fsutil import FileWitness
from atrox.memory.errors import MemoryPathError

__all__ = [
    "AGENT_DIR",
    "INBOX_DIR",
    "INDEX_FILE",
    "LOG_DIR",
    "NOTES_DIR",
    "PROGRESS_FILE",
    "TASKS_FILE",
    "AgentDir",
    "MemoryLimits",
]

AGENT_DIR: Final[str] = ".agent"
"""The memory root, relative to the workspace root."""
INDEX_FILE: Final[str] = "MEMORY.md"
NOTES_DIR: Final[str] = "notes"
INBOX_DIR: Final[str] = "inbox"
LOG_DIR: Final[str] = "log"
PROGRESS_FILE: Final[str] = "progress.md"
TASKS_FILE: Final[str] = "tasks/current.json"

_DIRS: Final[tuple[str, ...]] = (NOTES_DIR, INBOX_DIR, LOG_DIR, "tasks")
# One path component: no separators, no leading dot (so no `.`/`..`, no hidden
# temp files), nothing a Windows path would treat specially.
_COMPONENT: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}")
_RESERVED: Final[frozenset[str]] = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{digit}" for digit in range(1, 10)}
    | {f"lpt{digit}" for digit in range(1, 10)}
)
_MAX_DEPTH: Final[int] = 4


@dataclass(frozen=True, slots=True)
class MemoryLimits:
    """Size caps the harness enforces on memory. Plain numbers, set once per session.

    Attributes:
        index_max_lines: Most lines of ``MEMORY.md``, header included.
        index_line_chars: Longest line of the index.
        always_loaded_tokens: Token budget of the always-loaded block (memory
            index plus skills list).
        skills_max_lines: Most lines of the skills list in that block.
        note_max_chars: Longest note body.
        note_max_lines: Most lines of a note body.
        title_max_chars: Longest note title.
        max_tags: Most tags per note.
        tag_max_chars: Longest tag.
        field_max_chars: Longest ``verified`` text.
        session_writes: Most ``memory_write`` calls that save something, per session.
        session_rewrites: Most notes from earlier sessions one session may replace
            or supersede. Larger clean-ups go through ``garden`` and the user.
        search_default_limit: Matches ``memory_search`` returns by default.
        search_max_limit: Largest ``limit`` ``memory_search`` accepts.
        search_per_file: Most matches taken from one file.
        search_line_chars: Longest matching line shown.
        search_timeout_s: Time limit of the ripgrep run.
        read_default_lines: Lines ``memory_read`` returns by default.
        read_max_chars: Most characters ``memory_read`` returns.
        progress_sessions: Sessions kept in ``progress.md``.
        progress_items: Most items per section of a handoff entry.
        progress_item_chars: Longest handoff item.
        turn_block_chars: Longest per-turn "where am I" block (about 300 tokens).
        last_actions: Actions listed in that block.
        log_args_chars: Longest argument summary of an action-log line.
        log_files: Most touched files named on an action-log line.
        session_actions: Actions of the session kept in memory for the fallback
            handoff entry.
        stale_after_days: Age after which ``garden`` proposes to mark an
            unverified note stale.
    """

    index_max_lines: int = 40
    index_line_chars: int = 120
    always_loaded_tokens: int = 1500
    skills_max_lines: int = 20
    note_max_chars: int = 1200
    note_max_lines: int = 20
    title_max_chars: int = 80
    max_tags: int = 5
    tag_max_chars: int = 24
    field_max_chars: int = 120
    session_writes: int = 20
    session_rewrites: int = 5
    search_default_limit: int = 20
    search_max_limit: int = 50
    search_per_file: int = 50
    search_line_chars: int = 200
    search_timeout_s: float = 30.0
    read_default_lines: int = 200
    read_max_chars: int = 6000
    progress_sessions: int = 10
    progress_items: int = 6
    progress_item_chars: int = 200
    turn_block_chars: int = 960
    last_actions: int = 3
    log_args_chars: int = 160
    log_files: int = 5
    session_actions: int = 500
    stale_after_days: int = 90


class AgentDir:
    """The ``.agent/`` directory of one workspace, with checked path resolution.

    Attributes:
        workspace: The workspace root on the host.
        root: ``<workspace>/.agent``.
    """

    def __init__(
        self, workspace: str | os.PathLike[str], *, witness: FileWitness | None = None
    ) -> None:
        """Create the object; nothing is touched on disk.

        Args:
            workspace: The workspace root on the host.
            witness: Runs every write made through :meth:`write`, :meth:`append`
                and :meth:`remove` and records its exact bytes, as one unit
                (``atrox.safety.integrity``); ``None``: the writes just run.
        """
        self.workspace: Final[Path] = Path(workspace)
        self.root: Final[Path] = self.workspace / AGENT_DIR
        self._witness: Final[FileWitness | None] = witness

    def write(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, the memory layer replacing ``path`` with ``data``, witnessed."""
        if self._witness is None:
            act()
        else:
            self._witness.write(path, data, act)

    def append(self, path: Path, data: bytes, act: Callable[[], None]) -> None:
        """Run ``act``, the memory layer appending ``data`` to ``path``, witnessed."""
        if self._witness is None:
            act()
        else:
            self._witness.append(path, data, act)

    def remove(self, path: Path, act: Callable[[], None]) -> None:
        """Run ``act``, the memory layer deleting ``path``, witnessed."""
        if self._witness is None:
            act()
        else:
            self._witness.remove(path, act)

    def ensure(self) -> None:
        """Create ``.agent/`` and its sub-directories if they are missing.

        Raises:
            MemoryPathError: If ``.agent`` or one of the directories is a link.
            OSError: If a directory cannot be created.
        """
        for name in _DIRS:
            self.path(name).mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        """Return the host path of ``relative`` (POSIX, relative to ``.agent/``).

        Raises:
            MemoryPathError: If the name is not a plain relative path of safe
                components, or if the path (or any directory on the way, ``.agent``
                included) is a symbolic link or junction, so that the file would
                really live somewhere else.
        """
        parts = relative.split("/")
        if not 1 <= len(parts) <= _MAX_DEPTH:
            raise MemoryPathError(f"not a memory path: {relative!r}")
        for part in parts:
            if _COMPONENT.fullmatch(part) is None or part.split(".", 1)[0].lower() in _RESERVED:
                raise MemoryPathError(f"not a memory path: {relative!r}")
        target = self.root.joinpath(*parts)
        expected = Path(os.path.realpath(self.workspace)).joinpath(AGENT_DIR, *parts)
        actual = Path(os.path.realpath(target))
        if os.path.normcase(actual) != os.path.normcase(expected):
            raise MemoryPathError(
                f"{AGENT_DIR}/{relative} runs through a link and is refused as a memory path"
            )
        return target

    @staticmethod
    def relative_name(path: str) -> str:
        """Normalise a path the model wrote to a name relative to ``.agent/``.

        Accepts ``notes/x.md``, ``.agent/notes/x.md`` and
        ``/workspace/.agent/notes/x.md``. The result is not checked; pass it to
        :meth:`path`.
        """
        name = path.strip().replace("\\", "/")
        for prefix in ("/workspace/", "./"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
        if name.startswith(AGENT_DIR + "/"):
            name = name[len(AGENT_DIR) + 1 :]
        return name
