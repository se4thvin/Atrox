"""``@path`` mentions: completing file names of the workspace in the prompt.

Typing ``@`` and a few letters offers the files and directories of the workspace
whose name or path matches. Accepting one writes the workspace-relative path into
the message (``@src/atrox/app.py``); the message goes to the model as written, and
the model reads the file with its own tools when it needs it. Nothing is inlined, so
a mention costs a few tokens and never changes what was already sent.

The listing is made on a worker thread (:meth:`WorkspaceIndex.refresh`), never on the
UI loop, and is bounded: directories that are never interesting (``.git``,
``node_modules``, virtual environments, caches) are skipped and at most
:data:`MAX_ENTRIES` paths are kept. Matching runs on the listing in memory.
"""

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from atrox.tui.commands import Completion

__all__ = ["MAX_ENTRIES", "SKIPPED_DIRECTORIES", "WorkspaceIndex", "rank"]

MAX_ENTRIES: Final[int] = 20_000
"""Most paths the index keeps; a larger workspace is listed breadth-first up to it."""

SKIPPED_DIRECTORIES: Final[frozenset[str]] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".tox",
        "dist",
        "build",
        "target",
        ".idea",
    }
)

_NO_MATCH: Final[int] = -1


def rank(path: str, query: str) -> int:  # noqa: PLR0911 - one exit per kind of match
    """Return how well ``path`` matches ``query``: lower is better, ``-1`` is no match.

    A file name that starts with the query beats a path that starts with it, which
    beats the query appearing anywhere in the name, then anywhere in the path, then
    its letters appearing in order. Case is ignored.
    """
    if not query:
        return 0
    lowered, wanted = path.lower(), query.lower()
    name = lowered.rstrip("/").rsplit("/", 1)[-1]
    if name.startswith(wanted):
        return 0
    if lowered.startswith(wanted):
        return 1
    if wanted in name:
        return 2
    if wanted in lowered:
        return 3
    position = 0
    for letter in wanted:
        position = lowered.find(letter, position) + 1
        if position == 0:
            return _NO_MATCH
    return 4


class WorkspaceIndex:
    """The files and directories of a workspace, for ``@`` completion."""

    def __init__(self, workspace: Path, *, max_entries: int = MAX_ENTRIES) -> None:
        """Create an empty index of ``workspace``; :meth:`refresh` fills it."""
        self._workspace: Final[Path] = workspace
        self._max_entries: Final[int] = max_entries
        self._entries: tuple[str, ...] = ()

    @property
    def entries(self) -> tuple[str, ...]:
        """The workspace-relative paths, directories with a trailing ``/``."""
        return self._entries

    def refresh(self) -> None:
        """List the workspace again. Blocking: call it with ``asyncio.to_thread``.

        Breadth-first, so when the limit cuts the listing it is the deepest paths
        that are missing. A directory that cannot be read is skipped.
        """
        entries: list[str] = []
        pending: list[str] = [""]
        while pending and len(entries) < self._max_entries:
            following: list[str] = []
            for relative in pending:
                try:
                    with os.scandir(self._workspace / relative) as scan:
                        children = sorted(scan, key=lambda entry: entry.name)
                except OSError:
                    continue
                for child in children:
                    path = f"{relative}{child.name}"
                    try:
                        is_directory = child.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_directory:
                        if child.name in SKIPPED_DIRECTORIES:
                            continue
                        entries.append(path + "/")
                        following.append(path + "/")
                    else:
                        entries.append(path)
            pending = following
        self._entries = tuple(entries[: self._max_entries])

    def complete(self, query: str, limit: int = 8) -> Sequence[Completion]:
        """Return the best ``limit`` paths for what was typed after ``@``."""
        scored: list[tuple[int, int, str]] = []
        for path in self._entries:
            score = rank(path, query)
            if score != _NO_MATCH:
                scored.append((score, len(path), path))
        scored.sort()
        return [
            Completion(
                label=path,
                detail="directory" if path.endswith("/") else "",
                # A directory stays open for the next component; a file is done.
                replacement=f"@{path}" if path.endswith("/") else f"@{path} ",
            )
            for _, _, path in scored[:limit]
        ]
