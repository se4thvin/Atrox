"""Searching memory: ripgrep over notes, ``progress.md`` and the action log.

Search is literal and case-insensitive: the query is a phrase, not a pattern. A
small model gets the same answer for the same question, and a query can never be
a broken regex.

ripgrep runs in the sandbox (the image ships ``rg``; the files are the same ones,
at ``/workspace/.agent``). When the sandbox has no ``rg`` or cannot be reached,
:func:`scan_files` does the same search in-process over the host files, with the
same rules, so the tool works either way and gives the same lines.

Results are ranked by where they were found, not by the order ripgrep printed
them: notes first, then the handoff file, then the log with the newest day and
the latest lines first. The cap therefore cuts old log lines, not notes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Literal

from atrox.core.errors import SandboxError
from atrox.memory.errors import MemoryStoreError
from atrox.memory.layout import AGENT_DIR, LOG_DIR, NOTES_DIR, PROGRESS_FILE, AgentDir, MemoryLimits
from atrox.sandbox.backend import ExecBackend

__all__ = ["SCOPES", "Hit", "SearchScope", "rank", "ripgrep_files", "scan_files", "search_targets"]

SearchScope = Literal["all", "notes", "progress", "log"]
SCOPES: Final[tuple[str, ...]] = ("all", "notes", "progress", "log")

_RG_NO_MATCH: Final[int] = 1
_MAX_SCAN_BYTES: Final[int] = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Hit:
    """One matching line.

    Attributes:
        path: The file, relative to ``.agent/`` (POSIX).
        line: Line number, from 1.
        text: The line.
    """

    path: str
    line: int
    text: str


def search_targets(agent_dir: AgentDir, scope: str) -> list[str]:
    """Return what to search for ``scope``, relative to ``.agent/``: existing paths only."""
    wanted = {
        "all": (NOTES_DIR, PROGRESS_FILE, LOG_DIR),
        "notes": (NOTES_DIR,),
        "progress": (PROGRESS_FILE,),
        "log": (LOG_DIR,),
    }[scope]
    return [name for name in wanted if agent_dir.path(name).exists()]


def _files(agent_dir: AgentDir, targets: Sequence[str]) -> list[str]:
    names: list[str] = []
    for target in targets:
        path = agent_dir.path(target)
        if path.is_dir():
            names += [
                f"{target}/{entry.name}"
                for entry in path.iterdir()
                if entry.name.endswith(".md") and not entry.name.startswith(".")
            ]
        elif path.is_file():
            names.append(target)
    return sorted(names)


def scan_files(
    agent_dir: AgentDir, query: str, targets: Sequence[str], limits: MemoryLimits
) -> list[Hit]:
    """Search the host files for ``query`` (literal, case-insensitive).

    Raises:
        MemoryStoreError: If a file cannot be read.
    """
    needle = query.lower()
    hits: list[Hit] = []
    for name in _files(agent_dir, targets):
        try:
            path = agent_dir.path(name)
            if not path.is_file() or path.stat().st_size > _MAX_SCAN_BYTES:
                continue
            text = path.read_bytes().decode("utf-8", errors="replace")
        except MemoryStoreError:
            continue  # a link planted among the files: not memory, not searched
        except OSError as exc:
            raise MemoryStoreError(f"cannot read {AGENT_DIR}/{name}: {exc}") from exc
        found = 0
        for number, line in enumerate(text.split("\n"), start=1):
            if needle in line.lower():
                hits.append(Hit(name, number, line.rstrip("\r")))
                found += 1
                if found >= limits.search_per_file:
                    break
    return hits


async def ripgrep_files(
    backend: ExecBackend, query: str, targets: Sequence[str], limits: MemoryLimits
) -> list[Hit] | None:
    """Search with ripgrep in the sandbox.

    Returns:
        The hits, or ``None`` if ripgrep could not be run there (not installed,
        sandbox unavailable, unexpected failure): the caller then scans the files
        itself.
    """
    command = [
        "rg",
        "--no-config",
        "--color",
        "never",
        "--no-heading",
        "--with-filename",
        "--line-number",
        "--fixed-strings",
        "--ignore-case",
        "--no-ignore",
        "--text",
        "--sort",
        "path",
        "--glob",
        "*.md",
        "--max-count",
        str(limits.search_per_file),
        "--regexp",
        query,
        "--",
        *targets,
    ]
    try:
        result = await backend.run(command, cwd=AGENT_DIR, timeout_s=limits.search_timeout_s)
    except SandboxError:
        return None
    if result.exit_code == _RG_NO_MATCH and not result.stdout.strip():
        return []
    if result.exit_code != 0:
        return None
    hits: list[Hit] = []
    for raw in result.stdout_text.splitlines():
        path, first, rest = raw.partition(":")
        number, second, text = rest.partition(":")
        if not first or not second or not number.isdigit():
            continue
        hits.append(Hit(path.replace("\\", "/").removeprefix("./"), int(number), text))
    return hits


def rank(hits: Sequence[Hit]) -> list[Hit]:
    """Order hits: notes (by file, line), then ``progress.md``, then the log, newest first."""
    notes = sorted(
        (hit for hit in hits if hit.path.startswith(NOTES_DIR + "/")),
        key=lambda hit: (hit.path, hit.line),
    )
    progress = sorted((hit for hit in hits if hit.path == PROGRESS_FILE), key=lambda hit: hit.line)
    log = sorted(
        (hit for hit in hits if hit.path.startswith(LOG_DIR + "/")),
        key=lambda hit: (hit.path, hit.line),
        reverse=True,
    )
    return [*notes, *progress, *log]
