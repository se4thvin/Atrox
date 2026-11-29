"""Showing what a tool call does to a file: diffs for ``edit``, content for ``write``.

Pure functions that turn a call's arguments into Rich renderables. The same views
serve the tool card (after the fact, cut to a few lines) and the approval card
(before the fact, complete).

An ``edit`` call names the exact text to replace and its replacement, not line
numbers, so the diff is between those two snippets: the lines that go, the lines
that come, and the unchanged lines between them.
"""

import difflib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Final

from rich.console import RenderableType
from rich.syntax import Syntax
from rich.text import Text

from atrox.tui.text import clean
from atrox.tui.theme import Palette

__all__ = [
    "EDIT_TOOLS",
    "WRITE_TOOLS",
    "CallView",
    "call_view",
    "code_block",
    "diff_lines",
    "lexer_for",
    "payload_view",
]

EDIT_TOOLS: Final[frozenset[str]] = frozenset({"edit"})
WRITE_TOOLS: Final[frozenset[str]] = frozenset({"write"})

_MAX_LINE_CHARS: Final[int] = 2000
_LEXERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        ".py": "python",
        ".pyi": "python",
        ".js": "javascript",
        ".mjs": "javascript",
        ".ts": "typescript",
        ".tsx": "tsx",
        ".jsx": "jsx",
        ".json": "json",
        ".toml": "toml",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".md": "markdown",
        ".sh": "bash",
        ".bash": "bash",
        ".rs": "rust",
        ".go": "go",
        ".c": "c",
        ".h": "c",
        ".cpp": "cpp",
        ".java": "java",
        ".rb": "ruby",
        ".html": "html",
        ".css": "css",
        ".sql": "sql",
        ".xml": "xml",
        ".ini": "ini",
        ".cfg": "ini",
    }
)


@dataclass(frozen=True, slots=True)
class CallView:
    """A tool call's effect, ready to draw.

    Attributes:
        title: What the view shows, e.g. ``src/app.py  +3 -1``.
        body: The diff or the content.
        hidden: Lines left out because of the line limit.
    """

    title: str
    body: RenderableType
    hidden: int = 0


def lexer_for(path: str) -> str:
    """Return the Pygments lexer for a file name; ``text`` if it is not known."""
    return _LEXERS.get(PurePosixPath(path.replace("\\", "/")).suffix.lower(), "text")


def diff_lines(old: str, new: str) -> list[str]:
    """Return the line diff of two snippets: each line prefixed ``-``, ``+`` or a space."""
    old_lines, new_lines = clean(old).splitlines(), clean(new).splitlines()
    lines: list[str] = []
    for tag, a0, a1, b0, b1 in difflib.SequenceMatcher(
        a=old_lines, b=new_lines, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            lines.extend(f" {line}" for line in old_lines[a0:a1])
            continue
        lines.extend(f"-{line}" for line in old_lines[a0:a1])
        lines.extend(f"+{line}" for line in new_lines[b0:b1])
    return lines


def code_block(code: str, lexer: str, palette: Palette, *, line_numbers: bool = False) -> Syntax:
    """Return ``code`` highlighted for the theme, on the widget's own background."""
    return Syntax(
        code,
        lexer,
        theme=palette.syntax,
        background_color="default",
        word_wrap=True,
        line_numbers=line_numbers,
    )


def call_view(  # noqa: PLR0911 - one exit per kind of call and missing argument
    name: str, arguments: Mapping[str, Any] | None, palette: Palette, *, max_lines: int | None
) -> CallView | None:
    """Return the view of a file-changing call, or ``None`` if ``name`` is not one.

    Args:
        name: The tool name.
        arguments: The call's parsed arguments.
        palette: The theme's colours.
        max_lines: Most lines to show; ``None`` shows everything (approvals).
    """
    if not arguments:
        return None
    path = arguments.get("path")
    if not isinstance(path, str):
        return None
    shown_path = clean(path)
    if name in EDIT_TOOLS:
        old, new = arguments.get("old_text"), arguments.get("new_text")
        if not isinstance(old, str) or not isinstance(new, str):
            return None
        lines = diff_lines(old, new)
        added = sum(1 for line in lines if line.startswith("+"))
        removed = sum(1 for line in lines if line.startswith("-"))
        shown, hidden = _limit(lines, max_lines)
        title = f"{shown_path}  +{added} -{removed}"
        if arguments.get("replace_all") is True:
            title += "  (every occurrence)"
        return CallView(title, code_block("\n".join(shown), "diff", palette), hidden)
    if name in WRITE_TOOLS:
        content = arguments.get("content")
        if not isinstance(content, str):
            return None
        lines = clean(content).splitlines()
        shown, hidden = _limit(lines, max_lines)
        title = f"{shown_path}  {len(lines)} line{'' if len(lines) == 1 else 's'}"
        body = code_block("\n".join(shown), lexer_for(path), palette, line_numbers=True)
        return CallView(title, body, hidden)
    return None


def payload_view(arguments: Mapping[str, Any], palette: Palette) -> RenderableType:
    """Return a call's exact arguments as highlighted JSON (the fallback view)."""
    try:
        text = json.dumps(dict(arguments), ensure_ascii=False, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        return Text(clean(str(dict(arguments))))
    return code_block(clean(text), "json", palette)


def _limit(lines: list[str], max_lines: int | None) -> tuple[list[str], int]:
    cut = [line[:_MAX_LINE_CHARS] for line in lines]
    if max_lines is None or len(cut) <= max_lines:
        return cut, 0
    return cut[:max_lines], len(cut) - max_lines
