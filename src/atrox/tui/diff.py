"""Showing what a tool call does to a file: diffs for ``edit``, content for ``write``.

Pure functions that turn a call's arguments into Rich renderables. The same views
serve the tool card (after the fact, cut to a few lines) and the approval card
(before the fact, complete).

An ``edit`` call names the exact text to replace and its replacement, not line
numbers, so the diff is between those two snippets: the lines that go, the lines
that come, and the unchanged lines between them.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Final

from rich.console import RenderableType
from rich.syntax import Syntax
from rich.text import Text

from atrox.tui.exact import ExactText, diff_of, exact_lines, has_special, visible_parts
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
    "render_exact",
]

EDIT_TOOLS: Final[frozenset[str]] = frozenset({"edit"})
WRITE_TOOLS: Final[frozenset[str]] = frozenset({"write"})

_HIGHLIGHT_CHARS: Final[int] = 64_000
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
    exact, _, _ = diff_of(clean(old), clean(new), max_lines=None, line_chars=None)
    return [line.mark + line.text for line in exact.lines]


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


def render_exact(exact: ExactText, lexer: str, palette: Palette) -> RenderableType:
    """Draw a bounded text: highlighted when it is plain, marked up when it is not.

    Lines with escapes (control or invisible characters) or cut short are drawn as
    plain text, with the escapes in reverse video and a note on each cut line, so
    nothing that differs from what will run can hide in the highlighting.
    """
    lines = exact.lines
    special = any(line.cut or has_special(line.text) for line in lines)
    size = sum(len(line.text) for line in lines)
    numbered = bool(lines) and lines[0].number > 0
    if not special and size <= _HIGHLIGHT_CHARS:
        code = "\n".join(line.mark + line.text for line in lines)
        return code_block(code, lexer, palette, line_numbers=numbered)
    width = len(str(lines[-1].number)) if numbered else 0
    colours = {"+": palette.success, "-": palette.error}
    text = Text()
    for index, line in enumerate(lines):
        if index:
            text.append("\n")
        style = colours.get(line.mark, palette.foreground)
        if numbered:
            text.append(f"{line.number:>{width}} ", style=palette.muted)
        text.append(line.mark, style=style)
        for piece, escaped in visible_parts(line.text):
            text.append(piece, style=f"bold reverse {palette.warning}" if escaped else style)
        if line.cut:
            text.append(f" … line cut: +{line.cut} chars", style=f"bold {palette.warning}")
    return text


def call_view(  # noqa: PLR0911 - one exit per kind of call and missing argument
    name: str, arguments: Mapping[str, Any] | None, palette: Palette, *, max_lines: int | None
) -> CallView | None:
    """Return the view of a file-changing call, or ``None`` if ``name`` is not one.

    Bounded work whatever the size of the call: only the lines shown are prepared.

    Args:
        name: The tool name.
        arguments: The call's parsed arguments.
        palette: The theme's colours.
        max_lines: Most lines to show; ``None`` shows everything.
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
        exact, added, removed = diff_of(old, new, max_lines=max_lines)
        title = f"{shown_path}  +{added} -{removed}"
        if arguments.get("replace_all") is True:
            title += "  (every occurrence)"
        return CallView(title, render_exact(exact, "diff", palette), exact.hidden)
    if name in WRITE_TOOLS:
        content = arguments.get("content")
        if not isinstance(content, str):
            return None
        exact = exact_lines(content, max_lines=max_lines, numbered=True)
        title = f"{shown_path}  {exact.total} line{'' if exact.total == 1 else 's'}"
        return CallView(title, render_exact(exact, lexer_for(path), palette), exact.hidden)
    return None


def payload_view(arguments: Mapping[str, Any], palette: Palette) -> RenderableType:
    """Return a call's exact arguments as highlighted JSON (the fallback view)."""
    try:
        text = json.dumps(dict(arguments), ensure_ascii=False, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        return Text(clean(str(dict(arguments))))
    return code_block(clean(text), "json", palette)
