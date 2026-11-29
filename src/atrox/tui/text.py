"""Small text helpers of the terminal UI. No Textual here: plain functions."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

__all__ = [
    "NOTE_PREFIX",
    "clean",
    "display_path",
    "format_duration",
    "format_tokens",
    "one_line",
    "plural",
    "summarize_arguments",
]

NOTE_PREFIX: Final[str] = "[note from the user's terminal]"
"""Starts a message the UI hands the agent on its own (after an undo, say)."""

# C0 and C1 control characters except tab and newline, and DEL.
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# The argument that says most about a call, by preference.
_KEY_ARGUMENTS: Final[tuple[str, ...]] = ("command", "path", "file_path", "pattern", "query", "url")
_MS_PER_S: Final[int] = 1000
_S_PER_MIN: Final[int] = 60
_THOUSAND: Final[int] = 1000
_MILLION: Final[int] = 1_000_000


def clean(text: str) -> str:
    """Return ``text`` without terminal control characters (tab and newline stay).

    Text from a model or a tool must not move the cursor, recolour or retitle the
    terminal. Carriage returns go too: a lone one would let later text overwrite a
    line.
    """
    return _CONTROL.sub("", text)


def one_line(text: str, width: int) -> str:
    """Return the first line of ``text``, cut to ``width`` characters."""
    lines = clean(text).strip().splitlines() or [""]
    line = lines[0].replace("\t", " ")
    more = len(lines) > 1
    if len(line) > width:
        return line[: max(1, width - 1)] + "…"
    return line + (" …" if more else "")


def summarize_arguments(arguments: Mapping[str, Any] | None, width: int = 100) -> str:
    """Return a one-line summary of a tool call's arguments.

    The command of ``bash``, the path of the file tools, the pattern of the search
    tools; for anything else the arguments as compact JSON.
    """
    if not arguments:
        return ""
    for key in _KEY_ARGUMENTS:
        value = arguments.get(key)
        if isinstance(value, str) and value.strip():
            return one_line(value, width)
    try:
        text = json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(dict(arguments))
    return one_line(text, width)


def format_duration(milliseconds: int) -> str:
    """Return a duration for people: ``0.4s``, ``12.3s``, ``2m 05s``."""
    seconds = milliseconds / _MS_PER_S
    if seconds < _S_PER_MIN:
        return f"{seconds:.1f}s"
    minutes, rest = divmod(round(seconds), _S_PER_MIN)
    return f"{minutes}m {rest:02d}s"


def format_tokens(count: int) -> str:
    """Return a token count for people: ``812``, ``6.6k``, ``1.2M``."""
    if count < _THOUSAND:
        return str(count)
    if count < _MILLION:
        return f"{count / _THOUSAND:.1f}k"
    return f"{count / _MILLION:.1f}M"


def plural(count: int, noun: str) -> str:
    """Return ``"1 step"`` or ``"3 steps"``."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def display_path(path: str | Path, home: Path | None = None) -> str:
    """Return ``path`` with the user's home directory written as ``~``.

    Shorter on screen, and a screenshot of the UI does not carry the user's name.
    """
    text = str(path)
    try:
        base = home if home is not None else Path.home()
        relative = Path(text).resolve().relative_to(base.resolve())
    except (ValueError, OSError, RuntimeError):
        return text
    return "~" if not relative.parts else "~/" + relative.as_posix()
