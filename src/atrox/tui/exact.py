r"""The exact text of an action, for approvals: nothing hidden, nothing that misleads.

The approval card must show the string that will run, not a cleaned-up version of
it. So instead of deleting what a terminal would act on, this module makes it
*visible*:

* C0/C1 control characters (ESC, CR, BEL, DEL ...) become escapes such as ``\x1b``
  and ``\\r`` (tab and new line stay what they are);
* bidirectional overrides and isolates and invisible characters (zero-width spaces
  and joiners, the byte-order mark, line and paragraph separators, the soft
  hyphen) become ``<U+202E>``, so a Trojan-Source command cannot read differently
  from what it does.

Everything here is plain Python and bounded: :func:`exact_lines` cuts a body to a
number of lines and each line to a number of characters, and says exactly how much
it left out, so building a card for a 5 MB ``write`` costs the same as for a small
one. The full text is shown on request, by a viewer that renders only what is on
screen (``atrox.tui.viewer``).
"""

import difflib
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

__all__ = [
    "DIFF_LIMIT_CHARS",
    "LINE_CHARS",
    "ExactLine",
    "ExactText",
    "diff_of",
    "exact_lines",
    "has_special",
    "visible",
    "visible_parts",
]

LINE_CHARS: Final[int] = 2000
"""Characters of one line the card shows before it says how many more there are."""

DIFF_LIMIT_CHARS: Final[int] = 200_000
"""Largest edit (old and new text together) that is diffed line by line; a larger
one is shown as all old lines removed and all new lines added (still exact)."""

# Control characters (except tab and new line), DEL and the C1 range.
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# Bidi embeddings, overrides and isolates, marks, zero-width and other invisible
# or line-breaking characters.
_INVISIBLE: Final[re.Pattern[str]] = re.compile(
    r"[\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e\u2060-\u2064\u2066-\u2069\ufeff]"
)
_NAMED: Final[Mapping[str, str]] = MappingProxyType({"\r": "\\r", "\x1b": "\\x1b", "\x00": "\\0"})
_SPECIAL: Final[re.Pattern[str]] = re.compile(f"{_CONTROL.pattern}|{_INVISIBLE.pattern}")


def _escape(char: str) -> str:
    if _INVISIBLE.fullmatch(char):
        return f"<U+{ord(char):04X}>"
    return _NAMED.get(char, f"\\x{ord(char):02x}")


def has_special(text: str) -> bool:
    """Whether ``text`` holds a control or invisible character."""
    return _SPECIAL.search(text) is not None


def visible(text: str) -> str:
    """Return ``text`` with every control or invisible character written out."""
    return _SPECIAL.sub(lambda match: _escape(match.group()), text)


def visible_parts(text: str) -> Iterator[tuple[str, bool]]:
    """Yield ``(piece, escaped)`` pairs of ``visible(text)``; ``escaped`` marks an escape."""
    position = 0
    for match in _SPECIAL.finditer(text):
        if match.start() > position:
            yield text[position : match.start()], False
        yield _escape(match.group()), True
        position = match.end()
    if position < len(text):
        yield text[position:], False


@dataclass(frozen=True, slots=True)
class ExactLine:
    """One line of an exact view.

    Attributes:
        text: The line as written (not yet made visible), possibly cut.
        cut: Characters left out at the end of the line.
        mark: ``"+"``, ``"-"`` or ``" "`` for a diff line; ``""`` otherwise.
        number: The line number (of a file's content), or 0.
    """

    text: str
    cut: int = 0
    mark: Literal["+", "-", " ", ""] = ""
    number: int = 0


@dataclass(frozen=True, slots=True)
class ExactText:
    """A bounded view of a long text.

    Attributes:
        lines: The lines shown.
        total: Lines in the whole text.
        hidden: Lines not shown (``total - len(lines)``).
        cut_lines: Shown lines that were cut short.
    """

    lines: tuple[ExactLine, ...]
    total: int
    hidden: int
    cut_lines: int

    @property
    def complete(self) -> bool:
        """Whether nothing was left out."""
        return self.hidden == 0 and self.cut_lines == 0


def _cut(line: str, line_chars: int) -> tuple[str, int]:
    if len(line) <= line_chars:
        return line, 0
    return line[:line_chars], len(line) - line_chars


def exact_lines(
    text: str, *, max_lines: int | None, line_chars: int | None = LINE_CHARS, numbered: bool
) -> ExactText:
    """Return the first ``max_lines`` lines of ``text``, each cut to ``line_chars``.

    Only the lines shown are split off, so a huge text costs about as much as the
    part of it that is shown, plus one count of its new lines.
    """
    total = text.count("\n") + 1 if text else 0
    if text.endswith("\n"):
        total -= 1
    limit = total if max_lines is None else min(max_lines, total)
    pieces = text.split("\n", limit)[:limit]
    lines: list[ExactLine] = []
    cut_lines = 0
    for index, piece in enumerate(pieces, start=1):
        shown, cut = _cut(piece, line_chars) if line_chars is not None else (piece, 0)
        cut_lines += 1 if cut else 0
        lines.append(ExactLine(shown, cut, "", index if numbered else 0))
    return ExactText(tuple(lines), total, total - len(lines), cut_lines)


def diff_of(
    old: str,
    new: str,
    *,
    max_lines: int | None,
    line_chars: int | None = LINE_CHARS,
    limit_chars: int = DIFF_LIMIT_CHARS,
) -> tuple[ExactText, int, int]:
    """Return the line diff of an edit, bounded, and the counts of added and removed lines.

    Edits larger than ``limit_chars`` are not matched (``SequenceMatcher`` is
    quadratic in the worst case): every old line is shown removed and every new
    line added, which is still exactly what the edit does.
    """
    old_lines, new_lines = old.splitlines(), new.splitlines()
    marked: list[tuple[Literal["+", "-", " "], str]] = []
    if len(old) + len(new) > limit_chars:
        marked.extend(("-", line) for line in old_lines)
        marked.extend(("+", line) for line in new_lines)
    else:
        matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
        for tag, a0, a1, b0, b1 in matcher.get_opcodes():
            if tag == "equal":
                marked.extend((" ", line) for line in old_lines[a0:a1])
                continue
            marked.extend(("-", line) for line in old_lines[a0:a1])
            marked.extend(("+", line) for line in new_lines[b0:b1])
    added = sum(1 for mark, _ in marked if mark == "+")
    removed = sum(1 for mark, _ in marked if mark == "-")
    shown = marked if max_lines is None else marked[:max_lines]
    lines: list[ExactLine] = []
    cut_lines = 0
    for mark, line in shown:
        text, cut = _cut(line, line_chars) if line_chars is not None else (line, 0)
        cut_lines += 1 if cut else 0
        lines.append(ExactLine(text, cut, mark))
    return ExactText(tuple(lines), len(marked), len(marked) - len(lines), cut_lines), added, removed
