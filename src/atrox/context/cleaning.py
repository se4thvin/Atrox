r"""Cleaning of raw tool output: the lossless part of the tier-0 pipeline.

Three steps, each a pure function:

* :func:`decode_output`: bytes to text, never failing on invalid input.
* :func:`render_line`: what a terminal would show for one line. Escape sequences
  are removed and carriage returns, backspaces and erase-line sequences are
  applied, so a progress bar that redraws itself leaves only its final state.
* :func:`clean_lines`: all lines of an output, with runs of repeated lines
  collapsed. Every resulting line keeps the line numbers it had in the raw
  output, so the model can page the spilled file with those numbers.

A line ends at ``\n`` only (as for ``sed`` and ``wc``); a lone ``\r`` starts a
redraw of the line. Column positions count code points, not display cells: after a redraw
over wide characters the result may differ from a real terminal by a few cells.
Sequences that move the cursor to another line are removed, not applied; the
repeated lines such a redraw leaves behind are caught by the collapsing step.
"""

import codecs
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

__all__ = [
    "CleanLine",
    "CleanedOutput",
    "clean_lines",
    "decode_output",
    "line_shape",
    "looks_binary",
    "plain_lines",
    "render_line",
    "split_lines",
]

# One alternative per kind of control sequence; the order matters.
_CONTROL: Final[re.Pattern[str]] = re.compile(
    # CSI: ESC [ (or the 8-bit form) parameters intermediates final. Colours,
    # cursor moves, erases.
    r"(?:\x1b\[|\x9b)(?P<params>[0-?]*)[ -/]*(?P<final>[@-~])"
    # OSC: ESC ] ... ended by BEL or ESC \ (window titles, hyperlinks).
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"
    # DCS, SOS, PM, APC: ESC P/X/^/_ ... ESC \.
    r"|\x1b[PX^_][^\x1b]*(?:\x1b\\)?"
    # Every other escape: ESC intermediates final (charset selection, keypad ...).
    r"|\x1b[ -/]*[0-~]"
    r"|\x1b"
    r"|(?P<cr>\r)"
    r"|(?P<bs>\x08)"
    # Remaining C0 and C1 control characters, except tab. C1 includes the 8-bit CSI.
    r"|[\x00-\x07\x0b-\x1f\x7f-\x9f]"
)
_LINE_END: Final[re.Pattern[str]] = re.compile(r"\r+\n")
# A cursor move larger than this is clamped, so a hostile `ESC [ 999999999 C`
# cannot make a line of that many spaces, and a line full of cursor moves and
# erases costs at most this many cell writes per sequence.
_MAX_COLUMN: Final[int] = 1024
# CSI final bytes that are applied: erase in line, cursor to column, forward, back.
_CURSOR_FINALS: Final[frozenset[str]] = frozenset("KGCD")

_DIGITS: Final[re.Pattern[str]] = re.compile(r"[0-9]+")
_REPEATED_SYMBOL: Final[re.Pattern[str]] = re.compile(r"([^A-Za-z0-9])\1+")

# Code points that do not appear in text output: U+FFFD (an undecodable byte) and
# control characters other than tab, newline, carriage return, backspace, form
# feed, bell and escape.
_JUNK: Final[re.Pattern[str]] = re.compile(r"[\ufffd\x00-\x06\x0b\x0e-\x1a\x1c-\x1f\x7f-\x9f]")
_BINARY_PERCENT: Final[int] = 30
# Bytes after a UTF-16 byte order mark that are checked for looking like text.
_UTF16_SAMPLE: Final[int] = 256

IDENTICAL_RUN_MIN: Final[int] = 3
"""Default length from which a run of identical lines is collapsed."""
SIMILAR_RUN_MIN: Final[int] = 5
"""Default length from which a run of near-identical lines is collapsed."""


@dataclass(frozen=True, slots=True)
class CleanLine:
    """One line of cleaned output.

    Attributes:
        text: The line, without its newline.
        first: Number (from 1) of the raw line this line came from; for a
            collapsed run, of the first raw line of the run.
        last: Number of the last raw line this line stands for (``first`` unless
            the line is a collapsed run).
    """

    text: str
    first: int
    last: int


@dataclass(frozen=True, slots=True)
class CleanedOutput:
    """The result of :func:`clean_lines`.

    Attributes:
        lines: The cleaned lines, in order.
        identical_collapsed: Raw lines removed because they repeated the line
            before them exactly. Nothing is lost: the kept line says how often.
        similar_collapsed: Raw lines removed from the middle of runs of
            near-identical lines. Their text is only in the raw output.
    """

    lines: tuple[CleanLine, ...]
    identical_collapsed: int = 0
    similar_collapsed: int = 0


def decode_output(raw: bytes) -> str:
    """Decode raw output to text; invalid input never raises.

    UTF-8 is assumed, and bytes that are not valid become U+FFFD. A UTF-8 byte
    order mark is dropped. A UTF-16 byte order mark is honoured (some Windows
    tools write UTF-16) if the bytes after it look like UTF-16 text, that is, if
    many of them are zero; binary data that happens to start with ``FF FE`` stays
    undecodable and is recognised as binary.

    Args:
        raw: The bytes a tool wrote.

    Returns:
        The decoded text, without a byte order mark.
    """
    if raw.startswith(codecs.BOM_UTF8):
        return raw[len(codecs.BOM_UTF8) :].decode("utf-8", errors="replace")
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        sample = raw[2 : 2 + _UTF16_SAMPLE]
        if sample.count(0) * 4 >= len(sample):
            return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def looks_binary(text: str) -> bool:
    """Whether decoded output is binary data rather than text.

    True when more than 30% of the code points are undecodable bytes or control
    characters that text does not contain. Text in a legacy 8-bit encoding stays
    below that; compiled files and compressed data are far above it.

    Args:
        text: Output decoded by :func:`decode_output`.
    """
    if not text:
        return False
    return len(_JUNK.findall(text)) * 100 > len(text) * _BINARY_PERCENT


def render_line(line: str) -> str:
    """Return what a terminal shows after ``line`` was written to an empty row.

    Escape sequences and control characters are removed. Backspace,
    erase-in-line (``CSI K``) and horizontal cursor moves (``CSI C``, ``CSI D``,
    ``CSI G``) are applied as a terminal applies them.

    A carriage return is treated as the start of a redraw: text written after it
    replaces the whole row, not only the cells it covers. A terminal would leave
    the end of a longer earlier text in place (``6/6 [requests]ormalizer]``, from
    a real ``pip`` run); no program means that, and it is noise for the model.

    If the cursor moved, trailing spaces are dropped (they are what an overwrite
    leaves behind).

    Args:
        line: One line of output, without its newline.

    Returns:
        The visible text. A line without control characters is returned as is.
    """
    if _CONTROL.search(line) is None:
        return line
    row = _Row()
    position = 0
    moved = False
    redraw = False
    for match in _CONTROL.finditer(line):
        start = match.start()
        if start > position:
            if redraw:
                row.erase(2)
                redraw = False
            row.put(line[position:start])
        position = match.end()
        if row.apply(match):
            moved = True
            redraw = match.lastgroup == "cr"
    chunk = line[position:]
    if chunk:
        if redraw:
            row.erase(2)
        row.put(chunk)
    text = "".join(row.cells)
    return text.rstrip(" ") if moved else text


class _Row:
    """One terminal row and its cursor, for :func:`render_line`.

    Every operation costs time in proportion to the text it writes plus, for a
    cursor move, at most ``_MAX_COLUMN`` cells, so rendering a line is linear in
    its length whatever sequences it contains. ``blank`` is what makes repeated
    erase-to-start (``CSI 1 K``) cheap: the cells before it are known to be
    spaces already and are not written again.
    """

    __slots__ = ("blank", "cells", "column")

    def __init__(self) -> None:
        """Create an empty row with the cursor in the first column."""
        self.cells: list[str] = []
        self.column = 0
        self.blank = 0

    def put(self, chunk: str) -> None:
        """Write ``chunk`` at the cursor and move the cursor behind it."""
        cells = self.cells
        if self.column > len(cells):
            cells.extend(" " * (self.column - len(cells)))
        cells[self.column : self.column + len(chunk)] = chunk
        self.blank = min(self.blank, self.column)
        self.column += len(chunk)

    def erase(self, mode: int) -> None:
        """Apply ``CSI <mode> K``: erase to the end, to the start, or the whole row."""
        cells = self.cells
        if mode == 0:
            del cells[self.column :]
            self.blank = min(self.blank, len(cells))
        elif mode == 1:
            end = min(self.column + 1, len(cells))
            if end > self.blank:
                cells[self.blank : end] = " " * (end - self.blank)
                self.blank = end
        else:
            cells.clear()
            self.blank = 0

    def apply(self, match: re.Match[str]) -> bool:
        """Apply one control sequence; return whether it is one that moves or erases."""
        kind = match.lastgroup
        if kind is None:
            return False
        if kind == "cr":
            self.column = 0
            return True
        if kind == "bs":
            self.column = max(0, self.column - 1)
            return True
        final = match["final"]
        if final not in _CURSOR_FINALS:
            return False
        params = match["params"]
        if final == "K":
            self.erase(_parameter(params, default=0))
        elif final == "G":
            self.column = max(0, _parameter(params, default=1) - 1)
        else:
            distance = max(1, _parameter(params, default=1))
            if final == "D":
                self.column = max(0, self.column - distance)
            else:
                # Forward, but never past the clamp (a cursor that text has
                # carried further stays where it is).
                self.column = min(max(self.column, _MAX_COLUMN), self.column + distance)
        return True


def _parameter(params: str, *, default: int) -> int:
    """Return the first numeric CSI parameter, clamped to ``0.._MAX_COLUMN``."""
    first = params.split(";", 1)[0]
    if not first.isascii() or not first.isdigit():
        return default
    return min(_MAX_COLUMN, int(first))


def split_lines(text: str) -> list[str]:
    r"""Split text into lines at ``\n``; a final newline does not start a line."""
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return lines


def plain_lines(text: str, *, first_line: int = 1) -> CleanedOutput:
    """Split ``text`` into numbered lines without changing them.

    For output that must reach the model verbatim, such as file content.

    Args:
        text: Decoded output.
        first_line: Raw line number of the first line of ``text``.
    """
    return CleanedOutput(
        tuple(
            CleanLine(line, number, number)
            for number, line in enumerate(split_lines(text), first_line)
        )
    )


def clean_lines(
    text: str,
    *,
    first_line: int = 1,
    identical_run_min: int = IDENTICAL_RUN_MIN,
    similar_run_min: int | None = SIMILAR_RUN_MIN,
) -> CleanedOutput:
    r"""Clean decoded terminal output and collapse repeated lines.

    Line endings are normalised (``\r\n`` to ``\n``), every line is rendered with
    :func:`render_line`, and then runs of consecutive lines are collapsed:

    * ``identical_run_min`` or more identical lines become one line followed by
      ``(repeated Nx)``; a run of blank lines becomes one blank line.
    * ``similar_run_min`` or more lines that differ only in numbers and in the
      length of runs of one symbol (``Downloading … 37%``, ``[====>    ]``) become
      the first line, ``[... N similar lines omitted (lines A-B) ...]`` and the
      last line, which is the final state of the progress they report. This
      step loses text (a column of numbers is a run of similar lines too), so
      it can be switched off; the pipeline uses it only on output that is over
      its cap.

    Args:
        text: Decoded output.
        first_line: Raw line number of the first line of ``text``.
        identical_run_min: Shortest run of identical lines that is collapsed.
        similar_run_min: Shortest run of near-identical lines that is collapsed;
            ``None`` keeps them all.

    Returns:
        The cleaned lines with their raw line numbers, and how many raw lines
        each kind of collapse removed.
    """
    rendered = [render_line(line) for line in split_lines(_LINE_END.sub("\n", text))]
    shapes = [line_shape(line) for line in rendered]
    out: list[CleanLine] = []
    identical = 0
    similar = 0
    start = 0
    count = len(rendered)
    while start < count:
        end = start + 1
        while end < count and shapes[end] == shapes[start]:
            end += 1
        run = rendered[start:end]
        first = first_line + start
        if similar_run_min is not None and _is_similar_run(run, similar_run_min):
            last = first_line + end - 1
            marker = (
                f"[... {len(run) - 2} similar lines omitted (lines {first + 1}-{last - 1}) ...]"
            )
            out.append(CleanLine(run[0], first, first))
            out.append(CleanLine(marker, first + 1, last - 1))
            out.append(CleanLine(run[-1], last, last))
            similar += len(run) - 2
        else:
            identical += _collapse_identical(run, first, identical_run_min, out)
        start = end
    return CleanedOutput(tuple(out), identical, similar)


def _collapse_identical(run: Sequence[str], first: int, run_min: int, out: list[CleanLine]) -> int:
    """Append ``run`` to ``out`` with identical neighbours merged; return lines removed.

    Lines that are all blank count as identical whatever whitespace they hold.
    """
    removed = 0
    start = 0
    while start < len(run):
        line = run[start]
        blank = not line.strip()
        end = start + 1
        while end < len(run) and (run[end] == line or (blank and not run[end].strip())):
            end += 1
        length = end - start
        if length >= run_min:
            text = "" if blank else f"{line} (repeated {length}x)"
            out.append(CleanLine(text, first + start, first + end - 1))
            removed += length - 1
        else:
            out.extend(
                CleanLine(run[index], first + index, first + index) for index in range(start, end)
            )
        start = end
    return removed


def _is_similar_run(run: Sequence[str], run_min: int) -> bool:
    """Whether a run of lines of one shape is collapsed as near-identical lines."""
    return len(run) >= run_min and not _all_equal(run) and any(map(str.strip, run))


def line_shape(line: str) -> str:
    """Return ``line`` with what differs between progress lines removed.

    Blank lines all have the same shape, whatever whitespace they hold.
    """
    if not line.strip():
        return ""
    return _REPEATED_SYMBOL.sub(r"\1", _DIGITS.sub("0", line))


def _all_equal(lines: Sequence[str]) -> bool:
    return all(line == lines[0] for line in lines)
