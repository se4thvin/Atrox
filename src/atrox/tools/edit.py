"""The ``edit`` tool: exact text replacement with errors that help the next try.

Small models get exact-match edits wrong often (indentation, a stale copy of the
file, a line-number prefix copied from ``read``). A bare "not found" makes them
repeat the mistake, so a failed match answers with what *is* in the file: the lines
that match when whitespace is ignored, or the most similar lines. After
``limits.edit_failures_before_hint`` failed edits of the same file in a row the
error also suggests rewriting the file with ``write``.
"""

import difflib
import re
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._files import load_text_file, locked_path, store_file
from atrox.tools._paths import relative_or_none
from atrox.tools._text import encode_text, split_lines
from atrox.tools.base import (
    ERROR_MULTIPLE_MATCHES,
    ERROR_NO_MATCH,
    ERROR_UNSUPPORTED,
    BaseTool,
    ToolContext,
    ToolFailure,
)

__all__ = ["EditTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="edit",
    description=(
        "Replace text in an existing file. `old_text` must match the file exactly, "
        "character for character including indentation, and must not contain the line "
        "numbers shown by read. It must occur exactly once (include neighbouring lines "
        "to make it unique) unless replace_all is true. Read the file before editing "
        "it. To create a file or rewrite most of one, use write."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path, relative to the workspace root.",
            },
            "old_text": {"type": "string", "description": "Exact text to replace."},
            "new_text": {
                "type": "string",
                "description": "Text to put in its place. Empty deletes old_text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence of old_text. Default false.",
            },
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
)

_SIMILARITY: Final[float] = 0.6
_MAX_CANDIDATES: Final[int] = 3
_MAX_SHOWN_LINES: Final[int] = 12
_MAX_SHOWN_CHARS: Final[int] = 200
_MAX_LISTED_MATCHES: Final[int] = 10
# Beyond these sizes the similarity search and the diff are skipped (they are
# quadratic in the worst case); the edit itself has no such limit.
_MAX_FUZZY_LINES: Final[int] = 20_000
_MAX_DIFF_REGION_LINES: Final[int] = 2_000
_DIFF_CONTEXT: Final[int] = 2
_NUMBERED_LINE: Final[re.Pattern[str]] = re.compile(r"\s*\d+\t")
_HUNK_HEADER: Final[re.Pattern[str]] = re.compile(r"@@ -(\d+)((?:,\d+)?) \+(\d+)((?:,\d+)?) @@")


class EditTool(BaseTool):
    """Replaces ``old_text`` with ``new_text`` in one file.

    The file's encoding (UTF-8 with or without BOM, UTF-16 with BOM, or raw bytes
    read as Latin-1) and its line endings are kept: text given with LF line
    breaks is matched against, and written into, a CRLF file as CRLF. The result holds a
    short unified diff of the change.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=False)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the file that would be edited."""
        path = relative_or_none(args.get("path"), workspace_root)
        return [] if path is None else [path]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        old_text: str = args["old_text"]
        new_text: str = args["new_text"]
        replace_all = bool(args.get("replace_all", False))
        if not old_text:
            raise ToolFailure(
                "old_text is empty. Give the exact text to replace, or use write to "
                "create or rewrite the file."
            )
        if old_text == new_text:
            raise ToolFailure("old_text and new_text are identical; nothing to change.")

        async with locked_path(ctx, args["path"]) as target:
            name = target.display
            decoded = await load_text_file(ctx, target)
            text = decoded.text

            crlf = _uses_crlf(text)
            needle = next(
                (form for form in (old_text, _with_eol(old_text, crlf)) if form in text), None
            )
            if needle is None:
                return self._failed(
                    ctx, name, _no_match_message(name, old_text, text), ERROR_NO_MATCH
                )
            count = text.count(needle)
            if count > 1 and not replace_all:
                return self._failed(
                    ctx,
                    name,
                    _multiple_matches_message(name, needle, text, count),
                    ERROR_MULTIPLE_MATCHES,
                )

            replacement = _with_eol(new_text, crlf)
            updated = text.replace(needle, replacement)
            if updated == text:
                raise ToolFailure("old_text and new_text are identical; nothing to change.")
            try:
                data = encode_text(updated, decoded.encoding)
            except UnicodeEncodeError as exc:
                raise ToolFailure(
                    f"{name} is not UTF-8 and new_text has characters its encoding cannot "
                    "hold. Rewrite the file with write (it will be saved as UTF-8).",
                    ERROR_UNSUPPORTED,
                ) from exc

            await store_file(ctx, target, data)
            ctx.edit_failures.reset(name)

            plural = "" if count == 1 else "s"
            diff = _diff_snippet(name, text, updated, ctx.limits.diff_max_lines)
            return ToolResult.ok(
                f"Edited {name} ({count} replacement{plural})." + (f"\n{diff}" if diff else ""),
                path=name,
                replacements=count,
            )

    @staticmethod
    def _failed(ctx: ToolContext, name: str, message: str, kind: str) -> ToolResult:
        failures = ctx.edit_failures.record(name)
        if failures >= ctx.limits.edit_failures_before_hint:
            message += (
                f"\n\nThis is failed edit number {failures} in a row on {name}. Read the "
                "file again and copy old_text from it, or replace the whole file with write."
            )
        return ToolResult.error(message, error_kind=kind, path=name, consecutive_failures=failures)


# --- line endings -------------------------------------------------------------------


def _uses_crlf(text: str) -> bool:
    crlf = text.count("\r\n")
    return crlf > 0 and crlf * 2 >= text.count("\n")


def _with_eol(text: str, crlf: bool) -> str:
    unix = text.replace("\r\n", "\n")
    return unix.replace("\n", "\r\n") if crlf else unix


# --- error messages -----------------------------------------------------------------


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _multiple_matches_message(name: str, needle: str, text: str, count: int) -> str:
    numbers: list[str] = []
    index = text.find(needle)
    while index != -1 and len(numbers) < _MAX_LISTED_MATCHES:
        numbers.append(str(_line_of(text, index)))
        index = text.find(needle, index + len(needle))
    listed = ", ".join(numbers) + (", ..." if count > len(numbers) else "")
    return (
        f"old_text occurs {count} times in {name} (starting at lines {listed}). Add "
        "neighbouring lines to old_text so it matches one place only, or set "
        "replace_all=true to change all of them."
    )


def _numbered(lines: list[str], first: int, count: int) -> str:
    shown = lines[first : first + min(count, _MAX_SHOWN_LINES)]
    rows = [f"{first + offset + 1}\t{line[:_MAX_SHOWN_CHARS]}" for offset, line in enumerate(shown)]
    if count > len(shown):
        rows.append(f"... ({count - len(shown)} more lines)")
    return "\n".join(rows)


def _no_match_message(name: str, old_text: str, text: str) -> str:
    file_lines = split_lines(text)
    old_lines = split_lines(old_text)
    message = f"old_text was not found in {name}; nothing was changed."
    if not file_lines:
        return f"{message} The file is empty; use write to give it content."
    if old_lines and all(_NUMBERED_LINE.match(line) for line in old_lines if line.strip()):
        message += (
            " old_text seems to include the line-number prefixes shown by read "
            "(`12<tab>`); remove them."
        )

    wanted = [line.strip() for line in old_lines]
    while wanted and not wanted[0]:
        wanted.pop(0)
    while wanted and not wanted[-1]:
        wanted.pop()
    if not wanted:
        return f"{message} old_text is only whitespace; include some of the surrounding code."

    start = _find_ignoring_whitespace(wanted, file_lines)
    if start is not None:
        reason = _whitespace_difference(old_lines, file_lines[start : start + len(wanted)])
        return (
            f"{message} It does match lines {start + 1}-{start + len(wanted)} when "
            f"leading/trailing whitespace is ignored: {reason}. The file has exactly:\n"
            f"{_numbered(file_lines, start, len(wanted))}"
        )

    candidates = _similar_lines(wanted[0], file_lines)
    if not candidates:
        return (
            f"{message} No similar line was found either: the file may have changed, or "
            "this may be the wrong file. Read it again before retrying."
        )
    blocks = [_numbered(file_lines, index, min(len(wanted), 3)) for index in candidates]
    return (
        f"{message} Closest lines in the file (line number, tab, text):\n"
        + "\n--\n".join(blocks)
        + "\nCopy old_text exactly from the file (without the line numbers)."
    )


def _find_ignoring_whitespace(wanted: list[str], file_lines: list[str]) -> int | None:
    """Return the first line index where ``wanted`` matches with lines stripped."""
    have = [line.strip() for line in file_lines]
    first = wanted[0]
    for index in range(len(have) - len(wanted) + 1):
        if have[index] == first and have[index : index + len(wanted)] == wanted:
            return index
    return None


def _indent(line: str) -> str:
    return line[: len(line) - len(line.lstrip())]


def _whitespace_difference(old_lines: list[str], file_lines: list[str]) -> str:
    given = [line for line in old_lines if line.strip()]
    actual = [line for line in file_lines if line.strip()]
    for old, real in zip(given, actual, strict=False):
        old_indent, real_indent = _indent(old), _indent(real)
        if old_indent != real_indent:
            if ("\t" in old_indent) != ("\t" in real_indent):
                kind = "tabs" if "\t" in real_indent else "spaces"
                return f"the file indents with {kind}, old_text does not"
            return (
                f"the indentation differs (file: {len(real_indent)} characters, "
                f"old_text: {len(old_indent)})"
            )
        if old.rstrip() != old or real.rstrip() != real:
            return "trailing whitespace differs"
    return "blank lines or line breaks differ"


def _similar_lines(anchor: str, file_lines: list[str]) -> list[int]:
    """Return up to three line indexes most similar to ``anchor``, best first."""
    if len(file_lines) > _MAX_FUZZY_LINES:
        return []
    matcher = difflib.SequenceMatcher(autojunk=False)
    matcher.set_seq2(anchor)
    scored: list[tuple[float, int]] = []
    for index, line in enumerate(file_lines):
        stripped = line.strip()
        if not stripped:
            continue
        matcher.set_seq1(stripped)
        if matcher.real_quick_ratio() < _SIMILARITY or matcher.quick_ratio() < _SIMILARITY:
            continue
        ratio = matcher.ratio()
        if ratio >= _SIMILARITY:
            scored.append((ratio, index))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [index for _, index in scored[:_MAX_CANDIDATES]]


# --- diff ---------------------------------------------------------------------------


def _diff_snippet(name: str, before: str, after: str, max_lines: int) -> str:
    """Return a unified diff of the changed region, at most ``max_lines`` long."""
    old, new = split_lines(before), split_lines(after)
    prefix = 0
    while prefix < min(len(old), len(new)) and old[prefix] == new[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(old), len(new)) - prefix and old[-1 - suffix] == new[-1 - suffix]:
        suffix += 1
    # Diff only the changed region plus context, then shift the hunk line numbers.
    start = max(0, prefix - _DIFF_CONTEXT)
    old_part = old[start : len(old) - max(0, suffix - _DIFF_CONTEXT)]
    new_part = new[start : len(new) - max(0, suffix - _DIFF_CONTEXT)]
    if len(old_part) + len(new_part) > _MAX_DIFF_REGION_LINES:
        return f"(diff not shown: the change spans {len(old_part)} lines)"

    def shift(match: re.Match[str]) -> str:
        old_start, new_start = int(match[1]) + start, int(match[3]) + start
        return f"@@ -{old_start}{match[2]} +{new_start}{match[4]} @@"

    lines = [
        _HUNK_HEADER.sub(shift, line, count=1) if line.startswith("@@") else line
        for line in difflib.unified_diff(
            old_part, new_part, f"a/{name}", f"b/{name}", n=_DIFF_CONTEXT, lineterm=""
        )
    ]
    if len(lines) > max_lines:
        hidden = len(lines) - max_lines
        lines = [*lines[:max_lines], f"... ({hidden} more diff lines)"]
    return "\n".join(lines)
