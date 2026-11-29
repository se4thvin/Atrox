"""The ``read`` tool: a text file as numbered lines, one page at a time."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.providers import estimate_output_tokens
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._files import load_text_file
from atrox.tools._jobs import job_exit_note
from atrox.tools._paths import relative_or_none, resolve_path
from atrox.tools._text import split_lines
from atrox.tools.base import BaseTool, ToolContext, ToolFailure

__all__ = ["ReadTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="read",
    description=(
        "Read a text file. Each line is returned as `<line number><tab><text>`; the "
        "number and tab are not part of the file. Returns one page per call, sized to "
        "fit the output limit; if the file continues, the last line gives the `offset` "
        "to continue with. Images and binary files cannot be read."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path, relative to the workspace root.",
            },
            "offset": {
                "type": "integer",
                "description": "Line number to start at. Default 1.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of lines to return. Default 2000.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
)


class ReadTool(BaseTool):
    """Returns a page of a text file with ``cat -n`` style line numbers.

    A page is sized to pass the tier-0 output pipeline whole: it ends at the
    requested ``limit`` or, earlier, at the last line with which the numbered page
    is still within ``limits.read_page_tokens`` (counted with
    ``providers.estimate_output_tokens``, the pipeline's own estimate). A page that
    does not reach the end of the file ends with a line that gives the next
    ``offset``, so the model pages on instead of receiving a page with its middle
    cut out. Lines longer than ``limits.read_max_line_chars`` are cut with a marker;
    a line that alone is larger than a page is cut further, and the page is then
    ``size_limited`` too. A background job's ``exit_code`` file that holds 141
    gets the same explanation line as a ``bash`` result with that code.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=True)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the file that would be read."""
        path = relative_or_none(args.get("path"), workspace_root)
        return [] if path is None else [path]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        limits = ctx.limits
        # Models count from 0 or 1; both mean "from the top".
        offset = max(1, int(args.get("offset", 1)))
        limit = int(args.get("limit", limits.read_default_lines))
        if limit < 1:
            raise ToolFailure("limit must be at least 1")

        target = await resolve_path(ctx, args["path"])
        content = (await load_text_file(ctx, target)).text
        lines = split_lines(content)
        total = len(lines)
        metadata: dict[str, Any] = {"path": target.display, "total_lines": total}
        if total == 0:
            return ToolResult.ok(f"[{target.display} is empty]", **metadata)
        if offset > total:
            raise ToolFailure(
                f"offset {offset} is past the end of {target.display} ({total} lines)."
            )

        last = min(total, offset - 1 + limit)
        budget = limits.read_page_tokens
        # Room for the closing line, at its longest, on every page that needs one.
        closing = estimate_output_tokens(_closing(total, total, total, by_size=True)) + 1
        page: list[str] = []
        used = 0
        end = offset - 1
        cut = False
        for number in range(offset, last + 1):
            room = budget - used - (closing if number < total else 0)
            line = lines[number - 1]
            keep = min(len(line), limits.read_max_line_chars)
            text = _numbered(number, line, keep)
            # The estimate of a text is at most the sum over its lines plus one per
            # newline, so adding line by line never under-counts the page.
            cost = estimate_output_tokens(text) + 1
            if cost > room:
                if page:
                    break
                fitted, cost = _fitted(number, line, keep, room)
                cut, text = fitted != text, fitted
            page.append(text)
            used += cost
            end = number
        by_size = end < last
        if end < total:
            page.append(_closing(offset, end, total, by_size=by_size))
        note = job_exit_note(target.display, content)
        if note is not None:
            page.append(note)
        return ToolResult.ok(
            "\n".join(page),
            **metadata,
            start_line=offset,
            end_line=end,
            complete=end >= total,
            # Also when the page ends where it should but a line on it was cut
            # to fit (a single long line, or the last one requested).
            size_limited=by_size or cut,
        )


def _numbered(number: int, line: str, keep: int) -> str:
    """Return ``line`` as a page line, cut to ``keep`` characters if it is longer."""
    if len(line) > keep:
        line = f"{line[:keep]}... [line cut, {len(line)} chars in total]"
    return f"{number}\t{line}"


def _fitted(number: int, line: str, keep: int, room: int) -> tuple[str, int]:
    """Cut ``line`` to fewer than ``keep`` characters, until it costs at most ``room``.

    Returns:
        The page line and its cost. With no room at all the line is cut to its
        marker, which may cost more than ``room``: a page always shows its line.
    """
    while True:
        text = _numbered(number, line, keep)
        cost = estimate_output_tokens(text) + 1
        if cost <= room or keep == 0:
            return text, cost
        # In proportion to the overshoot, and by at least one character.
        keep = min(keep - 1, keep * max(room, 0) // cost)


def _closing(start: int, end: int, total: int, *, by_size: bool) -> str:
    """Return the last line of a page that does not reach the end of the file."""
    why = ", page ended early to fit the output limit" if by_size else ""
    return f"[lines {start}-{end} of {total}{why}; continue with offset={end + 1}]"
