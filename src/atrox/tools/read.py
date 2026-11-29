"""The ``read`` tool: a text file as numbered lines, one page at a time."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._files import load_text_file
from atrox.tools._paths import relative_or_none, resolve_path
from atrox.tools._text import split_lines
from atrox.tools.base import BaseTool, ToolContext, ToolFailure

__all__ = ["ReadTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="read",
    description=(
        "Read a text file. Each line is returned as `<line number><tab><text>`; the "
        "number and tab are not part of the file. Returns at most 2000 lines per call; "
        "for a longer file continue with `offset`. Images and binary files cannot be read."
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

    Lines longer than ``limits.read_max_line_chars`` are cut with a marker. The page
    itself is not shortened further; that is the output pipeline's job.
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
        lines = split_lines((await load_text_file(ctx, target)).text)
        total = len(lines)
        metadata: dict[str, Any] = {"path": target.display, "total_lines": total}
        if total == 0:
            return ToolResult.ok(f"[{target.display} is empty]", **metadata)
        if offset > total:
            raise ToolFailure(
                f"offset {offset} is past the end of {target.display} ({total} lines)."
            )

        end = min(total, offset - 1 + limit)
        cap = limits.read_max_line_chars
        page: list[str] = []
        for number in range(offset, end + 1):
            line = lines[number - 1]
            if len(line) > cap:
                line = f"{line[:cap]}... [line cut, {len(line)} chars in total]"
            page.append(f"{number}\t{line}")
        if end < total:
            page.append(f"[lines {offset}-{end} of {total}; continue with offset={end + 1}]")
        return ToolResult.ok(
            "\n".join(page), **metadata, start_line=offset, end_line=end, complete=end >= total
        )
