"""The ``write`` tool: create or replace a whole file."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._files import store_file
from atrox.tools._paths import relative_or_none, resolve_path
from atrox.tools._text import split_lines
from atrox.tools.base import BaseTool, ToolContext, ToolFailure

__all__ = ["WriteTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="write",
    description=(
        "Create a file, or replace an existing file completely. `content` is the whole "
        "file. Parent directories are created. For a small change to an existing file "
        "use edit instead."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path, relative to the workspace root.",
            },
            "content": {"type": "string", "description": "The complete file content."},
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
)


class WriteTool(BaseTool):
    """Writes ``content`` as UTF-8, atomically, creating parent directories."""

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=False)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the file that would be written."""
        path = relative_or_none(args.get("path"), workspace_root)
        return [] if path is None else [path]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        content: str = args["content"]
        target = await resolve_path(ctx, args["path"])
        if target.kind == "dir":
            raise ToolFailure(f"{target.display} is a directory; give a file path.")
        if target.kind == "other":
            raise ToolFailure(f"{target.display} exists and is not a regular file.")
        try:
            data = content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ToolFailure(f"content is not valid Unicode text: {exc.reason}") from exc

        await store_file(ctx, target, data)
        ctx.edit_failures.reset(target.display)

        created = target.kind == "missing"
        lines = len(split_lines(content))
        return ToolResult.ok(
            f"{'Created' if created else 'Overwrote'} {target.display}: "
            f"{lines} lines, {len(data)} bytes.",
            path=target.display,
            lines=lines,
            bytes=len(data),
            created=created,
        )
