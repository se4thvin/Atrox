"""The ``grep`` tool: search file contents with ripgrep inside the sandbox."""

from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.tools._paths import relative_or_none, resolve_path
from atrox.tools._ripgrep import RG_NO_MATCH, excluded_dir_globs, run_ripgrep
from atrox.tools.base import (
    ERROR_COMMAND_FAILED,
    ERROR_NOT_FOUND,
    BaseTool,
    ToolContext,
    ToolFailure,
)

__all__ = ["GrepTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="grep",
    description=(
        "Search file contents with a regular expression (ripgrep syntax; escape "
        "literal `.`, `(`, `{` with a backslash). Searches a directory recursively or "
        "one file. Skips .git, .agent and files ignored by .gitignore."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regular expression to search for."},
            "path": {
                "type": "string",
                "description": "File or directory to search. Default: the workspace root.",
            },
            "glob": {
                "type": "string",
                "description": "Only search files matching this glob, e.g. `*.py`.",
            },
            "ignore_case": {
                "type": "boolean",
                "description": "Match case-insensitively. Default false.",
            },
            "output_mode": {
                "type": "string",
                "enum": ["files", "content", "count"],
                "description": (
                    "`files` (default): paths of files with a match. `content`: matching "
                    "lines as `path:line:text`. `count`: matching lines per file."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of result lines. Default 100.",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
)

_MODE_FLAGS: Final[dict[str, str]] = {
    "files": "--files-with-matches",
    "content": "--line-number",
    "count": "--count",
}


class GrepTool(BaseTool):
    """Searches with ``rg`` and returns paths, matching lines or counts.

    Hidden files are searched; ``.git`` and ``.agent`` are not, and ``.gitignore``
    is respected whether or not the workspace is a git repository. Results are
    sorted by path and capped at ``limit`` lines, with a footer saying how many
    were left out.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=True)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the file or directory that would be searched."""
        path = relative_or_none(args.get("path", "."), workspace_root)
        return [] if path is None else [path]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern: str = args["pattern"]
        if not pattern:
            raise ToolFailure("pattern is empty")
        mode: str = args.get("output_mode", "files")
        limits = ctx.limits
        limit = int(args.get("limit", limits.grep_default_limit))
        if limit < 1:
            raise ToolFailure("limit must be at least 1")
        limit = min(limit, limits.grep_max_limit)

        target = await resolve_path(ctx, args.get("path", "."))
        if target.kind == "missing":
            raise ToolFailure(f"No such file or directory: {target.display}", ERROR_NOT_FOUND)
        if target.kind == "other":
            raise ToolFailure(
                f"{target.display} is not a regular file or directory.", ERROR_NOT_FOUND
            )
        where = target.relative(ctx.workspace_root)

        rg_args = [
            "--no-heading",
            "--with-filename",
            "--hidden",
            "--no-require-git",
            "--sort",
            "path",
            "--max-columns",
            str(limits.grep_max_columns),
            "--max-columns-preview",
            _MODE_FLAGS[mode],
        ]
        if args.get("ignore_case", False):
            rg_args.append("--ignore-case")
        if args.get("glob"):
            rg_args += ["--glob", args["glob"]]
        # After the user's glob: later globs win, so the exclusions cannot be undone.
        rg_args += excluded_dir_globs(where)
        rg_args += ["--regexp", pattern, "--", where]

        result = await run_ripgrep(ctx, rg_args)
        metadata: dict[str, Any] = {"exit_code": result.exit_code, "output_mode": mode}
        if result.timed_out:
            raise ToolFailure(
                "The search timed out. Search a smaller directory or add a glob.",
                ERROR_COMMAND_FAILED,
            )
        # Split at newlines only: str.splitlines would also cut a matching line at a
        # form feed or a Unicode line separator.
        lines = [line.removeprefix("./") for line in result.stdout_text.split("\n") if line]
        if not lines:
            if result.exit_code == RG_NO_MATCH or result.ok:
                return ToolResult.ok("No matches found.", **metadata, matches=0)
            detail = result.stderr_text.strip() or f"rg exit code {result.exit_code}"
            raise ToolFailure(f"grep failed: {detail}", ERROR_COMMAND_FAILED)

        shown = lines[:limit]
        if mode == "count":
            total = sum(_count_of(line) for line in lines)
            shown.append(f"[{total} matching lines in {len(lines)} files]")
        if len(lines) > limit:
            shown.append(
                f"[{len(lines) - limit} more result lines not shown; narrow the pattern "
                "or path, add a glob, or raise limit]"
            )
        return ToolResult.ok(
            "\n".join(shown), **metadata, matches=len(lines), truncated=len(lines) > limit
        )


def _count_of(line: str) -> int:
    _, _, count = line.rpartition(":")
    return int(count) if count.isdigit() else 0
