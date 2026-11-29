"""The ``glob`` tool: find files by name pattern, newest first."""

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
    ERROR_OUTSIDE_WORKSPACE,
    BaseTool,
    ToolContext,
    ToolFailure,
)

__all__ = ["GlobTool"]

_SPEC: Final[ToolSpec] = ToolSpec(
    name="glob",
    description=(
        "Find files by name pattern; returns their paths, most recently modified "
        "first. `*.py` matches in every directory, `src/*.py` only directly in src, "
        "`src/**/*.py` anywhere below src. Lists files, not directories. Skips .git, "
        ".agent and files ignored by .gitignore."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Glob pattern, e.g. `**/test_*.py`."},
            "path": {
                "type": "string",
                "description": "Directory to search in. Default: the workspace root.",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
)


class GlobTool(BaseTool):
    """Lists files matching a glob with ``rg --files``, sorted by modification time.

    The pattern is matched relative to ``path``. ``.gitignore`` is respected (with
    or without a git repository), except that a pattern naming ignored files
    explicitly (``*.log``) lists them. At most ``limits.glob_limit`` paths
    are returned (relative to the workspace root), with a footer when there are more.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=True)

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return the directory that would be listed."""
        path = relative_or_none(args.get("path", "."), workspace_root)
        return [] if path is None else [path]

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern: str = args["pattern"].strip()
        directory: str = args.get("path", ".")
        if not pattern:
            raise ToolFailure("pattern is empty")
        if pattern.startswith("!"):
            raise ToolFailure(
                "pattern must not start with `!`; give a pattern for the files you want."
            )
        if pattern.startswith("/"):
            # An absolute pattern is accepted inside the workspace and matched from
            # its root; models write these out of habit.
            prefix = f"{ctx.workspace_root}/"
            if not pattern.startswith(prefix):
                raise ToolFailure(
                    f"{pattern!r} is outside the workspace. Use a pattern relative to "
                    f"the workspace root ({ctx.workspace_root}).",
                    ERROR_OUTSIDE_WORKSPACE,
                )
            pattern, directory = pattern[len(prefix) :], "."
        while pattern.startswith("./"):
            pattern = pattern[2:]

        target = await resolve_path(ctx, directory)
        if target.kind != "dir":
            raise ToolFailure(f"Not a directory: {target.display}", ERROR_NOT_FOUND)
        where = target.relative(ctx.workspace_root)

        result = await run_ripgrep(
            ctx,
            [
                "--files",
                "--null",
                "--hidden",
                "--no-require-git",
                "--sortr",
                "modified",
                "--glob",
                pattern,
                *excluded_dir_globs(where),
            ],
            cwd=str(target.real),
        )
        if result.timed_out:
            raise ToolFailure(
                "The search timed out. Search a smaller directory.", ERROR_COMMAND_FAILED
            )
        names = [name for name in result.stdout_text.split("\0") if name]
        if not names:
            if result.exit_code == RG_NO_MATCH or result.ok:
                return ToolResult.ok("No files found.", matches=0)
            detail = result.stderr_text.strip() or f"rg exit code {result.exit_code}"
            raise ToolFailure(f"glob failed: {detail}", ERROR_COMMAND_FAILED)

        limit = ctx.limits.glob_limit
        base = PurePosixPath(target.display)
        shown = [str(base / name.removeprefix("./")) for name in names[:limit]]
        if len(names) > limit:
            shown.append(
                f"[{len(names) - limit} more files not shown; use a more specific pattern]"
            )
        return ToolResult.ok("\n".join(shown), matches=len(names), truncated=len(names) > limit)
