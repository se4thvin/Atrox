"""Running ripgrep in the sandbox, shared by ``grep`` and ``glob``.

The sandbox image ships ``rg``. A host backend needs ripgrep on ``PATH``; without
it both tools fail with one clear error.
"""

from pathlib import PurePosixPath
from typing import Final

from atrox.core.errors import SandboxError
from atrox.sandbox.backend import ExecResult
from atrox.tools.base import ERROR_SANDBOX, ToolContext, ToolFailure

__all__ = ["RG_NO_MATCH", "excluded_dir_globs", "run_ripgrep"]

# Directories the search tools never descend into unless the search starts inside
# them: git internals, and the harness's own logs, job output and state.
_EXCLUDED_DIRS: Final[tuple[str, ...]] = (".git", ".agent")
RG_NO_MATCH: Final[int] = 1
"""ripgrep's exit code when nothing matched (not an error)."""
_RG_MISSING: Final[frozenset[int]] = frozenset({126, 127})


def excluded_dir_globs(search_root: str) -> list[str]:
    """Return ``--glob`` arguments that keep ripgrep out of the excluded directories.

    A directory is not excluded when the search starts inside it (``search_root`` is
    relative to the workspace root).
    """
    parts = PurePosixPath(search_root).parts
    args: list[str] = []
    for name in _EXCLUDED_DIRS:
        if name not in parts:
            args += ["--glob", f"!{name}/"]
    return args


async def run_ripgrep(ctx: ToolContext, args: list[str], *, cwd: str | None = None) -> ExecResult:
    """Run ``rg`` with ``args`` in the sandbox.

    Raises:
        ToolFailure: If ripgrep is not installed in the sandbox.
        SandboxError: If the sandbox failed for another reason.
    """
    missing = ToolFailure(
        "Sandbox error: ripgrep (rg) is not installed in the sandbox.", ERROR_SANDBOX
    )
    try:
        result = await ctx.backend.run(
            ["rg", "--no-config", "--color", "never", *args],
            cwd=cwd,
            timeout_s=ctx.limits.helper_timeout_s,
        )
    except SandboxError as exc:
        # The host backend cannot start a program that does not exist.
        if "cannot start 'rg'" in str(exc):
            raise missing from exc
        raise
    if result.exit_code in _RG_MISSING:
        raise missing
    return result
