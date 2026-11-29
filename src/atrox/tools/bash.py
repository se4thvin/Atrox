"""The ``bash`` tool: run a shell command in the sandbox."""

import math
from typing import Any, Final

from atrox.core.messages import ToolResult, ToolSpec
from atrox.tools.base import ERROR_COMMAND_FAILED, BaseTool, ToolContext, ToolFailure

__all__ = ["BashTool"]

# Where the backends keep a job's files, relative to the workspace root.
_JOBS_DIR: Final[str] = ".agent/jobs"
_MS_PER_S: Final[int] = 1000
# 128 + SIGPIPE: with `pipefail`, a command whose reader stopped early (`| head`).
_SIGPIPE_EXIT_CODE: Final[int] = 141

_SPEC: Final[ToolSpec] = ToolSpec(
    name="bash",
    description=(
        "Run a bash command in the sandbox. Returns stdout and stderr; when the exit "
        "code is not 0 the first line is `[exit N]` (`pipefail` is on: a pipeline "
        "fails if any command in it fails). "
        "Every call starts a new shell in the workspace root: `cd` and variables do not "
        "carry over, so chain steps with `&&` (e.g. `cd api && pytest -q`). "
        "Use read/edit/write/grep/glob for files instead of cat/sed/echo/grep/find. "
        "Keep output short (`pip install -q`, `| tail -n 20`). "
        "For servers and anything slower than the timeout, set run_in_background."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command line to run."},
            "timeout_s": {
                "type": "integer",
                "description": "Seconds before the command is killed. Default 120, max 600.",
            },
            "run_in_background": {
                "type": "boolean",
                "description": (
                    "Start the command as a background job and return its job id at "
                    "once. Its output goes to .agent/jobs/<id>/output."
                ),
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


class BashTool(BaseTool):
    """Runs one shell command through the backend and returns its raw output.

    The output is not shortened here; the engine passes it through the tier-0 output
    pipeline. A non-zero exit code is not an error (``grep``, ``diff`` and test
    runners exit 1 in normal use): the result starts with ``[exit N]`` and carries
    ``exit_code`` in its metadata. Only a timeout (and a failing sandbox) makes the
    result an error.

    The backends run a command string with ``bash -o pipefail -c``, so the exit code
    of a pipeline is that of its last failing command: ``pytest | tail`` reports a
    failing ``pytest``. This also holds for background jobs (their ``exit_code``
    file) and does not change how a timeout is reported. The one side effect is
    ``producer | head``: a producer that is cut off exits with 141 (SIGPIPE), and
    the result says that this is usually harmless. ``pipefail`` is an option of the
    one shell that runs the command; scripts the command starts are not affected.

    A background job is reported to ``ToolContext.jobs`` (if any) as soon as it has
    started; a goal's work session records it there as the goal's own job.

    The paths a command touches are
    unknown (``touches_paths`` is empty), and a shell can reach the network, so the
    tool is marked outward-facing.
    """

    def __init__(self) -> None:
        """Create the tool."""
        super().__init__(_SPEC, read_only=False, is_outward_facing=True)

    async def _run(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command: str = args["command"]
        if not command.strip():
            raise ToolFailure("command is empty")
        if "\x00" in command:
            raise ToolFailure("command contains a NUL byte")
        if args.get("run_in_background", False):
            return await self._start_job(command, ctx)

        limits = ctx.limits
        requested = float(args.get("timeout_s", limits.bash_default_timeout_s))
        if not math.isfinite(requested) or requested <= 0:
            raise ToolFailure("timeout_s must be a positive number of seconds")
        timeout_s = min(requested, limits.bash_max_timeout_s)

        result = await ctx.backend.run(command, timeout_s=timeout_s)

        parts: list[str] = []
        if result.exit_code != 0 and not result.timed_out:
            parts.append(f"[exit {result.exit_code}]")
            if result.exit_code == _SIGPIPE_EXIT_CODE:
                parts.append(
                    "[141 = a command in a pipeline was stopped because the next one "
                    "(e.g. `head`) stopped reading; usually not a failure]"
                )
        body = len(parts)
        if result.stdout:
            parts.append(result.stdout_text.removesuffix("\n"))
        if result.stderr:
            parts.append("[stderr]\n" + result.stderr_text.removesuffix("\n"))
        if len(parts) == body:
            parts.append("[no output]")
        if result.truncated:
            parts.append("[output exceeded the sandbox capture limit and was cut]")
        if result.timed_out:
            parts.append(
                f"[timed out after {timeout_s:g} s and was killed. For long-running "
                "commands use run_in_background=true.]"
            )
        metadata: dict[str, Any] = {
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "truncated": result.truncated,
            "timeout_s": timeout_s,
            "duration_ms": round(result.duration_s * _MS_PER_S),
        }
        if not result.timed_out:
            return ToolResult.ok("\n".join(parts), **metadata)
        return ToolResult.error("\n".join(parts), error_kind=ERROR_COMMAND_FAILED, **metadata)

    @staticmethod
    async def _start_job(command: str, ctx: ToolContext) -> ToolResult:
        job_id = await ctx.backend.start_job(command)
        job_dir = f"{_JOBS_DIR}/{job_id}"
        lines = [
            f"Started background job {job_id}.",
            f"Output so far: read {job_dir}/output",
            f"Finished when {job_dir}/exit_code exists (it holds the exit code).",
        ]
        if ctx.jobs is not None:
            note = await ctx.jobs.started(job_id, command)
            if note:
                lines.append(note)
        return ToolResult.ok(
            "\n".join(lines),
            job_id=str(job_id),
            output_path=f"{job_dir}/output",
        )
