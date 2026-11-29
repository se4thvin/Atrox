"""Running the pristine ``verify.sh`` in the sandbox, the way the eval runner does.

The script that runs is the *approved* copy from the host (``GoalStore.pristine``),
never the workspace file. It is piped into a fresh directory with a random name
outside the workspace (``/tmp/atrox-goal-<token>``, created with ``mkdir`` without
``-p`` so a directory somebody prepared is refused) and run with ``bash`` from the
workspace root, with a timeout. Nothing the agent did in the workspace can replace,
pre-seed or skip it; it can only make it fail.

Exit status 0 within the timeout is a pass. The tail of the output (and the full
output, kept by the supervisor) goes into the next session's prompt when it fails.
A verifier that could not be *started* although the sandbox runs commands (the agent
filled ``/tmp``) counts as a failed run, like in the eval runner; only a sandbox that
runs nothing at all is an infrastructure error (``VerifierResult.error``).
"""

import contextlib
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from atrox.core import AtroxError, Clock
from atrox.events import format_ts
from atrox.goals.record import VerifierResult
from atrox.sandbox import ExecBackend

__all__ = ["OUTPUT_TAIL_CHARS", "VERIFY_DIR_PREFIX", "VerifierRun", "run_verifier"]

VERIFY_DIR_PREFIX: Final[str] = "/tmp/atrox-goal-"
OUTPUT_TAIL_CHARS: Final[int] = 4000
_INSTALL_TIMEOUT_S: Final[float] = 60.0
_PROBE_TIMEOUT_S: Final[float] = 30.0
_CLEANUP_TIMEOUT_S: Final[float] = 30.0


@dataclass(frozen=True, slots=True)
class VerifierRun:
    """A verifier result and the complete output it was cut from.

    Attributes:
        result: What goes into the state file and the events.
        full_output: Everything the script wrote, for the log file.
    """

    result: VerifierResult
    full_output: str


async def run_verifier(  # noqa: PLR0913 - the parts of one run
    backend: ExecBackend,
    script: bytes,
    *,
    timeout_s: float,
    clock: Clock,
    sha256: str,
    env: Mapping[str, str] | None = None,
) -> VerifierRun:
    """Install ``script`` outside the workspace and run it.

    Args:
        backend: The workspace's sandbox.
        script: The pristine ``verify.sh``.
        timeout_s: How long it may run.
        clock: Times the run.
        sha256: Hash of ``script``, recorded in the result.
        env: Extra environment variables for the script.

    Returns:
        The result; never raises for a failure of the script or the sandbox.
    """
    begun = clock.monotonic()
    directory = f"{VERIFY_DIR_PREFIX}{secrets.token_hex(8)}"

    def finish(
        exit_code: int | None, output: str, *, timed_out: bool = False, error: str | None = None
    ) -> VerifierRun:
        tail = output[-OUTPUT_TAIL_CHARS:]
        result = VerifierResult(
            passed=exit_code == 0 and not timed_out and error is None,
            exit_code=exit_code,
            output=tail,
            duration_ms=max(0, round((clock.monotonic() - begun) * 1000)),
            timed_out=timed_out,
            error=error,
            at=format_ts(clock.now()),
            sha256=sha256,
        )
        return VerifierRun(result, output)

    try:
        installed = await backend.run(
            f"mkdir -m 700 {directory} && cat > {directory}/verify.sh",
            stdin=script,
            timeout_s=_INSTALL_TIMEOUT_S,
        )
        if not installed.ok:
            detail = (installed.stderr_text or installed.stdout_text).strip()[-500:]
            probe = await backend.run("true", timeout_s=_PROBE_TIMEOUT_S)
            if probe.ok:
                return finish(
                    None,
                    f"the verifier could not be installed although the sandbox works: {detail}",
                    error=None,
                )
            return finish(None, "", error=f"the sandbox runs no commands any more: {detail}")
        result = await backend.run(f"bash {directory}/verify.sh", env=env, timeout_s=timeout_s)
    except (AtroxError, OSError) as exc:
        return finish(None, "", error=f"the verifier could not run: {type(exc).__name__}: {exc}")
    # Left in /tmp if this fails: harmless, and the next run uses a new name.
    with contextlib.suppress(AtroxError, OSError):
        await backend.run(f"rm -rf {directory}", timeout_s=_CLEANUP_TIMEOUT_S)
    output = result.stdout_text + result.stderr_text
    if result.timed_out:
        output += f"\n[verify.sh did not finish within {timeout_s:g}s and was stopped]"
    return finish(result.exit_code, output, timed_out=result.timed_out)
