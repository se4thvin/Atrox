"""Running a goal's pristine ``verify.sh`` and turning what it did into a verdict.

The script that runs is always the *approved* copy from the host
(``GoalStore.pristine``), never the workspace file. Where it runs is the
:class:`~atrox.goals.ports.VerifierHost`'s business:

* ``atrox.app.goalctl.IsolatedVerifier`` (the Docker sandbox): the agent's container
  is stopped first, and the script runs in a fresh one-off container from the same
  image, without the agent's ``~/.local`` volume, with a clean environment, no
  network by default and a timeout (``atrox.sandbox.isolated``);
* :class:`BackendVerifier` (the host backend, and tests): the script is piped into a
  fresh directory with a random name outside the workspace
  (``/tmp/atrox-goal-<token>``, ``mkdir`` without ``-p``) and run as
  ``/usr/bin/env -i PATH=<image dirs> ... /bin/bash <dir>/verify.sh`` in the given
  sandbox. This is weaker: background processes of the agent in that sandbox are
  not stopped, and on the host backend there is no isolation at all.

Exit status 0 within the timeout is a pass. The tail of the output (the full output
is kept by the supervisor) goes into the next session's prompt when it fails. A
verifier that could not be *started* although the sandbox runs commands counts as
a failed run, as in the eval runner; only a sandbox that runs nothing at all is an
infrastructure error (``VerifierResult.error``).
"""

import contextlib
import secrets
from collections.abc import Mapping
from typing import Final

from atrox.core import AtroxError, Clock
from atrox.events import format_ts
from atrox.goals.ports import SandboxOpener, VerifyRequest
from atrox.goals.record import VerifierResult, VerifierRun
from atrox.sandbox import ExecBackend, ExecResult

__all__ = [
    "CLEAN_ENV",
    "OUTPUT_TAIL_CHARS",
    "VERIFY_DIR_PREFIX",
    "BackendVerifier",
    "VerifierRun",
    "clean_command",
    "from_exec",
    "infrastructure_failure",
    "run_verifier",
    "verdict",
]

VERIFY_DIR_PREFIX: Final[str] = "/tmp/atrox-goal-"
OUTPUT_TAIL_CHARS: Final[int] = 4000
CLEAN_ENV: Final[tuple[str, ...]] = (
    "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "LANG=C.UTF-8",
    "PYTHONNOUSERSITE=1",
    "PYTHONDONTWRITEBYTECODE=1",
)
"""The environment of a verifier run in a given sandbox (``HOME`` is added fresh)."""
_INSTALL_TIMEOUT_S: Final[float] = 60.0
_PROBE_TIMEOUT_S: Final[float] = 30.0
_CLEANUP_TIMEOUT_S: Final[float] = 30.0


def clean_command(directory: str, env: Mapping[str, str] | None = None) -> str:
    """The command line that runs ``<directory>/verify.sh`` with a clean environment.

    Python bytecode is kept under ``<directory>/pycache`` (``PYTHONPYCACHEPREFIX``),
    so none is read from a ``__pycache__`` of the workspace.
    """
    extra = [f"{key}={value}" for key, value in sorted((env or {}).items()) if "'" not in value]
    own = (f"HOME={directory}/home", f"PYTHONPYCACHEPREFIX={directory}/pycache")
    assignments = " ".join(f"'{item}'" for item in (*CLEAN_ENV, *own, *extra))
    return (
        f"mkdir -m 700 {directory}/home && "
        f"exec /usr/bin/env -i {assignments} /bin/bash {directory}/verify.sh"
    )


def verdict(  # noqa: PLR0913 - the parts of one verdict
    exit_code: int | None,
    output: str,
    *,
    duration_ms: int,
    clock: Clock,
    sha256: str,
    timed_out: bool = False,
    error: str | None = None,
) -> VerifierRun:
    """Build the result of a run (the output tail, the pass rule, the timestamp)."""
    result = VerifierResult(
        passed=exit_code == 0 and not timed_out and error is None,
        exit_code=exit_code,
        output=output[-OUTPUT_TAIL_CHARS:],
        duration_ms=max(0, duration_ms),
        timed_out=timed_out,
        error=error,
        at=format_ts(clock.now()),
        sha256=sha256,
    )
    return VerifierRun(result, output)


def from_exec(result: ExecResult, *, timeout_s: float, clock: Clock, sha256: str) -> VerifierRun:
    """Turn the result of the script's command into a verdict."""
    output = result.stdout_text + result.stderr_text
    if result.timed_out:
        output += f"\n[verify.sh did not finish within {timeout_s:g}s and was stopped]"
    return verdict(
        result.exit_code,
        output,
        duration_ms=round(result.duration_s * 1000),
        clock=clock,
        sha256=sha256,
        timed_out=result.timed_out,
    )


def infrastructure_failure(error: str, *, clock: Clock, sha256: str) -> VerifierRun:
    """A run that could not happen at all (not a verdict on the work)."""
    return verdict(None, "", duration_ms=0, clock=clock, sha256=sha256, error=error)


async def run_verifier(  # noqa: PLR0913 - the parts of one run
    backend: ExecBackend,
    script: bytes,
    *,
    timeout_s: float,
    clock: Clock,
    sha256: str,
    env: Mapping[str, str] | None = None,
) -> VerifierRun:
    """Install ``script`` outside the workspace of ``backend`` and run it cleanly.

    Returns:
        The result; never raises for a failure of the script or the sandbox.
    """
    begun = clock.monotonic()
    directory = f"{VERIFY_DIR_PREFIX}{secrets.token_hex(8)}"

    def elapsed() -> int:
        return round((clock.monotonic() - begun) * 1000)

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
                return verdict(
                    None,
                    f"the verifier could not be installed although the sandbox works: {detail}",
                    duration_ms=elapsed(),
                    clock=clock,
                    sha256=sha256,
                )
            return infrastructure_failure(
                f"the sandbox runs no commands any more: {detail}", clock=clock, sha256=sha256
            )
        result = await backend.run(clean_command(directory, env), timeout_s=timeout_s)
    except (AtroxError, OSError) as exc:
        return infrastructure_failure(
            f"the verifier could not run: {type(exc).__name__}: {exc}", clock=clock, sha256=sha256
        )
    # Left in /tmp if this fails: harmless, and the next run uses a new name.
    with contextlib.suppress(AtroxError, OSError):
        await backend.run(f"rm -rf {directory}", timeout_s=_CLEANUP_TIMEOUT_S)
    return from_exec(result, timeout_s=timeout_s, clock=clock, sha256=sha256)


class BackendVerifier:
    """A :class:`~atrox.goals.ports.VerifierHost` that runs in a given sandbox.

    For the host backend (no isolation is possible there) and for tests.
    """

    def __init__(self, opener: SandboxOpener, clock: Clock) -> None:
        """Run verifiers in the sandboxes ``opener`` gives."""
        self._opener: Final[SandboxOpener] = opener
        self._clock: Final[Clock] = clock

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        """Run the request's script in the sandbox."""
        try:
            async with self._opener.open() as backend:
                return await run_verifier(
                    backend,
                    request.script,
                    timeout_s=request.timeout_s,
                    clock=self._clock,
                    sha256=request.sha256,
                    env={"ATROX_GOAL_ID": request.goal_id},
                )
        except (AtroxError, OSError) as exc:
            return infrastructure_failure(
                f"the sandbox could not be started: {exc}", clock=self._clock, sha256=request.sha256
            )
