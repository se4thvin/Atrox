"""Running ``git`` against the shadow repository, through an injected process runner.

The safety layer never spawns a process itself (``docs/ARCHITECTURE.md`` rule 2.6:
subprocesses only in ``atrox.sandbox``). It receives a
:class:`atrox.sandbox.process.ProcessRunner` through its constructor and hands it
argument vectors; the runner owns spawning, the deadline and killing the process
tree on timeout or cancellation.

Every call here:

* names the repository and the work tree explicitly (``GIT_DIR``, ``GIT_WORK_TREE``,
  ``GIT_INDEX_FILE``), so git never discovers, reads or writes the user's own
  ``.git``;
* drops every inherited ``GIT_*`` variable and ignores the system and user git
  configuration, so the result does not depend on the machine's git setup (hooks,
  filters, signing, ``autocrlf``, global ignore files);
* has a timeout.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Final

from atrox.safety.errors import SnapshotError
from atrox.sandbox.process import ProcessResult, ProcessRunner

__all__ = ["Git", "decode_path", "encode_path", "stderr_text"]

_STDERR_TAIL: Final[int] = 2000
DEFAULT_MAX_OUTPUT: Final[int] = 512 * 1024 * 1024
"""Cap on captured git output: far above any listing a real workspace produces."""


def decode_path(raw: bytes) -> str:
    """Decode a path printed by git; bytes that are not UTF-8 survive a round trip."""
    return raw.decode("utf-8", "surrogateescape")


def encode_path(path: str) -> bytes:
    """Encode a path for git's standard input (inverse of :func:`decode_path`)."""
    return path.encode("utf-8", "surrogateescape")


class Git:
    """Runs git commands on one shadow repository and one work tree."""

    def __init__(  # noqa: PLR0913 - plain wiring, all keyword-only
        self,
        runner: ProcessRunner,
        *,
        executable: str,
        git_dir: Path,
        work_tree: Path,
        empty_config: Path,
        base_env: Mapping[str, str],
        timeout_s: float,
    ) -> None:
        """Bind a runner to a repository.

        Args:
            runner: Spawns the processes.
            executable: The git program (name on ``PATH`` or a full path).
            git_dir: The shadow repository; outside the work tree.
            work_tree: The workspace on the host.
            empty_config: An empty file used in place of the user's git configuration.
            base_env: The environment to derive git's from (``PATH`` and friends).
            timeout_s: Default deadline of one call.
        """
        self._runner: Final[ProcessRunner] = runner
        self._executable: Final[str] = executable
        self._work_tree: Final[Path] = work_tree
        self._timeout_s: Final[float] = timeout_s
        env = {key: value for key, value in base_env.items() if not key.upper().startswith("GIT_")}
        env.update(
            {
                "GIT_DIR": str(git_dir),
                "GIT_WORK_TREE": str(work_tree),
                "GIT_INDEX_FILE": str(git_dir / "index"),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": str(empty_config),
                "GIT_ATTR_NOSYSTEM": "1",
                "GIT_TERMINAL_PROMPT": "0",
                "GIT_LITERAL_PATHSPECS": "1",
                "GIT_AUTHOR_NAME": "atrox",
                "GIT_AUTHOR_EMAIL": "atrox@localhost",
                "GIT_COMMITTER_NAME": "atrox",
                "GIT_COMMITTER_EMAIL": "atrox@localhost",
                "LC_ALL": "C",
            }
        )
        self._env: Final[dict[str, str]] = env

    async def run(  # noqa: PLR0913 - one call describes one git command
        self,
        *args: str,
        stdin: bytes | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        check: bool = True,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT,
        allow_truncated: bool = False,
    ) -> ProcessResult:
        """Run ``git <args>`` and return its result.

        Args:
            args: The git command and its arguments.
            stdin: Bytes for standard input.
            env: Extra environment variables for this call.
            timeout_s: Deadline; defaults to the store's git timeout.
            check: Raise if git exits with a non-zero status.
            max_output_bytes: Cap on the captured output.
            allow_truncated: Accept output that was cut at the cap (used for diffs).

        Raises:
            SnapshotError: If git cannot be started, times out, fails (with
                ``check``) or prints more than the cap (without ``allow_truncated``).
        """
        deadline = self._timeout_s if timeout_s is None else timeout_s
        result = await self._runner.run(
            [self._executable, *args],
            timeout_s=deadline,
            # Never let git read the harness's own standard input.
            stdin=stdin if stdin is not None else b"",
            env={**self._env, **env} if env is not None else self._env,
            cwd=str(self._work_tree),
            max_output_bytes=max_output_bytes,
        )
        if result.timed_out:
            raise SnapshotError(f"git {args[0]} timed out after {deadline:g} s")
        if check and result.exit_code != 0:
            raise SnapshotError(
                f"git {args[0]} failed with status {result.exit_code}: {stderr_text(result)}"
            )
        if result.truncated and not allow_truncated:
            raise SnapshotError(f"git {args[0]} printed more than {max_output_bytes} bytes")
        return result


def stderr_text(result: ProcessResult) -> str:
    """Return the end of a result's standard error as text."""
    return result.stderr.decode("utf-8", "replace").strip()[-_STDERR_TAIL:]
