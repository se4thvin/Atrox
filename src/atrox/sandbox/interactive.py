"""An interactive shell in the sandbox container, for ``atrox sandbox shell``.

The harness itself never needs a terminal in the container: its commands go
through :class:`~atrox.sandbox.docker.DockerBackend`, which captures their output.
This module is for a person who wants to look around. It is here, and not in the
command line package, because host processes are started in this layer only
(``docs/ARCHITECTURE.md`` section 2, rule 6).

The shell runs as the same non-root user and in the same working directory as the
agent's commands, so what a person sees is what the agent sees.
"""

import asyncio
from collections.abc import Sequence

from atrox.core.config import SandboxConfig
from atrox.core.errors import SandboxError
from atrox.sandbox.backend import WORKSPACE_ROOT
from atrox.sandbox.compose import container_name_for

__all__ = ["run_attached", "shell_argv"]


def shell_argv(
    config: SandboxConfig,
    *,
    command: Sequence[str] = ("bash", "-l"),
    user: str = "atrox",
    tty: bool = True,
    docker: str = "docker",
) -> list[str]:
    """Return the ``docker exec`` invocation that opens a shell in the sandbox.

    Args:
        config: The sandbox settings; they name the container.
        command: What to run in the container.
        user: The user to run it as (the agent's user by default).
        tty: Whether to ask for a terminal. Turn it off when the standard input is
            not one (a pipe), or docker refuses to start.
        docker: The docker executable.
    """
    argv = [docker, "exec", "--interactive"]
    if tty:
        argv.append("--tty")
    argv += ["--user", user, "--workdir", str(WORKSPACE_ROOT), container_name_for(config)]
    return [*argv, *command]


async def run_attached(argv: Sequence[str]) -> int:
    """Run ``argv`` connected to this process's terminal and return its exit code.

    Standard input, output and error are inherited, so the program talks to the
    user directly. If the caller is cancelled, the program is killed.

    Raises:
        SandboxError: If the program cannot be started.
    """
    try:
        process = await asyncio.create_subprocess_exec(*argv)
    except (OSError, ValueError) as exc:
        raise SandboxError(f"cannot start {argv[0]!r}: {exc}") from exc
    try:
        return await process.wait()
    finally:
        if process.returncode is None:
            process.kill()
            # Reap it, so no zombie and no "process still running" warning is left.
            await asyncio.shield(process.wait())
