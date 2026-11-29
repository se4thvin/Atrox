"""Docker checks and the operations behind ``atrox sandbox up|down|status|shell``.

Thin functions over ``atrox.sandbox``: they add the checks that turn "docker
inspect failed (exit 1): ..." into advice a person can act on. Every function takes
the :class:`~atrox.sandbox.ProcessRunner` to use, so tests script Docker's answers.
"""

from dataclasses import dataclass
from typing import Final

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import (
    AsyncioProcessRunner,
    ContainerInfo,
    ProcessRunner,
    compose_down,
    compose_status,
    compose_up,
    container_name_for,
)

__all__ = [
    "DOCKER_CHECK_TIMEOUT_S",
    "DockerInfo",
    "check_docker",
    "image_exists",
    "sandbox_down",
    "sandbox_status",
    "sandbox_up",
]

DOCKER_CHECK_TIMEOUT_S: Final[float] = 30.0
"""Limit for each short ``docker`` question asked here."""

_HOST_ADVICE: Final[str] = (
    "or run without the sandbox with `--sandbox host` (commands then run directly on "
    "this machine, with no isolation)"
)


@dataclass(frozen=True, slots=True)
class DockerInfo:
    """What a working Docker installation reported.

    Attributes:
        server_version: Version of the Docker daemon.
        compose_version: Version of the ``docker compose`` plugin.
    """

    server_version: str
    compose_version: str


async def check_docker(
    runner: ProcessRunner | None = None, *, docker: str = "docker"
) -> DockerInfo:
    """Make sure Docker can be used and return its versions.

    Raises:
        SandboxError: If the ``docker`` program is missing, its daemon does not
            answer, or the compose plugin is missing. The message says which and
            what to do about it.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    try:
        server = await runner.run(
            [docker, "version", "--format", "{{.Server.Version}}"],
            timeout_s=DOCKER_CHECK_TIMEOUT_S,
        )
    except SandboxError as exc:
        raise SandboxError(
            f"Docker is not installed or not on PATH ({exc}). Install Docker Desktop "
            f"(Windows, macOS) or Docker Engine (Linux), {_HOST_ADVICE}."
        ) from exc
    if server.exit_code != 0 or server.timed_out:
        detail = _last_line(server.stderr) or "no answer"
        raise SandboxError(
            f"Docker is installed but its daemon is not running ({detail}). Start Docker "
            f"Desktop, or `sudo systemctl start docker` on Linux, {_HOST_ADVICE}."
        )
    compose = await runner.run(
        [docker, "compose", "version", "--short"], timeout_s=DOCKER_CHECK_TIMEOUT_S
    )
    if compose.exit_code != 0 or compose.timed_out:
        raise SandboxError(
            "the `docker compose` plugin is missing; it ships with Docker Desktop, and on "
            "Linux it is the package `docker-compose-plugin`"
        )
    return DockerInfo(
        server_version=_last_line(server.stdout), compose_version=_last_line(compose.stdout)
    )


async def image_exists(
    config: SandboxConfig, runner: ProcessRunner | None = None, *, docker: str = "docker"
) -> bool:
    """Return whether the sandbox image (``sandbox.image``) has been built or pulled.

    Raises:
        SandboxError: If ``docker`` cannot be started.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    result = await runner.run(
        [docker, "image", "inspect", "--format", "{{.Id}}", config.image],
        timeout_s=DOCKER_CHECK_TIMEOUT_S,
    )
    return result.exit_code == 0 and not result.timed_out


async def sandbox_up(
    config: SandboxConfig,
    runner: ProcessRunner | None = None,
    *,
    build: bool = False,
    replace: bool = False,
    guardrails: bool = True,
) -> ContainerInfo:
    """Create and start the sandbox container, building the image if it is missing.

    With ``guardrails`` on, the files the host runs are mounted read-only, as a
    session would do; pass the configured guardrails mode so that a later session
    adopts the container instead of recreating it.

    Raises:
        SandboxError: If Docker is not usable or the container cannot be started.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    await check_docker(runner)
    return await compose_up(
        config, runner=runner, build=build, replace=replace, protect_host_paths=guardrails
    )


async def sandbox_down(
    config: SandboxConfig, runner: ProcessRunner | None = None, *, remove_volumes: bool = False
) -> str:
    """Remove the sandbox container and return its name.

    Raises:
        SandboxError: If Docker is not usable or the container belongs to something
            else.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    await check_docker(runner)
    await compose_down(config, runner=runner, remove_volumes=remove_volumes)
    return container_name_for(config)


async def sandbox_status(
    config: SandboxConfig, runner: ProcessRunner | None = None
) -> ContainerInfo:
    """Return the state of the sandbox container (``absent`` if there is none).

    Raises:
        SandboxError: If Docker is not usable.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    await check_docker(runner)
    return await compose_status(config, runner=runner)


def _last_line(data: bytes) -> str:
    lines = data.decode("utf-8", errors="replace").strip().splitlines()
    return lines[-1].strip() if lines else ""
