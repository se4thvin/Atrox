"""Bring the sandbox container up and down with ``docker compose``.

The compose files in the repository's ``sandbox/`` directory are the single source
of truth for how the container is hardened; this module only chooses which of them
to combine for a :class:`~atrox.core.config.SandboxConfig` and runs the docker CLI.
These are the functions behind ``atrox sandbox up|down|status`` and behind
``DockerBackend.ensure_running``.

Nothing here touches a container that does not carry this project's compose label,
so a different container that happens to have the configured name is never stopped,
removed or adopted.
"""

import hashlib
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from atrox.core.config import SandboxConfig
from atrox.core.errors import SandboxError
from atrox.sandbox.process import AsyncioProcessRunner, ProcessResult, ProcessRunner

__all__ = [
    "CONTAINER_NAME_PREFIX",
    "ComposeProject",
    "ContainerInfo",
    "assets_dir",
    "compose_build",
    "compose_down",
    "compose_project",
    "compose_status",
    "compose_stop",
    "compose_up",
    "container_name_for",
    "inspect_container",
]

CONTAINER_NAME_PREFIX: Final[str] = "atrox-sandbox"
"""Start of every generated container name: ``atrox-sandbox-<workspace hash>``."""

_NAME_HASH_LENGTH: Final[int] = 10
EGRESS_PROFILE: Final[str] = "egress-proxy"
STATUS_ABSENT: Final[str] = "absent"
STATUS_RUNNING: Final[str] = "running"

BUILD_TIMEOUT_S: Final[float] = 3600.0
"""Limit for building the image (downloads the base image and packages)."""
UP_TIMEOUT_S: Final[float] = 3600.0
"""Limit for ``up``, which builds the image the first time."""
CONTROL_TIMEOUT_S: Final[float] = 120.0
"""Limit for ``stop``, ``down`` and ``inspect``."""

_PROJECT_LABEL: Final[str] = "com.docker.compose.project"
_WORKSPACE_LABEL: Final[str] = "atrox.workspace"
_INSPECT_FORMAT: Final[str] = "\t".join(
    (
        "{{.State.Status}}",
        '{{index .Config.Labels "' + _PROJECT_LABEL + '"}}',
        "{{.Config.Image}}",
        '{{index .Config.Labels "' + _WORKSPACE_LABEL + '"}}',
    )
)
_INSPECT_FIELDS: Final[int] = 4
_PACKAGED_ASSETS: Final[str] = "_assets"
_STDERR_TAIL: Final[int] = 2000


@dataclass(frozen=True, slots=True)
class ComposeProject:
    """Everything needed to address one sandbox with ``docker compose``.

    Attributes:
        name: Compose project name (``-p``).
        container_name: Name of the sandbox container.
        directory: Directory holding the compose files.
        files: Compose files, base first, then overrides.
        profiles: Compose profiles to activate.
        env: The ``ATROX_*`` variables the compose files interpolate.
        docker: The docker executable.
    """

    name: str
    container_name: str
    directory: Path
    files: tuple[str, ...]
    profiles: tuple[str, ...]
    env: Mapping[str, str]
    docker: str = "docker"

    def argv(self, *args: str) -> list[str]:
        """Return the docker command line for a compose subcommand."""
        command = [self.docker, "compose", "-p", self.name]
        for name in self.files:
            command += ["-f", str(self.directory / name)]
        for profile in self.profiles:
            command += ["--profile", profile]
        return [*command, *args]

    def process_env(self) -> dict[str, str]:
        """Return the harness environment plus this project's variables."""
        return {**os.environ, **self.env}


@dataclass(frozen=True, slots=True)
class ContainerInfo:
    """What ``docker inspect`` says about the sandbox container.

    Attributes:
        name: Container name.
        status: Docker's status (``running``, ``exited``, ``created``, ...) or
            ``absent`` if no such container exists.
        project: The compose project the container belongs to, if any.
        image: The image it was created from, if it exists.
        workspace: The host directory it was created for (from its label), if known.
    """

    name: str
    status: str
    project: str | None = None
    image: str | None = None
    workspace: str | None = None

    @property
    def exists(self) -> bool:
        """True if a container with this name exists in any state."""
        return self.status != STATUS_ABSENT

    @property
    def running(self) -> bool:
        """True if the container is running."""
        return self.status == STATUS_RUNNING


def assets_dir() -> Path:
    """Return the directory holding the Dockerfile and compose files.

    An installed wheel carries them inside the package; a source checkout keeps them
    in ``sandbox/`` at the repository root.

    Raises:
        SandboxError: If neither location has a ``compose.yaml``.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here / _PACKAGED_ASSETS, here.parents[2] / "sandbox"):
        if (candidate / "compose.yaml").is_file():
            return candidate
    raise SandboxError("the sandbox compose files are missing from this installation")


def _workspace_dir(config: SandboxConfig) -> Path:
    return (config.workspace if config.workspace is not None else Path.cwd()).resolve()


def _cpus(config: SandboxConfig) -> float:
    """Return the CPU limit: the configured one, or half the host's cores.

    Never more than the host has, because Docker refuses such a limit.
    """
    available = os.cpu_count() or 1
    wanted = config.cpus if config.cpus is not None else max(1.0, available / 2)
    return min(wanted, float(available))


def container_name_for(config: SandboxConfig) -> str:
    """Return the name of the sandbox container for ``config``.

    An explicit ``sandbox.container_name`` is used as it is. Otherwise every
    workspace gets its own container, ``atrox-sandbox-<hash>``, where the hash is a
    short, stable digest of the resolved workspace path. The same directory always
    maps to the same container (so a restarted harness finds its jobs again) and two
    projects never share one.
    """
    if config.container_name is not None:
        return config.container_name
    # normcase: on Windows `C:\Work` and `c:\work` are the same directory.
    key = os.path.normcase(_workspace_dir(config).as_posix())
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:_NAME_HASH_LENGTH]
    return f"{CONTAINER_NAME_PREFIX}-{digest}"


def compose_project(
    config: SandboxConfig,
    *,
    assets: Path | None = None,
    require_workspace: bool = True,
    docker: str = "docker",
) -> ComposeProject:
    """Work out the compose invocation for ``config``.

    The compose project is named after the container (see
    :func:`container_name_for`), so two sandboxes never share a project, and with it
    a package volume or a network.

    Args:
        config: The sandbox settings.
        assets: Directory with the compose files; default :func:`assets_dir`.
        require_workspace: Whether the workspace directory must exist. Only starting
            the container needs it; stopping and removing do not.
        docker: The docker executable.

    Raises:
        SandboxError: If the workspace is required and is not an existing directory.
    """
    workspace = _workspace_dir(config)
    if require_workspace and not workspace.is_dir():
        # Docker would create a missing bind-mount source itself, owned by root.
        raise SandboxError(f"workspace directory does not exist: {workspace}")
    files = ["compose.yaml"]
    profiles: list[str] = []
    if config.gpu:
        files.append("compose.gpu.yaml")
    if config.network == "allowlist":
        files.append("compose.egress.yaml")
        profiles.append(EGRESS_PROFILE)
    name = container_name_for(config)
    return ComposeProject(
        # Compose project names allow lower-case letters, digits, `-` and `_`.
        name=name.lower().replace(".", "-"),
        container_name=name,
        directory=assets if assets is not None else assets_dir(),
        files=tuple(files),
        profiles=tuple(profiles),
        env={
            # Forward slashes: Docker Desktop accepts `C:/Users/...`, and a backslash
            # would be an escape character in some compose contexts.
            "ATROX_WORKSPACE": workspace.as_posix(),
            "ATROX_CONTAINER_NAME": name,
            "ATROX_IMAGE": config.image,
            "ATROX_PIDS_LIMIT": str(config.pids_limit),
            "ATROX_MEMORY_LIMIT": config.memory_limit,
            "ATROX_CPUS": f"{_cpus(config):g}",
            "ATROX_TMP_SIZE": config.tmp_size,
            "ATROX_CACHE_SIZE": config.cache_size,
        },
        docker=docker,
    )


async def inspect_container(
    name: str, *, runner: ProcessRunner | None = None, docker: str = "docker"
) -> ContainerInfo:
    """Return the state of the container called ``name`` (``absent`` if none).

    Raises:
        SandboxError: If Docker cannot be reached.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    result = await runner.run(
        [docker, "inspect", "--type", "container", "--format", _INSPECT_FORMAT, name],
        timeout_s=CONTROL_TIMEOUT_S,
    )
    if result.exit_code != 0 or result.timed_out:
        if not result.timed_out and b"no such" in result.stderr.lower():
            return ContainerInfo(name=name, status=STATUS_ABSENT)
        raise SandboxError(_failure("docker inspect", result))
    fields = result.stdout.decode("utf-8", errors="replace").strip("\r\n").split("\t")
    if len(fields) != _INSPECT_FIELDS:
        raise SandboxError(f"unexpected docker inspect output: {result.stdout!r}")
    status, project, image, workspace = fields
    return ContainerInfo(
        name=name,
        status=status,
        project=project or None,
        image=image or None,
        workspace=workspace or None,
    )


async def compose_status(
    config: SandboxConfig, *, runner: ProcessRunner | None = None, docker: str = "docker"
) -> ContainerInfo:
    """Return the state of the configured sandbox container.

    Raises:
        SandboxError: If Docker cannot be reached.
    """
    return await inspect_container(container_name_for(config), runner=runner, docker=docker)


async def compose_build(
    config: SandboxConfig,
    *,
    runner: ProcessRunner | None = None,
    assets: Path | None = None,
    timeout_s: float = BUILD_TIMEOUT_S,
) -> None:
    """Build (or rebuild) the sandbox image.

    Raises:
        SandboxError: If the build fails or times out.
    """
    project = compose_project(config, assets=assets, require_workspace=False)
    await _compose(project, runner, timeout_s, "build", "sandbox")


async def compose_up(  # noqa: PLR0913 - independent keyword options
    config: SandboxConfig,
    *,
    runner: ProcessRunner | None = None,
    assets: Path | None = None,
    build: bool = False,
    replace: bool = False,
    timeout_s: float = UP_TIMEOUT_S,
) -> ContainerInfo:
    """Create and start the sandbox container (and the proxy in allowlist mode).

    The image is built first if it does not exist yet, or always with ``build``.
    Calling this while the container runs is harmless: compose leaves it alone unless
    its configuration (GPU, network mode, compose files) changed, in which case it is
    recreated.

    A running container that was created for a *different* workspace is not taken
    over silently, because recreating it would kill that workspace's jobs: the call
    fails unless ``replace`` is true.

    Raises:
        SandboxError: If the workspace is missing, a foreign container already uses
            the name, the container serves another workspace, compose fails, or the
            container is not running afterwards.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    project = compose_project(config, assets=assets)
    current = await _own_container(project, runner)
    wanted = project.env["ATROX_WORKSPACE"]
    if (
        not replace
        and current.running
        and current.workspace is not None
        and os.path.normcase(current.workspace) != os.path.normcase(wanted)
    ):
        raise SandboxError(
            f"container {project.container_name} is running for another workspace "
            f"({current.workspace}); stop it first or set a different sandbox.container_name"
        )
    args = ["up", "--detach", "--no-color"]
    if build:
        args.append("--build")
    await _compose(project, runner, timeout_s, *args)
    info = await inspect_container(project.container_name, runner=runner, docker=project.docker)
    if not info.running:
        raise SandboxError(
            f"container {project.container_name} is {info.status} after 'compose up'"
        )
    return info


async def compose_stop(
    config: SandboxConfig, *, runner: ProcessRunner | None = None, assets: Path | None = None
) -> None:
    """Stop the sandbox container without removing it. Kills running jobs.

    Raises:
        SandboxError: If compose fails, or the container belongs to something else.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    project = _teardown_project(config, assets)
    if (await _own_container(project, runner)).exists:
        await _compose(project, runner, CONTROL_TIMEOUT_S, "stop")


async def compose_down(
    config: SandboxConfig,
    *,
    runner: ProcessRunner | None = None,
    assets: Path | None = None,
    remove_volumes: bool = False,
) -> None:
    """Remove the sandbox container, the proxy and their networks.

    Args:
        config: The sandbox settings.
        runner: Process runner; default is the real one.
        assets: Directory with the compose files; default :func:`assets_dir`.
        remove_volumes: Also delete the volume holding user-level package installs.

    Raises:
        SandboxError: If compose fails, or the container belongs to something else.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    project = _teardown_project(config, assets)
    await _own_container(project, runner)
    args = ["down", "--timeout", "3"]
    if remove_volumes:
        args.append("--volumes")
    await _compose(project, runner, CONTROL_TIMEOUT_S, *args)


def _teardown_project(config: SandboxConfig, assets: Path | None) -> ComposeProject:
    """Return a project that also addresses the proxy, whatever the network mode."""
    project = compose_project(config, assets=assets, require_workspace=False)
    return ComposeProject(
        name=project.name,
        container_name=project.container_name,
        directory=project.directory,
        files=project.files,
        profiles=(EGRESS_PROFILE,),
        env=project.env,
        docker=project.docker,
    )


async def _own_container(project: ComposeProject, runner: ProcessRunner) -> ContainerInfo:
    """Inspect the container, refusing one that does not belong to this project."""
    info = await inspect_container(project.container_name, runner=runner, docker=project.docker)
    if info.exists and info.project != project.name:
        raise SandboxError(
            f"a container named {project.container_name} exists but does not belong to "
            f"compose project {project.name!r}; refusing to touch it"
        )
    return info


async def _compose(
    project: ComposeProject, runner: ProcessRunner | None, timeout_s: float, *args: str
) -> ProcessResult:
    runner = runner if runner is not None else AsyncioProcessRunner()
    result = await runner.run(project.argv(*args), timeout_s=timeout_s, env=project.process_env())
    if result.exit_code != 0 or result.timed_out:
        raise SandboxError(_failure(f"docker compose {args[0]}", result))
    return result


def _failure(what: str, result: ProcessResult) -> str:
    if result.timed_out:
        return f"{what} timed out after {result.duration_s:.0f} s"
    detail = result.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
    return f"{what} failed (exit {result.exit_code}): {detail or 'no error output'}"
