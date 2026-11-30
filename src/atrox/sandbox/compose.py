"""Bring the sandbox container up and down with ``docker compose``.

The compose files in the repository's ``sandbox/`` directory are the single source
of truth for how the container is hardened; this module only chooses which of them
to combine for a :class:`~atrox.core.config.SandboxConfig` and runs the docker CLI.
These are the functions behind ``atrox sandbox up|down|status`` and behind
``DockerBackend.ensure_running``.

Nothing here touches a container that does not carry this project's compose label,
so a different container that happens to have the configured name is never stopped,
removed or adopted.

**Docker Desktop's depth limit** (issue #99). On Docker Desktop for Windows, a
process that is not root gets ``Input/output error`` from a bind mount whose host
path has more than :data:`DESKTOP_MOUNT_DEPTH` names below the drive (folders, plus
the file's name for a single-file mount). What lies *inside* the mount can be as deep
as it likes, and root is not affected (whatever its capabilities). The agent runs as
uid 1000, so a too-deep workspace, or a protected sub-mount below it, would only fail
later, on the agent's first read. Creating the container checks every bind-mount
source first and refuses with an error that says what to do. The egress proxy's
configuration mounts are not checked: squid reads them as root, at start-up.
"""

import dataclasses
import hashlib
import json
import os
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Final

from atrox.core.config import SandboxConfig
from atrox.core.errors import SandboxError
from atrox.sandbox.process import AsyncioProcessRunner, ProcessResult, ProcessRunner
from atrox.sandbox.protected import (
    MEMORY_DIRS,
    ProtectedPath,
    find_protected_paths,
    prepare_memory_dirs,
)

__all__ = [
    "BASE_LABEL",
    "CONFIG_LABEL",
    "CONTAINER_NAME_PREFIX",
    "DESKTOP_MOUNT_DEPTH",
    "PROTECTED_LABEL",
    "ComposeProject",
    "ContainerInfo",
    "assets_dir",
    "compose_build",
    "compose_down",
    "compose_project",
    "compose_status",
    "compose_stop",
    "compose_up",
    "container_labels",
    "container_name_for",
    "host_path_depth",
    "host_workspace",
    "inspect_container",
    "mount_depth_limit",
    "mount_depth_problem",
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
CONFIG_LABEL: Final[str] = "atrox.config"
"""Label holding a digest of everything ATROX configured for the container."""
PROTECTED_LABEL: Final[str] = "atrox.protected"
"""Label listing the host-executed paths mounted read-only (space-separated)."""
BASE_LABEL: Final[str] = "atrox.base"
"""Label holding the digest of the configuration without the protected-path mounts.

Two containers with the same base digest differ at most in which protected paths
are mounted read-only (guardrails mode, network, image, limits and compose files
are the same); see ``DockerBackend.ensure_running``."""
_INSPECT_FORMAT: Final[str] = "\t".join(
    (
        "{{.State.Status}}",
        '{{index .Config.Labels "' + _PROJECT_LABEL + '"}}',
        "{{.Config.Image}}",
        '{{index .Config.Labels "' + _WORKSPACE_LABEL + '"}}',
        "{{.Id}}",
        '{{index .Config.Labels "' + CONFIG_LABEL + '"}}',
    )
)
_INSPECT_FIELDS: Final[int] = 6
_CONFIG_DIGEST_LENGTH: Final[int] = 16
_PACKAGED_ASSETS: Final[str] = "_assets"
_STDERR_TAIL: Final[int] = 2000

DESKTOP_MOUNT_DEPTH: Final[int] = 16
"""Most names below the drive a bind-mount source may have on Docker Desktop for Windows.

Measured (Docker Desktop, WSL 2 backend, engine 29.9; issue #99): a directory 16
folders below the drive, or a file in a directory 15 folders below it, can be used by
uid 1000; one name more and every access (``stat``, read, write, ``ls``) by any
non-root uid fails with ``EIO``, even with all capabilities. The share is a 9P mount
of the whole drive, and 16 is the 9P limit on the names one walk message carries,
the likely cause. Junctions and ``subst`` drives do not help: Docker resolves them
to the real path first."""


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
        override: A generated compose file (JSON, which compose reads as YAML),
            passed on standard input after ``files``; ``None`` for none.
        config_digest: Digest of the whole configuration, stored on the container
            as the ``atrox.config`` label; empty if there is no override.
        base_digest: The same without the protected-path mounts (``atrox.base``).
        protected: The host-executed paths the override mounts read-only.
    """

    name: str
    container_name: str
    directory: Path
    files: tuple[str, ...]
    profiles: tuple[str, ...]
    env: Mapping[str, str]
    docker: str = "docker"
    override: str | None = None
    config_digest: str = ""
    base_digest: str = ""
    protected: tuple[ProtectedPath, ...] = ()

    def argv(self, *args: str) -> list[str]:
        """Return the docker command line for a compose subcommand."""
        command = [self.docker, "compose", "-p", self.name]
        for name in self.files:
            command += ["-f", str(self.directory / name)]
        if self.override is not None:
            command += ["-f", "-"]
        for profile in self.profiles:
            command += ["--profile", profile]
        return [*command, *args]

    def stdin(self) -> bytes | None:
        """Return what compose must read on standard input (the override), if anything."""
        return None if self.override is None else self.override.encode("utf-8")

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
        id: The container id, if it exists.
        config: The ``atrox.config`` label (digest of its configuration), if set.
    """

    name: str
    status: str
    project: str | None = None
    image: str | None = None
    workspace: str | None = None
    id: str | None = None
    config: str | None = None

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


def host_workspace(config: SandboxConfig) -> Path:
    """Return the resolved host directory that is mounted at ``/workspace``."""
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
    key = os.path.normcase(host_workspace(config).as_posix())
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:_NAME_HASH_LENGTH]
    return f"{CONTAINER_NAME_PREFIX}-{digest}"


def compose_project(
    config: SandboxConfig,
    *,
    assets: Path | None = None,
    require_workspace: bool = True,
    docker: str = "docker",
    protect_host_paths: bool | None = None,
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
        protect_host_paths: For commands that create the container: whether the
            host-executed paths in the workspace are mounted read-only (guardrails
            on). Either way a generated override is added that labels the container
            with a digest of its configuration. ``None`` (stop, down, build,
            status) adds no override.

    Raises:
        SandboxError: If the workspace is required and is not an existing directory,
            or (for a command that creates the container) one of its bind mounts is
            too deep for Docker Desktop (:data:`DESKTOP_MOUNT_DEPTH`).
    """
    workspace = host_workspace(config)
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
    env = {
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
    }
    project = ComposeProject(
        # Compose project names allow lower-case letters, digits, `-` and `_`.
        name=name.lower().replace(".", "-"),
        container_name=name,
        directory=assets if assets is not None else assets_dir(),
        files=tuple(files),
        profiles=tuple(profiles),
        env=env,
        docker=docker,
    )
    if protect_host_paths is None:
        return project
    if protect_host_paths and require_workspace:
        prepare_memory_dirs(workspace)
    protected = find_protected_paths(workspace) if protect_host_paths else ()
    if require_workspace:
        # Before the container exists: the agent would only see EIO later.
        problem = _depth_problem(workspace, [path.source for path in protected])
        if problem is not None:
            raise SandboxError(problem)
    digest = _config_digest(project, protect_host_paths=protect_host_paths, protected=protected)
    base = _config_digest(project, protect_host_paths=protect_host_paths, protected=None)
    return dataclasses.replace(
        project,
        override=_override(digest, protected, base=base),
        config_digest=digest,
        base_digest=base,
        protected=protected,
    )


def host_path_depth(path: PurePath) -> int:
    """Return how many names ``path`` has below its drive (or root)."""
    return len(path.parts) - (1 if path.anchor else 0)


def mount_depth_limit(workspace: Path) -> int | None:
    """Return the most names a bind-mount source may have, or ``None`` for no limit.

    The limit is Docker Desktop's on Windows (:data:`DESKTOP_MOUNT_DEPTH`), for a
    path on a drive letter (which it shares over 9P); elsewhere the daemon shares host
    paths directly.
    """
    drive = workspace.drive
    on_drive = len(drive) == len("C:") and drive.endswith(":")
    return DESKTOP_MOUNT_DEPTH if sys.platform == "win32" and on_drive else None


def mount_depth_problem(config: SandboxConfig, *, protect_host_paths: bool) -> str | None:
    """Return why the sandbox's mounts would fail on this host, or ``None`` if they work.

    Read-only, for ``atrox doctor``: nothing is created. With guardrails on, the
    memory directories that starting the container creates count as if they existed.
    """
    workspace = host_workspace(config)
    if not workspace.is_dir():
        return None
    sources: list[Path] = []
    if protect_host_paths:
        sources += [path.source for path in find_protected_paths(workspace)]
        sources += [workspace.joinpath(*relative.split("/")) for relative in MEMORY_DIRS]
    return _depth_problem(workspace, sources)


def _depth_problem(workspace: Path, protected: Iterable[Path]) -> str | None:
    """Return an error message if a bind-mount source is too deep for this host."""
    limit = mount_depth_limit(workspace)
    if limit is None:
        return None
    sources = [workspace, *protected]
    deep = [source for source in sources if host_path_depth(source) > limit]
    if not deep:
        return None
    depth = host_path_depth(workspace)
    below = max(host_path_depth(source) for source in sources) - depth
    allowed = limit - below
    shown = ", ".join(
        f"{_relative_name(workspace, source)} ({host_path_depth(source)})" for source in deep
    )
    inside = (
        f"; the read-only mounts of the guardrails lie up to {below} more below it, so "
        f"here it may be at most {allowed} folders deep"
        if below
        else ""
    )
    return (
        f"the workspace {workspace.as_posix()} is too deep for Docker Desktop: a process "
        f"that is not root (the agent runs as uid 1000) gets 'Input/output error' from a "
        f"bind mount whose host path has more than {limit} names below the drive, and "
        f"these mounts have more: {shown}. The workspace is {depth} folders below the "
        f"drive{inside}. Move the project (or clone it, or `git worktree add` it) to a "
        f"shorter path, such as C:/src/<project>"
    )


def _relative_name(workspace: Path, source: Path) -> str:
    if source == workspace:
        return "the workspace"
    return source.relative_to(workspace).as_posix()


def _config_digest(
    project: ComposeProject,
    *,
    protect_host_paths: bool,
    protected: tuple[ProtectedPath, ...] | None,
) -> str:
    """Return a short digest of everything that decides how the container is made.

    With ``protected=None``: of everything but the protected-path mounts (the base
    digest, :data:`BASE_LABEL`).
    """
    document: dict[str, object] = {
        "env": dict(sorted(project.env.items())),
        "files": list(project.files),
        "profiles": list(project.profiles),
        "protect_host_paths": protect_host_paths,
        # The compose files' contents, not just their names: compose recreates the
        # container on its own when they change.
        "file_digests": [
            hashlib.sha256((project.directory / name).read_bytes()).hexdigest()
            for name in project.files
        ],
    }
    if protected is not None:
        document["protected"] = [[path.relative, path.is_dir, path.read_only] for path in protected]
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:_CONFIG_DIGEST_LENGTH]


def _override(digest: str, protected: tuple[ProtectedPath, ...], *, base: str) -> str:
    """Return the generated compose override: labels plus the mounts.

    Protected paths are mounted read-only; the directories that contain them are
    mounted onto themselves, writable, so they cannot be renamed away.
    """
    volumes = [
        {
            "type": "bind",
            # `$` would start a compose interpolation; `$$` is a literal dollar.
            "source": path.source.as_posix().replace("$", "$$"),
            "target": str(path.target),
            "read_only": path.read_only,
            "bind": {"create_host_path": False},
        }
        for path in protected
    ]
    service: dict[str, object] = {
        "labels": {
            CONFIG_LABEL: digest,
            BASE_LABEL: base,
            PROTECTED_LABEL: " ".join(path.relative for path in protected if path.read_only),
        }
    }
    if volumes:
        service["volumes"] = volumes
    return json.dumps({"services": {"sandbox": service}}, sort_keys=True)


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
    status, project, image, workspace, container_id, config = fields
    return ContainerInfo(
        name=name,
        status=status,
        project=project or None,
        image=image or None,
        workspace=workspace or None,
        id=container_id or None,
        config=config or None,
    )


async def container_labels(
    name: str, *, runner: ProcessRunner | None = None, docker: str = "docker"
) -> dict[str, str]:
    """The labels of the container called ``name`` (empty if it has none).

    Raises:
        SandboxError: If Docker cannot be reached or the container does not exist.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    result = await runner.run(
        [docker, "inspect", "--type", "container", "--format", "{{json .Config.Labels}}", name],
        timeout_s=CONTROL_TIMEOUT_S,
    )
    if result.exit_code != 0 or result.timed_out:
        raise SandboxError(_failure("docker inspect", result))
    try:
        labels = json.loads(result.stdout.decode("utf-8", errors="replace") or "null")
    except ValueError as exc:
        raise SandboxError(f"unexpected docker inspect output: {result.stdout!r}") from exc
    if not isinstance(labels, dict):
        return {}
    return {str(key): str(value) for key, value in labels.items()}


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
    protect_host_paths: bool = True,
    keep_running: bool = False,
) -> ContainerInfo:
    """Create and start the sandbox container (and the proxy in allowlist mode).

    The image is built first if it does not exist yet, or always with ``build``.
    Calling this while the container runs is harmless: it is left alone (its jobs
    survive) as long as its ``atrox.config`` label matches the configuration asked
    for. If anything changed (GPU, network mode, limits, the guardrails mode, the set
    of host-executed paths to protect), the container is stopped first and then
    recreated. Stopping first matters: the read-only mounts are worked out from the
    workspace, and nothing running in the old container may change the workspace in
    between (for instance swap a directory for a link to elsewhere on the host).

    A running container that was created for a *different* workspace is not taken
    over silently, because recreating it would kill that workspace's jobs: the call
    fails unless ``replace`` is true.

    Args:
        config: The sandbox settings.
        runner: Process runner; default is the real one.
        assets: Directory with the compose files; default :func:`assets_dir`.
        build: Rebuild the image first.
        replace: Take over a container that serves another workspace.
        timeout_s: Limit for ``compose up``.
        protect_host_paths: Mount the workspace's host-executed paths read-only
            (:mod:`atrox.sandbox.protected`). On whenever guardrails are on.
        keep_running: Leave a running container alone even if its configuration
            differs (``build`` aside): something in it must not be killed (a goal's
            background job, #116). It is recreated by a later call without this.

    Raises:
        SandboxError: If the workspace is missing, a foreign container already uses
            the name, the container serves another workspace, compose fails, or the
            container is not running afterwards.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    project = compose_project(config, assets=assets, protect_host_paths=protect_host_paths)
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
    stale = current.config != project.config_digest
    if current.running and (build or (stale and not keep_running)):
        plain = compose_project(config, assets=assets, docker=project.docker)
        await _compose(plain, runner, CONTROL_TIMEOUT_S, "stop")
        # Scanned again now that nothing runs in the container.
        project = compose_project(config, assets=assets, protect_host_paths=protect_host_paths)
    elif current.running:
        # Same configuration: never let compose recreate it from a scan taken while
        # it runs (it would on its own for a new image id, for example).
        args.append("--no-recreate")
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
    config: SandboxConfig,
    *,
    runner: ProcessRunner | None = None,
    assets: Path | None = None,
    services: tuple[str, ...] = (),
) -> None:
    """Stop the sandbox container without removing it. Kills running jobs.

    Args:
        config: The sandbox settings.
        runner: Runs ``docker``.
        assets: The compose files.
        services: Only these services (``("sandbox",)`` keeps the egress proxy
            running); all of the project's by default.

    Raises:
        SandboxError: If compose fails, or the container belongs to something else.
    """
    runner = runner if runner is not None else AsyncioProcessRunner()
    project = _teardown_project(config, assets)
    if (await _own_container(project, runner)).exists:
        await _compose(project, runner, CONTROL_TIMEOUT_S, "stop", *services)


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
    return dataclasses.replace(project, profiles=(EGRESS_PROFILE,))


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
    result = await runner.run(
        project.argv(*args),
        timeout_s=timeout_s,
        env=project.process_env(),
        stdin=project.stdin(),
    )
    if result.exit_code != 0 or result.timed_out:
        raise SandboxError(_failure(f"docker compose {args[0]}", result))
    return result


def _failure(what: str, result: ProcessResult) -> str:
    if result.timed_out:
        return f"{what} timed out after {result.duration_s:.0f} s"
    detail = result.stderr.decode("utf-8", errors="replace").strip()[-_STDERR_TAIL:]
    return f"{what} failed (exit {result.exit_code}): {detail or 'no error output'}"
