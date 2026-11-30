"""The checks behind ``atrox doctor``: is this machine ready to run a session?

Each check returns a :class:`CheckResult` with a status, what was found and, when
something is wrong, what to do about it. Nothing here prints; the command line
renders the results. Nothing is changed either: no image is built, no container is
started and no generation request is sent to the model server.
"""

import os
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from atrox.app.checks import CheckResult, CheckStatus, check_subsystems
from atrox.app.paths import LONG_PATHS_HINT, AppPaths, home_path_problem
from atrox.app.sandboxctl import DOCKER_CHECK_TIMEOUT_S, check_docker, image_exists
from atrox.app.session import ServerProber
from atrox.core import AtroxConfig, ConfigError, LoadedConfig, SandboxError
from atrox.providers import select_profile
from atrox.providers.health import ServerProbe, probe_server, start_hint
from atrox.sandbox import (
    AsyncioProcessRunner,
    ProcessRunner,
    compose_status,
    mount_depth_problem,
)

__all__ = [
    "MIN_FREE_BYTES",
    "WARN_FREE_BYTES",
    "CheckResult",
    "CheckStatus",
    "run_doctor",
]

MIN_FREE_BYTES: Final[int] = 512 * 1024 * 1024
"""Free disk space below which a check fails."""
WARN_FREE_BYTES: Final[int] = 5 * 1024 * 1024 * 1024
"""Free disk space below which a check warns (the sandbox image alone is ~2 GB)."""

_GIB: Final[int] = 1024 * 1024 * 1024

DiskUsage = Callable[[Path], int]
"""Returns the free bytes of the file system holding a path."""


async def run_doctor(  # noqa: PLR0913 - independent keyword options
    loaded: LoadedConfig | None,
    *,
    workspace: Path,
    config_error: str | None = None,
    env: Mapping[str, str] | None = None,
    runner: ProcessRunner | None = None,
    prober: ServerProber | None = None,
    free_bytes: DiskUsage | None = None,
) -> tuple[CheckResult, ...]:
    """Run every check and return the results in a fixed order.

    Args:
        loaded: The loaded configuration, or ``None`` if it could not be loaded
            (the defaults are then used for the remaining checks).
        workspace: The project directory.
        config_error: Why the configuration could not be loaded, if it could not.
        env: The environment API keys are read from. Defaults to ``os.environ``.
        runner: Runs ``docker`` and ``nvidia-smi``; default is the real one.
        prober: Asks the model server for its models; default is the real probe.
        free_bytes: Returns the free disk space at a path; default asks the system.
    """
    env = os.environ if env is None else env
    runner = runner if runner is not None else AsyncioProcessRunner()
    config = loaded.config if loaded is not None else AtroxConfig()
    results = [_check_config(loaded, config_error), _check_workspace(workspace)]
    results.extend(await _check_sandbox(config, workspace, runner))
    probe = await (
        prober(config.provider) if prober is not None else probe_server(config.provider, env=env)
    )
    results.extend(_check_provider(config, probe, env))
    results.append(await _check_gpu(config, runner))
    results.extend(_check_disk(config, workspace, free_bytes or _free_bytes))
    path_check = _check_home_path(config)
    if path_check is not None:
        results.append(path_check)
    trusted = loaded.project_trusted if loaded is not None else False
    results.extend(await check_subsystems(config, workspace, env=env, project_trusted=trusted))
    return tuple(results)


def _check_config(loaded: LoadedConfig | None, error: str | None) -> CheckResult:
    if loaded is None:
        return CheckResult(
            "config",
            CheckStatus.FAIL,
            error or "the configuration could not be loaded",
            "fix the keys named above (`atrox config show --sources` says which file "
            "sets a value); the other checks used the defaults",
        )
    if loaded.ignored:
        keys = ", ".join(setting.key for setting in loaded.ignored)
        return CheckResult(
            "config",
            CheckStatus.WARN,
            f"valid; ignored from the untrusted project file: {keys}",
            "set them in the user config, or run `atrox trust` if you trust this project",
        )
    guardrails = (
        f"; guardrails on (permission mode {loaded.config.permissions.mode})"
        if loaded.config.guardrails.enabled
        else "; GUARDRAILS OFF"
    )
    return CheckResult("config", CheckStatus.OK, f"valid{guardrails}")


def _check_workspace(workspace: Path) -> CheckResult:
    if not workspace.is_dir():
        return CheckResult(
            "workspace",
            CheckStatus.FAIL,
            f"{workspace} is not a directory",
            "run atrox in the project directory or pass --workspace",
        )
    if not os.access(workspace, os.W_OK):
        return CheckResult(
            "workspace", CheckStatus.WARN, f"{workspace} is not writable by this user"
        )
    return CheckResult("workspace", CheckStatus.OK, str(workspace))


async def _check_sandbox(
    config: AtroxConfig, workspace: Path, runner: ProcessRunner
) -> list[CheckResult]:
    host = config.sandbox.backend == "host"
    try:
        docker = await check_docker(runner)
    except SandboxError as exc:
        # With the host backend selected, Docker is not needed.
        status = CheckStatus.WARN if host else CheckStatus.FAIL
        return [CheckResult("docker", status, str(exc), None if host else "see above")]
    results = [
        CheckResult(
            "docker",
            CheckStatus.OK,
            f"daemon {docker.server_version}, compose {docker.compose_version}",
        )
    ]
    if host:
        results.append(
            CheckResult(
                "sandbox",
                CheckStatus.WARN,
                "backend is `host`: commands run on this machine without isolation"
                + ("; on native Windows only `bash` works" if os.name == "nt" else ""),
                'set sandbox.backend = "docker" (the default) to use the sandbox',
            )
        )
        return results
    sandbox = config.sandbox.model_copy(update={"workspace": workspace})
    if await image_exists(sandbox, runner):
        results.append(CheckResult("sandbox image", CheckStatus.OK, sandbox.image))
    else:
        results.append(
            CheckResult(
                "sandbox image",
                CheckStatus.WARN,
                f"{sandbox.image} has not been built yet",
                "`atrox sandbox up` builds it (several minutes, once); the first "
                "`atrox -p` would do the same",
            )
        )
    try:
        info = await compose_status(sandbox, runner=runner)
    except SandboxError as exc:
        results.append(CheckResult("sandbox container", CheckStatus.WARN, str(exc)))
    else:
        detail = f"{info.name}: {info.status}"
        results.append(
            CheckResult(
                "sandbox container",
                CheckStatus.OK,
                detail if info.running else f"{detail} (started on demand)",
            )
        )
    # Shown only when it fails: on Docker Desktop a deep workspace gives EIO (#99).
    problem = mount_depth_problem(sandbox, protect_host_paths=config.guardrails.enabled)
    if problem is not None:
        results.append(
            CheckResult(
                "sandbox mounts",
                CheckStatus.FAIL,
                problem,
                "move the project to a shorter path; the sandbox would refuse to start",
            )
        )
    return results


def _check_provider(  # noqa: PLR0911 - one return per finding
    config: AtroxConfig, probe: ServerProbe, env: Mapping[str, str]
) -> list[CheckResult]:
    provider = config.provider
    name = "model server"
    if provider.kind == "anthropic" and provider.api_key_env and not env.get(provider.api_key_env):
        return [
            CheckResult(
                name,
                CheckStatus.FAIL,
                f"the environment variable {provider.api_key_env} is not set",
                f"set {provider.api_key_env} to your Claude API key",
            )
        ]
    if probe.unauthorized:
        return [
            CheckResult(
                name,
                CheckStatus.FAIL,
                f"{probe.url} refused the request ({probe.detail})",
                "check the API key (provider.api_key_env names the variable that holds it)",
            )
        ]
    if not probe.reachable:
        return [
            CheckResult(
                name,
                CheckStatus.FAIL,
                f"{probe.url}: {probe.detail}",
                start_hint(provider.base_url),
            )
        ]
    results = [CheckResult(name, CheckStatus.OK, f"{provider.base_url} answers")]
    if provider.kind == "anthropic":
        return results
    chosen = probe.find(provider.model) if provider.model else probe.pick_model()
    if chosen is None:
        listed = ", ".join(model.id for model in probe.models) or "none"
        wanted = f"{provider.model!r} is not listed" if provider.model else "no chat model"
        results.append(
            CheckResult(
                "model",
                CheckStatus.WARN if provider.model else CheckStatus.FAIL,
                f"{wanted} (the server has: {listed})",
                "load a model (LM Studio: `lms load <model>`) or set provider.model / --model",
            )
        )
        return results
    try:
        profile = select_profile(provider.profile, chosen.id).name
    except ConfigError as exc:
        results.append(CheckResult("model", CheckStatus.FAIL, str(exc), "fix provider.profile"))
        return results
    facts = [f"profile {profile}"]
    if chosen.loaded is not None:
        facts.append("loaded" if chosen.loaded else "not loaded (loads on first request)")
    if chosen.context_length is not None:
        facts.append(f"context {chosen.context_length}")
    window = config.context.window_tokens
    too_small = chosen.context_length is not None and chosen.context_length < window
    results.append(
        CheckResult(
            "model",
            CheckStatus.WARN if too_small or chosen.loaded is False else CheckStatus.OK,
            f"{chosen.id} ({', '.join(facts)})",
            (
                f"context.window_tokens is {window}: sessions will use "
                f"{chosen.context_length}; load the model with a larger context to use more"
            )
            if too_small
            else None,
        )
    )
    return results


async def _check_gpu(config: AtroxConfig, runner: ProcessRunner) -> CheckResult:
    wanted = config.sandbox.gpu
    try:
        result = await runner.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            timeout_s=DOCKER_CHECK_TIMEOUT_S,
        )
    except SandboxError:
        result = None
    if result is None or result.exit_code != 0 or result.timed_out:
        return CheckResult(
            "gpu",
            CheckStatus.FAIL if wanted else CheckStatus.OK,
            "no NVIDIA GPU found (nvidia-smi is missing or failed)"
            + ("" if wanted else "; not needed unless sandbox.gpu is on"),
            "install the NVIDIA driver and container toolkit, or set sandbox.gpu = false"
            if wanted
            else None,
        )
    names = "; ".join(
        line.strip() for line in result.stdout.decode("utf-8", errors="replace").splitlines()
    )
    return CheckResult(
        "gpu",
        CheckStatus.OK,
        f"{names} (sandbox GPU access is {'on' if wanted else 'off'})",
    )


def _check_disk(config: AtroxConfig, workspace: Path, free_bytes: DiskUsage) -> list[CheckResult]:
    results: list[CheckResult] = []
    places = {"disk (atrox home)": AppPaths.from_config(config).home, "disk (workspace)": workspace}
    for name, path in places.items():
        try:
            free = free_bytes(_existing(path))
        except OSError as exc:
            results.append(CheckResult(name, CheckStatus.WARN, f"{path}: {exc}"))
            continue
        detail = f"{free / _GIB:.1f} GiB free at {path}"
        if free < MIN_FREE_BYTES:
            results.append(CheckResult(name, CheckStatus.FAIL, detail, "free some disk space"))
        elif free < WARN_FREE_BYTES:
            results.append(
                CheckResult(
                    name, CheckStatus.WARN, detail, "sessions, traces and tool logs need room"
                )
            )
        else:
            results.append(CheckResult(name, CheckStatus.OK, detail))
    return results


def _check_home_path(config: AtroxConfig) -> CheckResult | None:
    """A warning if the home is too deep for Windows' path limit (nothing otherwise)."""
    problem = home_path_problem(AppPaths.from_config(config).home)
    if problem is None:
        return None
    return CheckResult(
        "path length (atrox home)",
        CheckStatus.WARN,
        problem,
        "set paths.home (or ATROX_PATHS__HOME) to a shorter directory, or " + LONG_PATHS_HINT,
    )


def _existing(path: Path) -> Path:
    """Return ``path`` or its nearest existing parent."""
    for candidate in (path, *path.parents):
        if candidate.exists():
            return candidate
    return path


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free
