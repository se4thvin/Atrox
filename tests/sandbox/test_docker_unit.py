"""DockerBackend and the compose helpers against a simulated docker CLI (no Docker)."""

import asyncio
import json
import os
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from atrox.core import FakeClock, SandboxConfig, SandboxError
from atrox.sandbox import (
    ContainerState,
    DockerBackend,
    DockerOptions,
    ExecBackend,
    ExecResult,
    JobId,
    JobNotFound,
    JobState,
    OutputChunk,
    SandboxFileNotFound,
    assets_dir,
    compose_build,
    compose_down,
    compose_project,
    compose_status,
    compose_stop,
    compose_up,
    container_name_for,
)
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner
from atrox.sandbox.process import ProcessResult

OK = ProcessResult(exit_code=0)
HEALTHY = ProcessResult(exit_code=0, stdout=b"5 1024\n")
EXEC_PREFIX = ("docker", "exec", "--user", "atrox")


def _state(backend: DockerBackend) -> ContainerState:
    # A function call, so the type checker does not narrow the state across awaits.
    return backend.state


def _is_probe(call: ProcessCall) -> bool:
    return call.argv[1] == "exec" and "pids.current" in call.argv[-1]


@dataclass
class DockerSim:
    """Answers ``docker inspect``, ``docker compose ...`` and ``docker exec ...``."""

    workspace: str
    project: str = "atrox-sandbox"
    status: str = "absent"
    label_project: str | None = None
    label_workspace: str | None = None
    # The `atrox.config` label a container started by `running()` carries; the
    # fixture sets it to what the backend asks for, so such a container is adopted.
    matching_config: str = ""
    label_config: str | None = None
    container_id: int = 0
    overrides: list[dict[str, object]] = field(default_factory=list)
    on_exec: Callable[[ProcessCall], ProcessResult] | None = None
    compose_failure: ProcessResult | None = None
    daemon_down: bool = False
    probe: ProcessResult = HEALTHY
    kills: list[tuple[str, ...]] = field(default_factory=list)
    compose_calls: list[tuple[str, ...]] = field(default_factory=list)
    compose_envs: list[dict[str, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.runner = ScriptedProcessRunner(self._handle)

    def running(self, config: str | None = None) -> "DockerSim":
        if self.status == "absent":
            self.container_id += 1
        self.status = "running"
        self.label_project, self.label_workspace = self.project, self.workspace
        self.label_config = config if config is not None else self.matching_config
        return self

    @property
    def execs(self) -> list[ProcessCall]:
        """Every ``docker exec`` except the health probes."""
        return [
            call for call in self.runner.calls if call.argv[1] == "exec" and not _is_probe(call)
        ]

    @property
    def probes(self) -> list[ProcessCall]:
        return [call for call in self.runner.calls if _is_probe(call)]

    def _handle(self, call: ProcessCall) -> ProcessResult:  # noqa: PLR0911 - a dispatch table
        kind = call.argv[1]
        if self.daemon_down:
            return ProcessResult(exit_code=1, stderr=b"Cannot connect to the Docker daemon")
        if kind == "inspect":
            return self._inspect(call.argv[-1])
        if kind == "compose":
            return self._compose(call)
        if kind == "kill":
            self.kills.append(call.argv)
            self.status = "exited"
            return OK
        if self.status != "running":
            message = f"Error response from daemon: No such container: {call.argv[-1]}\n"
            return ProcessResult(exit_code=1, stderr=message.encode())
        if _is_probe(call):
            return self.probe
        return self.on_exec(call) if self.on_exec is not None else OK

    def _inspect(self, name: str) -> ProcessResult:
        if self.status == "absent":
            message = f"Error response from daemon: No such container: {name}\n"
            return ProcessResult(exit_code=1, stderr=message.encode())
        fields = (
            self.status,
            self.label_project or "",
            "atrox-sandbox:latest",
            self.label_workspace or "",
            f"id{self.container_id}",
            self.label_config or "",
        )
        return ProcessResult(exit_code=0, stdout=("\t".join(fields) + "\n").encode())

    def _compose(self, call: ProcessCall) -> ProcessResult:
        self.compose_calls.append(call.argv)
        self.compose_envs.append(dict(call.env or {}))
        if self.compose_failure is not None:
            return self.compose_failure
        verb = next(arg for arg in call.argv if arg in {"up", "stop", "down", "build"})
        if verb == "up":
            # Like compose: a container whose configuration differs is recreated.
            override = json.loads(call.stdin or b"{}")
            self.overrides.append(override)
            labels = override["services"]["sandbox"]["labels"]
            if self.status == "absent" or self.label_config != labels["atrox.config"]:
                self.container_id += 1
            self.status = "running"
            self.running(labels["atrox.config"])
        elif verb == "stop":
            self.status = "exited"
        elif verb == "down":
            self.status = "absent"
        return OK


@pytest.fixture
def config(tmp_path: Path) -> SandboxConfig:
    return SandboxConfig(workspace=tmp_path, container_name="atrox-sandbox")


@pytest.fixture
def sim(tmp_path: Path, config: SandboxConfig) -> DockerSim:
    wanted = compose_project(config, protect_host_paths=True).config_digest
    return DockerSim(workspace=tmp_path.resolve().as_posix(), matching_config=wanted)


def _backend(
    config: SandboxConfig, sim: DockerSim, clock: FakeClock | None = None
) -> DockerBackend:
    counter = iter(range(1, 1000))
    return DockerBackend(
        config,
        runner=sim.runner,
        clock=clock,
        new_id=lambda: f"ID{next(counter)}",
        assets=assets_dir(),
    )


# --- compose helpers -------------------------------------------------------------------


def test_assets_dir_holds_the_shipped_sandbox_files() -> None:
    assets = assets_dir()
    for name in (
        "Dockerfile",
        "compose.yaml",
        "compose.gpu.yaml",
        "compose.egress.yaml",
        "README.md",
        "egress/squid.conf",
        "egress/allowlist.txt",
    ):
        assert (assets / name).is_file(), name


def test_shipped_compose_file_keeps_the_hardening() -> None:
    base = (assets_dir() / "compose.yaml").read_text(encoding="utf-8")
    sandbox = base.split("  egress-proxy:")[0]
    for needle in (
        "container_name: ${ATROX_CONTAINER_NAME:-atrox-sandbox}",
        'user: "65534:65534"',
        "mem_limit: ${ATROX_MEMORY_LIMIT:-8g}",
        "memswap_limit: ${ATROX_MEMORY_LIMIT:-8g}",
        "cpus: ${ATROX_CPUS:-2}",
        "read_only: true",
        "cap_drop:\n      - ALL",
        "no-new-privileges:true",
        "pids_limit:",
        "- /tmp:",
        "- /home/atrox/.cache:",
        "target: /home/atrox/.local",
        "target: /workspace",
        "source: ${ATROX_WORKSPACE:?",
    ):
        assert needle in sandbox, needle
    for forbidden in ("privileged", "docker.sock", "cap_add", "network_mode: host", "pid: host"):
        assert forbidden not in sandbox, forbidden
    assert 'profiles: ["egress-proxy"]' in base
    assert "internal: true" in base

    dockerfile = (assets_dir() / "Dockerfile").read_text(encoding="utf-8")
    assert "USER atrox" in dockerfile
    assert "WORKDIR /workspace" in dockerfile
    assert "driver: nvidia" in (assets_dir() / "compose.gpu.yaml").read_text(encoding="utf-8")
    squid = (assets_dir() / "egress" / "squid.conf").read_text(encoding="utf-8")
    for network in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "169.254.0.0/16", "fe80::/10"):
        assert f"acl blocked_dst dst {network}" in squid
    assert squid.index("http_access deny blocked_dst") < squid.index("http_access allow allowlist")
    assert squid.rstrip().splitlines()[-1] != "http_access allow all"
    assert "http_access deny all" in squid


def test_compose_project_for_the_default_config(config: SandboxConfig, tmp_path: Path) -> None:
    project = compose_project(config)

    assert (project.name, project.container_name) == ("atrox-sandbox", "atrox-sandbox")
    assert project.files == ("compose.yaml",)
    assert project.profiles == ()
    assert project.env == {
        "ATROX_WORKSPACE": tmp_path.resolve().as_posix(),
        "ATROX_CONTAINER_NAME": "atrox-sandbox",
        "ATROX_IMAGE": "atrox-sandbox:latest",
        "ATROX_PIDS_LIMIT": "1024",
        "ATROX_MEMORY_LIMIT": "8g",
        "ATROX_CPUS": project.env["ATROX_CPUS"],
        "ATROX_TMP_SIZE": "2g",
        "ATROX_CACHE_SIZE": "2g",
    }
    assert "\\" not in project.env["ATROX_WORKSPACE"]
    base = str(project.directory / "compose.yaml")
    assert project.argv("up", "-d")[:6] == ["docker", "compose", "-p", "atrox-sandbox", "-f", base]
    assert project.process_env()["ATROX_IMAGE"] == "atrox-sandbox:latest"
    assert project.process_env().get("PATH") == os.environ.get("PATH")


def test_compose_project_adds_gpu_and_egress_overrides(tmp_path: Path) -> None:
    config = SandboxConfig(
        workspace=tmp_path, gpu=True, network="allowlist", container_name="My-Box", image="img:1"
    )
    project = compose_project(config)

    assert project.name == "my-box"
    assert project.files == ("compose.yaml", "compose.gpu.yaml", "compose.egress.yaml")
    assert project.profiles == ("egress-proxy",)
    assert project.argv("up")[-3:] == ["--profile", "egress-proxy", "up"]
    assert project.env["ATROX_CONTAINER_NAME"] == "My-Box"
    assert project.env["ATROX_IMAGE"] == "img:1"


def test_compose_project_requires_an_existing_workspace(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=tmp_path / "missing")
    with pytest.raises(SandboxError, match="does not exist"):
        compose_project(config)
    assert compose_project(config, require_workspace=False).name.startswith("atrox-sandbox-")


def test_compose_project_defaults_to_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert compose_project(SandboxConfig()).env["ATROX_WORKSPACE"] == tmp_path.resolve().as_posix()


async def test_compose_status_parses_inspect(config: SandboxConfig, sim: DockerSim) -> None:
    absent = await compose_status(config, runner=sim.runner)
    assert (absent.exists, absent.running, absent.status) == (False, False, "absent")

    sim.running()
    info = await compose_status(config, runner=sim.runner)
    assert (info.exists, info.running, info.project) == (True, True, "atrox-sandbox")
    assert (info.image, info.workspace) == ("atrox-sandbox:latest", sim.workspace)
    assert sim.runner.calls[-1].argv[:4] == ("docker", "inspect", "--type", "container")
    assert sim.runner.calls[-1].argv[-1] == "atrox-sandbox"


async def test_compose_status_fails_when_docker_is_unreachable(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.daemon_down = True
    with pytest.raises(SandboxError, match="Cannot connect"):
        await compose_status(config, runner=sim.runner)
    sim.runner.queue(ProcessResult(exit_code=-1, timed_out=True, duration_s=120))
    with pytest.raises(SandboxError, match="timed out"):
        await compose_status(config, runner=sim.runner)
    sim.runner.queue(ProcessResult(exit_code=0, stdout=b"garbage"))
    with pytest.raises(SandboxError, match="unexpected"):
        await compose_status(config, runner=sim.runner)


async def test_compose_up_starts_the_container(config: SandboxConfig, sim: DockerSim) -> None:
    info = await compose_up(config, runner=sim.runner, build=True)

    assert info.running
    assert sim.compose_calls[0][-4:] == ("up", "--detach", "--no-color", "--build")
    assert sim.compose_envs[0]["ATROX_WORKSPACE"] == sim.workspace
    assert sim.runner.calls[1].timeout_s >= 600


async def test_compose_up_reports_failure_with_stderr(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.compose_failure = ProcessResult(exit_code=17, stderr=b"pull access denied")
    with pytest.raises(SandboxError, match=r"exit 17.*pull access denied"):
        await compose_up(config, runner=sim.runner)


async def test_compose_never_touches_a_foreign_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.status, sim.label_project = "running", "someone-else"

    for action in (compose_up, compose_stop, compose_down):
        with pytest.raises(SandboxError, match="refusing to touch"):
            await action(config, runner=sim.runner)
    sim.label_project = None  # a plain `docker run` container with the same name
    with pytest.raises(SandboxError, match="refusing to touch"):
        await compose_down(config, runner=sim.runner)

    assert sim.compose_calls == []


async def test_compose_up_refuses_a_container_of_another_workspace(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.running()
    sim.label_workspace = "/some/other/project"

    with pytest.raises(SandboxError, match="another workspace"):
        await compose_up(config, runner=sim.runner)
    assert sim.compose_calls == []

    await compose_up(config, runner=sim.runner, replace=True)
    assert len(sim.compose_calls) == 1


async def test_compose_stop_down_and_build(config: SandboxConfig, sim: DockerSim) -> None:
    await compose_stop(config, runner=sim.runner)  # nothing there: nothing to do
    assert sim.compose_calls == []

    sim.running()
    await compose_stop(config, runner=sim.runner)
    assert sim.compose_calls[-1][-3:] == ("--profile", "egress-proxy", "stop")
    await compose_down(config, runner=sim.runner, remove_volumes=True)
    assert sim.compose_calls[-1][-4:] == ("down", "--timeout", "3", "--volumes")
    await compose_down(config, runner=sim.runner)
    assert sim.compose_calls[-1][-3:] == ("down", "--timeout", "3")
    await compose_build(config, runner=sim.runner)
    assert sim.compose_calls[-1][-2:] == ("build", "sandbox")


async def test_teardown_does_not_need_the_workspace(tmp_path: Path, sim: DockerSim) -> None:
    config = SandboxConfig(workspace=tmp_path / "deleted", container_name="atrox-sandbox")
    sim.running()
    await compose_down(config, runner=sim.runner)
    assert sim.status == "absent"


# --- lifecycle -------------------------------------------------------------------------


def test_docker_backend_satisfies_the_protocol(config: SandboxConfig, sim: DockerSim) -> None:
    backend: ExecBackend = _backend(config, sim)
    assert str(backend.workspace_root) == "/workspace"


async def test_ensure_running_creates_the_container_once(
    config: SandboxConfig, sim: DockerSim
) -> None:
    backend = _backend(config, sim)
    seen: list[tuple[ContainerState, ContainerState, str | None]] = []
    unsubscribe = backend.subscribe(lambda old, new, reason: seen.append((old, new, reason)))
    assert _state(backend) is ContainerState.ABSENT

    await asyncio.gather(backend.ensure_running(), backend.ensure_running())
    await backend.ensure_running()

    assert _state(backend) is ContainerState.RUNNING
    assert seen == [
        (ContainerState.ABSENT, ContainerState.CREATING, "ensure_running"),
        (ContainerState.CREATING, ContainerState.RUNNING, "created container"),
    ]
    assert len(sim.compose_calls) == 1
    unsubscribe()


async def test_ensure_running_adopts_a_running_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.running()
    backend = _backend(config, sim)
    reasons: list[str | None] = []
    backend.subscribe(lambda old, new, reason: reasons.append(reason))

    await backend.ensure_running()

    assert reasons == ["ensure_running", "adopted running container"]


async def test_failed_start_can_be_retried(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    sim.compose_failure = ProcessResult(exit_code=1, stderr=b"no space left on device")

    with pytest.raises(SandboxError, match="no space left"):
        await backend.run("true")
    assert _state(backend) is ContainerState.FAILED
    assert sim.execs == []

    sim.compose_failure = None
    assert (await backend.run("true")).ok
    assert _state(backend) is ContainerState.RUNNING


async def test_cancelled_start_is_a_failed_start(config: SandboxConfig, sim: DockerSim) -> None:
    gate = asyncio.Event()

    async def hang(call: ProcessCall) -> ProcessResult:
        gate.set()
        await asyncio.sleep(3600)
        return OK

    backend = DockerBackend(config, runner=ScriptedProcessRunner(hang), assets=assets_dir())
    task = asyncio.ensure_future(backend.ensure_running())
    await gate.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert _state(backend) is ContainerState.FAILED


async def test_stop(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    await backend.stop()  # never started: nothing to do
    assert (_state(backend), sim.compose_calls) == (ContainerState.ABSENT, [])

    await backend.ensure_running()
    await backend.stop()
    assert _state(backend) is ContainerState.STOPPED
    assert sim.status == "exited"

    await backend.ensure_running()
    assert _state(backend) is ContainerState.RUNNING
    sim.compose_failure = ProcessResult(exit_code=1, stderr=b"daemon busy")
    with pytest.raises(SandboxError, match="daemon busy"):
        await backend.stop()
    assert _state(backend) is ContainerState.FAILED


async def test_container_gone_marks_the_backend_failed(
    config: SandboxConfig, sim: DockerSim
) -> None:
    backend = _backend(config, sim)
    await backend.ensure_running()
    sim.status = "absent"

    with pytest.raises(SandboxError, match="not available"):
        await backend.run("true")
    assert _state(backend) is ContainerState.FAILED

    assert (await backend.run("true")).ok  # recreated on the next call
    assert _state(backend) is ContainerState.RUNNING


async def test_command_output_that_looks_like_a_docker_error_is_just_output(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=3, stderr=b"nginx is not running\n")
    backend = _backend(config, sim)

    result = await backend.run("service nginx status")

    assert (result.exit_code, result.stderr_text) == (3, "nginx is not running\n")
    assert _state(backend) is ContainerState.RUNNING


async def test_forged_docker_error_is_checked_out_of_band(
    config: SandboxConfig, sim: DockerSim
) -> None:
    forged = b"Error response from daemon: No such container: x\n"
    sim.on_exec = lambda call: ProcessResult(exit_code=1, stderr=forged)
    backend = _backend(config, sim)

    result = await backend.run("forge")

    # The container is running and healthy, so this is simply what the command said.
    assert (result.exit_code, result.stderr) == (1, forged)
    assert _state(backend) is ContainerState.RUNNING
    assert len(sim.probes) == 1
    assert sim.kills == []


@pytest.mark.parametrize("exit_code", [125, 126])
async def test_wrapper_exit_codes_from_a_healthy_container_are_command_results(
    config: SandboxConfig, sim: DockerSim, exit_code: int
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=exit_code, stderr=b"env: no such dir")
    backend = _backend(config, sim)

    assert (await backend.run("x")).exit_code == exit_code
    assert len(sim.probes) == 1
    assert _state(backend) is ContainerState.RUNNING


@pytest.mark.parametrize(
    "probe",
    [
        ProcessResult(exit_code=0, stdout=b"1024 1024\n"),
        ProcessResult(exit_code=0, stdout=b"950 1024\n"),
        ProcessResult(exit_code=126, stdout=b"OCI runtime exec failed: pids limit"),
        ProcessResult(exit_code=-1, timed_out=True),
    ],
)
async def test_container_that_cannot_run_commands_is_killed_and_restarted(
    config: SandboxConfig, sim: DockerSim, probe: ProcessResult
) -> None:
    sim.on_exec = lambda call: ProcessResult(
        exit_code=125, stderr=b"timeout: fork system call failed"
    )
    sim.probe = probe
    backend = _backend(config, sim)

    with pytest.raises(SandboxError, match="could not run commands"):
        await backend.run("anything")

    assert sim.kills == [("docker", "kill", "atrox-sandbox")]
    assert _state(backend) is ContainerState.FAILED

    sim.on_exec = None
    sim.probe = ProcessResult(exit_code=0, stdout=b"4 1024\n")
    assert (await backend.run("echo ok")).ok  # started again by the next call
    assert _state(backend) is ContainerState.RUNNING


async def test_oci_error_on_stdout_from_a_dying_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    def dying(call: ProcessResult | ProcessCall) -> ProcessResult:
        sim.status = "exited"  # PID 1 was OOM-killed
        return ProcessResult(exit_code=127, stdout=b"OCI runtime exec failed: exec failed\r\n")

    sim.on_exec = dying
    backend = _backend(config, sim)
    await backend.ensure_running()

    with pytest.raises(SandboxError, match="is exited"):
        await backend.run("rm -f /tmp/fill")
    assert _state(backend) is ContainerState.FAILED


async def test_unlimited_or_unknown_process_limit_is_healthy(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.running()
    backend = _backend(config, sim)
    for stdout in (b"900 max\n", b"", b"garbage\n"):
        sim.probe = ProcessResult(exit_code=0, stdout=stdout)
        assert (await backend.health()).ok


async def test_sweep_that_fails_kills_the_container(config: SandboxConfig, sim: DockerSim) -> None:
    def handle(call: ProcessCall) -> ProcessResult:
        if "timeout" in call.argv:
            return ProcessResult(exit_code=124, duration_s=6)
        return ProcessResult(exit_code=7)  # the sweep: processes survived

    sim.on_exec = handle
    backend = _backend(config, sim)

    result = await backend.run("bomb", timeout_s=5)

    assert result.timed_out
    assert sim.kills == [("docker", "kill", "atrox-sandbox")]
    assert _state(backend) is ContainerState.FAILED


async def test_failed_bookkeeping_script_is_checked_out_of_band(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=254, stderr=b"fork: retry: Resource")
    sim.probe = ProcessResult(exit_code=0, stdout=b"1024 1024\n")
    backend = _backend(config, sim)

    with pytest.raises(SandboxError, match="process limit exhausted"):
        await backend.list_jobs()
    assert len(sim.kills) == 1


async def test_kill_job_that_leaves_survivors_kills_the_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=7)
    backend = _backend(config, sim)

    with pytest.raises(SandboxError, match="could not kill all processes"):
        await backend.kill_job(JobId("job-a"))
    assert len(sim.kills) == 1


async def test_reserved_marker_variables_are_refused(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    for name in ("ATROX_EXEC_ID", "ATROX_JOB_ID"):
        with pytest.raises(SandboxError, match="reserved"):
            await backend.run("x", env={name: "spoof"})
        with pytest.raises(SandboxError, match="reserved"):
            await backend.start_job("x", env={name: "spoof"})
    assert sim.runner.calls == []


def test_cpu_limit_defaults_to_half_the_host_and_never_exceeds_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert compose_project(SandboxConfig(workspace=tmp_path)).env["ATROX_CPUS"] == "4"
    limited = SandboxConfig(workspace=tmp_path, cpus=1.5, memory_limit="512m")
    assert compose_project(limited).env["ATROX_CPUS"] == "1.5"
    assert compose_project(limited).env["ATROX_MEMORY_LIMIT"] == "512m"
    greedy = SandboxConfig(workspace=tmp_path, cpus=64)
    assert compose_project(greedy).env["ATROX_CPUS"] == "8"
    monkeypatch.setattr(os, "cpu_count", lambda: 1)
    assert compose_project(SandboxConfig(workspace=tmp_path)).env["ATROX_CPUS"] == "1"
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert compose_project(SandboxConfig(workspace=tmp_path)).env["ATROX_CPUS"] == "1"


def test_dots_in_a_container_name_do_not_reach_the_project_name(tmp_path: Path) -> None:
    project = compose_project(SandboxConfig(workspace=tmp_path, container_name="My.Box_1"))
    assert (project.name, project.container_name) == ("my-box_1", "My.Box_1")


async def test_health(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    assert not (await backend.health()).ok
    assert _state(backend) is ContainerState.ABSENT  # health never starts anything
    sim.running()
    report = await backend.health()
    assert (report.ok, report.backend) == (True, "docker")
    assert len(sim.probes) == 1  # health really runs a command in the container
    sim.probe = ProcessResult(exit_code=0, stdout=b"1023 1024\n")
    degraded = await backend.health()
    assert (degraded.ok, degraded.detail) == (
        False,
        "degraded: process limit exhausted (1023 of 1024)",
    )
    assert sim.kills == []  # health reports; it does not repair
    sim.probe = ProcessResult(exit_code=0, stdout=b"5 1024\n")
    sim.label_project = "other"
    assert "does not belong" in (await backend.health()).detail
    sim.daemon_down = True
    assert "Cannot connect" in (await backend.health()).detail


# --- commands --------------------------------------------------------------------------


async def test_run_builds_a_hardened_docker_exec(config: SandboxConfig, sim: DockerSim) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=2, stdout=b"o", stderr=b"e", duration_s=0.5)
    backend = _backend(config, sim)

    result = await backend.run("echo $A | wc", cwd="src", env={"A": "x y"}, timeout_s=30)

    assert sim.execs[0].argv == (
        *EXEC_PREFIX,
        "--workdir",
        "/workspace/src",
        "--env",
        "A=x y",
        "--env",
        "ATROX_EXEC_ID=ID1",
        "atrox-sandbox",
        "timeout",
        "--signal=TERM",
        "--kill-after=2.000",
        "30.000",
        "bash",
        "-o",
        "pipefail",
        "-c",
        "echo $A | wc",
    )
    assert sim.execs[0].stdin is None
    # The client outlives the in-container timeout, so the container enforces it.
    assert sim.execs[0].timeout_s > 30 + 2
    assert result == ExecResult(exit_code=2, stdout=b"o", stderr=b"e", duration_s=0.5)


async def test_run_with_argument_vector_and_stdin(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)

    await backend.run(["python3", "-c", "print(1); rm -rf /"], stdin=b"data")

    argv = sim.execs[0].argv
    assert argv[:3] == ("docker", "exec", "--interactive")
    assert argv[-4:] == ("120.000", "python3", "-c", "print(1); rm -rf /")
    assert "bash" not in argv
    assert sim.execs[0].stdin == b"data"


async def test_each_command_gets_its_own_exec_id(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    await backend.run("a")
    await backend.run("b")
    assert "ATROX_EXEC_ID=ID1" in sim.execs[0].argv
    assert "ATROX_EXEC_ID=ID2" in sim.execs[1].argv


@pytest.mark.parametrize("exit_code", [124, 137])
async def test_in_container_timeout_is_reported_and_swept(
    config: SandboxConfig, sim: DockerSim, exit_code: int
) -> None:
    sim.on_exec = lambda call: (
        ProcessResult(exit_code=exit_code, stdout=b"partial", duration_s=5.2)
        if "timeout" in call.argv
        else OK
    )
    backend = _backend(config, sim)

    result = await backend.run("sleep 100", timeout_s=5)

    assert (result.timed_out, result.exit_code, result.stdout) == (True, 124, b"partial")
    sweep = sim.execs[1].argv
    assert sweep[:5] == (*EXEC_PREFIX, "atrox-sandbox")
    assert sweep[5:7] == ("bash", "-c")
    assert sweep[-1] == "ATROX_EXEC_ID=ID1"


async def test_exit_code_124_before_the_deadline_is_not_a_timeout(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=124, duration_s=0.3)
    backend = _backend(config, sim)

    result = await backend.run("exit 124", timeout_s=5)

    assert (result.timed_out, result.exit_code) == (False, 124)
    assert len(sim.execs) == 1


async def test_client_side_timeout_is_reported_and_swept(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: (
        ProcessResult(exit_code=-1, timed_out=True, duration_s=22) if "timeout" in call.argv else OK
    )
    backend = _backend(config, sim)

    result = await backend.run("hang", timeout_s=5)

    assert (result.timed_out, result.exit_code) == (True, 124)
    assert sim.execs[1].argv[-1] == "ATROX_EXEC_ID=ID1"


async def test_cancellation_sweeps_the_command_inside_the_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    started = asyncio.Event()

    async def handle(call: ProcessCall) -> ProcessResult:
        if call.argv[1] == "exec" and "timeout" in call.argv:
            started.set()
            await asyncio.sleep(3600)
        return sim._handle(call)

    sim.running()
    runner = ScriptedProcessRunner(handle)
    backend = DockerBackend(config, runner=runner, new_id=lambda: "ID1", assets=assets_dir())
    task = asyncio.ensure_future(backend.run("sleep 1000"))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert runner.calls[-1].argv[-1] == "ATROX_EXEC_ID=ID1"
    assert runner.calls[-1].argv[5:7] == ("bash", "-c")


async def test_stream_forwards_chunks_and_ends_with_the_result(
    config: SandboxConfig, sim: DockerSim
) -> None:
    async def handle(call: ProcessCall) -> ProcessResult:
        if call.argv[1] != "exec":
            return sim._handle(call)
        assert call.on_chunk is not None
        await call.on_chunk(OutputChunk("stdout", b"a"))
        await call.on_chunk(OutputChunk("stderr", b"b"))
        return ProcessResult(exit_code=0, stdout=b"a", stderr=b"b")

    sim.running()
    backend = DockerBackend(config, runner=ScriptedProcessRunner(handle), assets=assets_dir())

    events = [event async for event in backend.stream("cmd")]

    assert events == [
        OutputChunk("stdout", b"a"),
        OutputChunk("stderr", b"b"),
        ExecResult(exit_code=0, stdout=b"a", stderr=b"b"),
    ]


async def test_bad_arguments_are_refused_before_docker_is_called(
    config: SandboxConfig, sim: DockerSim
) -> None:
    backend = _backend(config, sim)
    bad_calls = [
        backend.run(""),
        backend.run("ls", cwd="../outside"),
        backend.run("ls", env={"A=B": "c"}),
        backend.run("ls", timeout_s=0),
        backend.run("ls", timeout_s=float("inf")),
        backend.start_job([]),
        backend.job_status(JobId("../../etc")),
        backend.job_output(JobId("job-1"), -1),
        backend.kill_job(JobId("a b")),
        backend.put_file("/etc/passwd", b""),
        backend.put_file(".", b""),
        backend.get_file("../x"),
    ]
    for call in bad_calls:
        with pytest.raises(SandboxError):
            await call
    assert sim.runner.calls == []


async def test_options_are_configurable(config: SandboxConfig, sim: DockerSim) -> None:
    options = DockerOptions(user="dev", shell=("sh", "-c"), docker="podman")
    config = config.model_copy(update={"default_timeout_s": 7.0, "max_output_bytes": 99})
    backend = DockerBackend(config, runner=sim.runner, options=options, assets=assets_dir())
    sim.running()

    await backend.run("x")

    argv = sim.execs[0].argv
    assert argv[:4] == ("podman", "exec", "--user", "dev")
    assert argv[-3:] == ("sh", "-c", "x")
    assert "7.000" in argv
    assert backend.container_name == "atrox-sandbox"


def test_each_workspace_gets_its_own_container_by_default(tmp_path: Path) -> None:
    one, two = tmp_path / "one", tmp_path / "two"
    one.mkdir()
    two.mkdir()
    name = container_name_for(SandboxConfig(workspace=one))

    assert re.fullmatch(r"atrox-sandbox-[0-9a-f]{10}", name)
    assert container_name_for(SandboxConfig(workspace=one / "." / "sub" / "..")) == name
    assert container_name_for(SandboxConfig(workspace=two)) != name
    assert container_name_for(SandboxConfig(workspace=one, container_name="mine")) == "mine"
    project = compose_project(SandboxConfig(workspace=one))
    assert (project.name, project.container_name) == (name, name)
    assert project.env["ATROX_CONTAINER_NAME"] == name


def test_limits_from_config_reach_compose(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=tmp_path, pids_limit=64, tmp_size="512m", cache_size="1g")
    env = compose_project(config).env
    assert (env["ATROX_PIDS_LIMIT"], env["ATROX_TMP_SIZE"], env["ATROX_CACHE_SIZE"]) == (
        "64",
        "512m",
        "1g",
    )


def test_images_are_pinned_by_digest() -> None:
    digest = r"@sha256:[0-9a-f]{64}"
    compose = (assets_dir() / "compose.yaml").read_text(encoding="utf-8")
    dockerfile = (assets_dir() / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"image: ubuntu/squid:\S+" + digest, compose)
    base = re.search(r"ARG BASE_IMAGE=(ubuntu:24\.04" + digest + ")", dockerfile)
    assert base is not None
    assert "${ATROX_BASE_IMAGE:-" + base.group(1) + "}" in compose


# --- jobs ------------------------------------------------------------------------------


async def test_start_job_runs_detached_under_a_job_marker(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"4242\n")
    backend = _backend(config, sim)

    job = await backend.start_job("make test", cwd="build", env={"CI": "1"})

    assert job == "job-ID1"
    argv = sim.execs[0].argv
    assert argv[:11] == (
        *EXEC_PREFIX,
        "--workdir",
        "/workspace/build",
        "--env",
        "CI=1",
        "--env",
        "ATROX_JOB_ID=job-ID1",
        "atrox-sandbox",
    )
    assert argv[11:13] == ("bash", "-c")
    assert "setsid" in argv[13]
    assert argv[14:] == (
        "atrox",
        "/workspace/.agent/jobs/job-ID1",
        "make test",
        "bash",
        "-o",
        "pipefail",
        "-c",
        "make test",
    )
    assert "timeout" not in argv


async def test_start_job_from_argument_vector_records_a_quoted_command(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"7\n")
    backend = _backend(config, sim)

    await backend.start_job(["python3", "train.py", "--name", "a b"])

    assert sim.execs[0].argv[14:] == (
        "python3 train.py --name 'a b'",
        "python3",
        "train.py",
        "--name",
        "a b",
    )


async def test_start_job_failures(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    sim.on_exec = lambda call: ProcessResult(exit_code=4)
    with pytest.raises(SandboxError, match="already exists"):
        await backend.start_job("x")
    sim.on_exec = lambda call: ProcessResult(exit_code=1, stderr=b"mkdir: Permission denied")
    with pytest.raises(SandboxError, match="Permission denied"):
        await backend.start_job("x")
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"")
    with pytest.raises(SandboxError, match="starting the job"):
        await backend.start_job("x")


async def test_job_status_is_read_from_the_container(config: SandboxConfig, sim: DockerSim) -> None:
    lines = {
        "job-a": b"job-a running - 4242 120\n",
        "job-b": b"job-b exited 3 4243 77\n",
        "job-c": b"job-c killed 137 4244 0\n",
        "job-d": b"job-d lost - - 5\n",
        "job-e": b"job-e missing - - 0\n",
    }
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=lines[call.argv[-1]])
    backend = _backend(config, sim)

    running = await backend.job_status(JobId("job-a"))
    assert (running.state, running.exit_code, running.pid, running.output_bytes) == (
        JobState.RUNNING,
        None,
        4242,
        120,
    )
    assert sim.execs[0].argv[-2:] == ("/workspace/.agent/jobs", "job-a")
    exited = await backend.job_status(JobId("job-b"))
    assert (exited.state, exited.exit_code, exited.done) == (JobState.EXITED, 3, True)
    assert (await backend.job_status(JobId("job-c"))).state is JobState.KILLED
    lost = await backend.job_status(JobId("job-d"))
    assert (lost.state, lost.pid, lost.exit_code) == (JobState.LOST, None, None)
    with pytest.raises(JobNotFound):
        await backend.job_status(JobId("job-e"))


@pytest.mark.parametrize(
    "output", [b"", b"nonsense\n", b"job-a flying - - 0\n", b"job-a exited x 1 2\n"]
)
async def test_malformed_job_status_is_a_sandbox_error(
    config: SandboxConfig, sim: DockerSim, output: bytes
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=output)
    with pytest.raises(SandboxError):
        await _backend(config, sim).job_status(JobId("job-a"))


async def test_list_jobs_rediscovers_jobs_from_a_new_backend(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(
        exit_code=0, stdout=b"job-b exited 0 12 3\njob-a running - 11 9\n"
    )

    jobs = await _backend(config, sim).list_jobs()

    assert [(job.job_id, job.state) for job in jobs] == [
        ("job-a", JobState.RUNNING),
        ("job-b", JobState.EXITED),
    ]
    assert sim.execs[0].argv[-1] == "/workspace/.agent/jobs"


async def test_job_output_reads_a_slice(config: SandboxConfig, sim: DockerSim) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"hello")
    backend = _backend(config, sim)

    output = await backend.job_output(JobId("job-a"), 10, max_bytes=5)

    assert (output.data, output.offset, output.next_offset) == (b"hello", 10, 15)
    assert sim.execs[0].argv[-3:] == ("/workspace/.agent/jobs/job-a/output", "11", "5")
    sim.on_exec = lambda call: ProcessResult(exit_code=3)
    with pytest.raises(JobNotFound):
        await backend.job_output(JobId("job-z"))


async def test_kill_job_kills_then_reports(config: SandboxConfig, sim: DockerSim) -> None:
    replies = iter([OK, ProcessResult(exit_code=0, stdout=b"job-a killed 137 9 0\n")])
    sim.on_exec = lambda call: next(replies)
    backend = _backend(config, sim)

    status = await backend.kill_job(JobId("job-a"))

    assert (status.state, status.exit_code) == (JobState.KILLED, 137)
    kill = sim.execs[0].argv
    assert kill[-3:] == ("/workspace/.agent/jobs/job-a", "job-a", "20")
    assert "kill -s TERM" in kill[7]
    assert "sweep" in kill[7]
    assert "grep" not in kill[7]  # builtins only: must work with no process slot left
    sim.on_exec = lambda call: ProcessResult(exit_code=3)
    with pytest.raises(JobNotFound):
        await backend.kill_job(JobId("job-z"))


async def test_wait_job_polls_on_the_injected_clock(config: SandboxConfig, sim: DockerSim) -> None:
    clock = FakeClock()
    sim.on_exec = lambda call: ProcessResult(
        exit_code=0,
        stdout=b"job-a exited 0 9 4\n" if clock.monotonic() >= 2 else b"job-a running - 9 0\n",
    )
    backend = _backend(config, sim, clock)

    waiter = asyncio.ensure_future(backend.wait_job(JobId("job-a"), 60))
    await clock.run_for(5)
    assert (await waiter).state is JobState.EXITED

    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"job-a running - 9 0\n")
    waiter = asyncio.ensure_future(backend.wait_job(JobId("job-a"), 3))
    await clock.run_for(10)
    assert (await waiter).state is JobState.RUNNING


# --- files -----------------------------------------------------------------------------


async def test_put_file_streams_the_data_through_stdin(
    config: SandboxConfig, sim: DockerSim
) -> None:
    backend = _backend(config, sim)

    await backend.put_file("dir/a file.txt", b"\x00\x01data")

    call = sim.execs[0]
    assert call.argv[:3] == ("docker", "exec", "--interactive")
    assert call.argv[-1] == "/workspace/dir/a file.txt"
    assert "a file.txt" not in call.argv[-3]  # the path is an argument, not script text
    assert call.stdin == b"\x00\x01data"
    sim.on_exec = lambda call: ProcessResult(exit_code=1, stderr=b"No space left on device")
    with pytest.raises(SandboxError, match="No space left"):
        await backend.put_file("x", b"")


async def test_get_file(config: SandboxConfig, sim: DockerSim) -> None:
    options = DockerOptions(max_file_bytes=4)
    backend = DockerBackend(config, runner=sim.runner, options=options, assets=assets_dir())
    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"\xffabc")

    assert await backend.get_file("/workspace/a.bin") == b"\xffabc"
    assert sim.execs[0].argv[-2:] == ("/workspace/a.bin", "5")

    sim.on_exec = lambda call: ProcessResult(exit_code=0, stdout=b"12345")
    with pytest.raises(SandboxError, match="larger than"):
        await backend.get_file("big.bin")
    sim.on_exec = lambda call: ProcessResult(exit_code=3)
    with pytest.raises(SandboxFileNotFound):
        await backend.get_file("nope")
    sim.on_exec = lambda call: ProcessResult(exit_code=1, stderr=b"Permission denied")
    with pytest.raises(SandboxError, match="Permission denied"):
        await backend.get_file("secret")


async def test_control_call_that_hangs_is_a_sandbox_error(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=-1, timed_out=True)
    with pytest.raises(SandboxError, match="did not answer"):
        await _backend(config, sim).list_jobs()


# --- configuration changes, protected paths, long commands (issues #23, #39) ------------


async def test_a_container_with_another_configuration_is_stopped_then_recreated(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.running(config="something-else")
    backend = _backend(config, sim)
    reasons: list[str | None] = []
    backend.subscribe(lambda old, new, reason: reasons.append(reason))

    await backend.ensure_running()

    verbs = [next(a for a in call if a in {"up", "stop"}) for call in sim.compose_calls]
    assert verbs == ["stop", "up"]
    assert "-" not in sim.compose_calls[0]  # the stop needs no generated override
    assert sim.compose_calls[1][-5:-3] == ("-f", "-")
    assert reasons == ["ensure_running", "recreated container (configuration changed)"]


async def test_changing_the_guardrails_mode_recreates_the_container(
    config: SandboxConfig, sim: DockerSim, tmp_path: Path
) -> None:
    (tmp_path / ".vscode").mkdir()
    on = DockerBackend(config, runner=sim.runner, assets=assets_dir())
    await on.ensure_running()
    first = sim.container_id
    volumes = sim.overrides[-1]["services"]["sandbox"]["volumes"]  # type: ignore[index]
    read_only = [volume["target"] for volume in volumes if volume["read_only"]]
    assert "/workspace/.vscode" in read_only

    off = DockerBackend(config, runner=sim.runner, assets=assets_dir(), protect_host_paths=False)
    await off.ensure_running()

    assert sim.container_id == first + 1
    assert "volumes" not in sim.overrides[-1]["services"]["sandbox"]  # type: ignore[index]
    # And the same mode again adopts the container.
    again = DockerBackend(config, runner=sim.runner, assets=assets_dir(), protect_host_paths=False)
    await again.ensure_running()
    assert sim.container_id == first + 1


async def test_put_file_to_a_protected_path_is_written_on_the_host(
    config: SandboxConfig, sim: DockerSim, tmp_path: Path
) -> None:
    backend = _backend(config, sim)

    await backend.put_file(".github/workflows/ci.yml", b"on: push\n")
    await backend.put_file("/workspace/.agent/MEMORY.md", b"# Memory\n")

    assert (tmp_path / ".github" / "workflows" / "ci.yml").read_bytes() == b"on: push\n"
    assert (tmp_path / ".agent" / "MEMORY.md").read_bytes() == b"# Memory\n"
    assert sim.runner.calls == []  # no container needed

    off = DockerBackend(config, runner=sim.runner, assets=assets_dir(), protect_host_paths=False)
    await off.put_file(".github/workflows/ci.yml", b"x")
    assert sim.execs[-1].argv[-1] == "/workspace/.github/workflows/ci.yml"


async def test_put_file_explains_a_read_only_mount_and_refuses_links_out(
    config: SandboxConfig, sim: DockerSim
) -> None:
    backend = _backend(config, sim)
    sim.on_exec = lambda call: ProcessResult(
        exit_code=1, stderr=b"mv: cannot move: Read-only file system\n"
    )
    with pytest.raises(SandboxError, match="read-only in the sandbox"):
        await backend.put_file("nested/.vscode/x", b"")
    probes = len(sim.probes)
    sim.on_exec = lambda call: ProcessResult(
        exit_code=5, stderr=b"atrox: a resolves to /etc/a, outside the workspace\n"
    )
    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.put_file("a", b"")
    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.get_file("a")
    assert len(sim.probes) == probes  # exit 5 is the script's own answer, not a docker failure
    assert "realpath -m" in sim.execs[-1].argv[-4]


async def test_a_long_command_is_staged_in_a_file(config: SandboxConfig, sim: DockerSim) -> None:
    backend = _backend(config, sim)
    script = "echo " + "x" * 40_000

    await backend.run(script)

    stage, run = sim.execs[-2], sim.execs[-1]
    assert stage.stdin == script.encode()
    path = stage.argv[-1]
    assert path.startswith("/tmp/.atrox-exec/")
    assert run.argv[-2:] == ("bash", path)
    assert sum(len(arg) for arg in run.argv) < 2000
    assert "ATROX_EXEC_ID=ID1" in run.argv

    long_argv = ["printf", "%s", "y" * 40_000]
    await backend.run(long_argv)
    assert sim.execs[-2].stdin == shlex.join(long_argv).encode()

    await backend.run("echo short")
    assert sim.execs[-1].argv[-1] == "echo short"


async def test_a_failed_staging_is_a_sandbox_error(config: SandboxConfig, sim: DockerSim) -> None:
    sim.on_exec = lambda call: ProcessResult(exit_code=1, stderr=b"No space left on device")
    with pytest.raises(SandboxError, match="No space left"):
        await _backend(config, sim).run("x" * 40_000)


async def test_reasons_for_starting_a_stopped_container(
    config: SandboxConfig, sim: DockerSim
) -> None:
    sim.running()
    sim.status = "exited"
    backend = _backend(config, sim)
    reasons: list[str | None] = []
    backend.subscribe(lambda old, new, reason: reasons.append(reason))
    await backend.ensure_running()
    assert reasons[-1] == "started existing container"
