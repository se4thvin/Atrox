"""Integration tests against a real Docker daemon. Opt-in: ``pytest --run-docker``.

They build the sandbox image from ``sandbox/``, start containers under their own
names and compose projects (never the default ``atrox-sandbox``), and remove the
containers, networks and volumes afterwards. The image tag is kept as a build cache;
remove it with ``docker image rm atrox-sandbox:test``.

Needs network access: the image build downloads packages, and the package-install
and egress tests talk to PyPI and the npm registry.
"""

import asyncio
import shutil
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import (
    ContainerState,
    DockerBackend,
    ExecResult,
    JobState,
    OutputChunk,
    SandboxFileNotFound,
    compose_down,
    compose_status,
    compose_up,
)

pytestmark = pytest.mark.docker

IMAGE = "atrox-sandbox:test"
NAME = "atrox-sandbox-test"


def _config(workspace: Path, suffix: str = "", **settings: object) -> SandboxConfig:
    return SandboxConfig.model_validate(
        {"container_name": NAME + suffix, "image": IMAGE, "workspace": workspace, **settings}
    )


def _started(config: SandboxConfig) -> Iterator[SandboxConfig]:
    asyncio.run(compose_down(config, remove_volumes=True))
    try:
        asyncio.run(compose_up(config))
        yield config
    finally:
        asyncio.run(compose_down(config, remove_volumes=True))


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SandboxConfig]:
    """The plain sandbox: open network, no GPU. Builds the image on first use."""
    yield from _started(_config(tmp_path_factory.mktemp("workspace")))


@pytest.fixture
def backend(config: SandboxConfig) -> DockerBackend:
    return DockerBackend(config)


def _state(backend: DockerBackend) -> ContainerState:
    # A function call, so the type checker does not narrow the state across awaits.
    return backend.state


async def _pgrep(backend: DockerBackend, pattern: str) -> str:
    result = await backend.run(["pgrep", "-af", pattern])
    # pgrep also lists itself (its own command line contains the pattern).
    lines = [line for line in result.stdout_text.splitlines() if "pgrep" not in line]
    return "\n".join(lines)


# --- lifecycle ---------------------------------------------------------------------


async def test_adopts_the_running_container_and_reports_health(config: SandboxConfig) -> None:
    backend = DockerBackend(config)
    seen: list[tuple[ContainerState, ContainerState]] = []
    backend.subscribe(lambda old, new, reason: seen.append((old, new)))
    assert _state(backend) is ContainerState.ABSENT

    await backend.ensure_running()

    assert seen == [
        (ContainerState.ABSENT, ContainerState.CREATING),
        (ContainerState.CREATING, ContainerState.RUNNING),
    ]
    health = await backend.health()
    assert health.ok, health.detail
    assert (await compose_status(config)).running


async def test_stop_and_restart(tmp_path: Path) -> None:
    config = _config(tmp_path, "-lifecycle")
    backend = DockerBackend(config)
    try:
        assert not (await backend.health()).ok
        assert (await backend.run("echo up")).stdout_text == "up\n"
        await backend.stop()
        assert _state(backend) is ContainerState.STOPPED
        assert (await compose_status(config)).status == "exited"
        assert (await backend.run("echo again")).stdout_text == "again\n"
        assert _state(backend) is ContainerState.RUNNING
    finally:
        await compose_down(config, remove_volumes=True)
    assert not (await compose_status(config)).exists


async def test_default_container_is_per_workspace_and_gets_the_configured_limits(
    tmp_path: Path,
) -> None:
    config = SandboxConfig(workspace=tmp_path, image=IMAGE, pids_limit=300, tmp_size="64m")
    backend = DockerBackend(config)
    assert backend.container_name.startswith("atrox-sandbox-")
    assert backend.container_name not in {NAME, "atrox-sandbox"}
    try:
        assert (await backend.run("cat /sys/fs/cgroup/pids.max")).stdout_text == "300\n"
        size = await backend.run("df --output=size -B1M /tmp | tail -1")
        assert size.stdout_text.strip() == "64"
        assert (await compose_status(config)).name == backend.container_name
    finally:
        await compose_down(config, remove_volumes=True)


async def test_container_removed_behind_our_back_fails_then_recovers(tmp_path: Path) -> None:
    config = _config(tmp_path, "-gone")
    backend = DockerBackend(config)
    try:
        await backend.ensure_running()
        await compose_down(config)
        with pytest.raises(SandboxError, match="not available"):
            await backend.run("true")
        assert _state(backend) is ContainerState.FAILED
        assert (await backend.run("echo back")).ok
    finally:
        await compose_down(config, remove_volumes=True)


async def test_refuses_a_container_serving_another_workspace(
    config: SandboxConfig, tmp_path: Path
) -> None:
    other = DockerBackend(_config(tmp_path))
    with pytest.raises(SandboxError, match="another workspace"):
        await other.ensure_running()
    assert _state(other) is ContainerState.FAILED
    assert (await compose_status(config)).running


# --- hardening ---------------------------------------------------------------------


async def test_runs_as_non_root_without_capabilities(backend: DockerBackend) -> None:
    assert (await backend.run("id -u; id -un")).stdout_text.split() == ["1000", "atrox"]
    status = (await backend.run("cat /proc/self/status")).stdout_text
    fields = dict(line.split(":\t", 1) for line in status.splitlines() if ":\t" in line)
    for name in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"):
        assert int(fields[name], 16) == 0, name
    assert fields["NoNewPrivs"].strip() == "1"


async def test_root_filesystem_is_read_only_but_work_areas_are_writable(
    backend: DockerBackend,
) -> None:
    for path in ("/etc/x", "/usr/local/bin/x", "/home/atrox/x", "/x"):
        result = await backend.run(["touch", path])
        assert result.exit_code != 0, path
        assert "Read-only file system" in result.stderr_text
    for path in ("/workspace/x", "/tmp/x", "/home/atrox/.cache/x", "/home/atrox/.local/x"):
        assert (await backend.run(["touch", path])).ok, path
    # Compiled helpers and test binaries must be runnable from /tmp.
    script = "printf '#!/bin/sh\\necho ran\\n' > /tmp/run.sh && chmod +x /tmp/run.sh && /tmp/run.sh"
    assert (await backend.run(script)).stdout_text == "ran\n"


async def test_system_packages_cannot_be_installed(backend: DockerBackend) -> None:
    result = await backend.run("apt-get install -y nano")
    assert result.exit_code != 0
    assert (await backend.run("command -v sudo")).exit_code != 0


async def test_toolchain_is_present(backend: DockerBackend) -> None:
    tools = "python3 pip node npm gcc g++ make cmake git curl wget jq rg unzip ffmpeg"
    result = await backend.run(f"for t in {tools}; do command -v $t >/dev/null || echo $t; done")
    assert result.stdout_text == ""
    assert (await backend.run("python3 -m venv /tmp/venv && /tmp/venv/bin/python -V")).ok


async def test_user_level_package_installs_work(backend: DockerBackend) -> None:
    pip = await backend.run("pip install --user --no-input cowsay", timeout_s=300)
    assert pip.ok, pip.stderr_text
    assert (await backend.run("python3 -c 'import cowsay' && command -v cowsay")).ok
    plain = await backend.run("pip install --no-input six", timeout_s=300)
    assert plain.ok, plain.stderr_text

    npm = await backend.run("npm install -g is-odd", timeout_s=300)
    assert npm.ok, npm.stderr_text
    module = "process.env.NPM_CONFIG_PREFIX + '/lib/node_modules/is-odd'"
    check = await backend.run(["node", "-e", f"console.log(require({module})(3))"])
    assert check.stdout_text == "true\n", check.stderr_text


# --- commands ----------------------------------------------------------------------


async def test_run_passes_cwd_env_stdin_and_exit_code(backend: DockerBackend) -> None:
    await backend.run("mkdir -p sub")
    result = await backend.run(
        'pwd; echo "$GREETING"; cat; echo oops >&2; exit 7',
        cwd="sub",
        env={"GREETING": "hello world; $(id)"},
        stdin=b"from stdin\n",
    )
    assert result.stdout_text == "/workspace/sub\nhello world; $(id)\nfrom stdin\n"
    assert result.stderr_text == "oops\n"
    assert (result.exit_code, result.timed_out, result.ok) == (7, False, False)


async def test_argument_vector_runs_without_a_shell(backend: DockerBackend) -> None:
    result = await backend.run(["printf", "%s|", "a b", "$HOME", "; id"])
    assert result.stdout_text == "a b|$HOME|; id|"


async def test_missing_cwd_is_a_command_failure_not_a_backend_failure(
    backend: DockerBackend,
) -> None:
    result = await backend.run("true", cwd="does/not/exist")
    assert result.exit_code != 0
    assert _state(backend) is ContainerState.RUNNING


async def test_timeout_kills_the_processes_inside_the_container(backend: DockerBackend) -> None:
    result = await backend.run("echo started; sleep 31001 & sleep 31001", timeout_s=1.5)

    assert result.timed_out
    assert result.exit_code == 124
    assert result.stdout_text == "started\n"
    assert 1.5 <= result.duration_s < 10
    assert await _pgrep(backend, "sleep 31001") == ""


async def test_timeout_also_kills_children_that_left_the_process_group(
    backend: DockerBackend,
) -> None:
    result = await backend.run("setsid sleep 31002 & sleep 0.2; exec sleep 31002", timeout_s=1.5)

    assert result.timed_out
    assert await _pgrep(backend, "sleep 31002") == ""


async def test_command_ignoring_sigterm_is_killed(backend: DockerBackend) -> None:
    result = await backend.run("trap '' TERM; sleep 31003; sleep 31003", timeout_s=1)

    assert result.timed_out
    assert result.duration_s < 12
    assert await _pgrep(backend, "sleep 31003") == ""


async def test_cancellation_kills_the_command_inside_the_container(
    backend: DockerBackend,
) -> None:
    task = asyncio.ensure_future(backend.run("sleep 31004", timeout_s=120))
    for _ in range(50):
        if await _pgrep(backend, "sleep 31004"):
            break
        await asyncio.sleep(0.1)
    else:
        pytest.fail("the command never started")

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert await _pgrep(backend, "sleep 31004") == ""


async def test_command_that_leaves_a_background_process_returns_promptly(
    backend: DockerBackend,
) -> None:
    result = await backend.run("sleep 31007 & echo launched", timeout_s=60)

    assert (result.exit_code, result.timed_out) == (0, False)
    assert result.stdout_text == "launched\n"
    assert result.duration_s < 20
    # As after any shell command, what it deliberately left running stays up.
    assert await _pgrep(backend, "sleep 31007") != ""
    await backend.run("pkill -f 'sleep 31007'")


async def test_stream_yields_chunks_as_they_arrive_then_the_result(
    backend: DockerBackend,
) -> None:
    events = [
        event
        async for event in backend.stream(
            "for i in 1 2 3; do echo out$i; sleep 0.3; done; echo err >&2"
        )
    ]

    chunks = [event for event in events[:-1] if isinstance(event, OutputChunk)]
    assert len(chunks) == len(events) - 1
    assert len([chunk for chunk in chunks if chunk.stream == "stdout"]) >= 2
    final = events[-1]
    assert isinstance(final, ExecResult)
    assert final.stdout_text == "out1\nout2\nout3\n"
    assert final.stderr_text == "err\n"


async def test_closing_a_stream_early_kills_the_command(backend: DockerBackend) -> None:
    stream = backend.stream("echo first; sleep 31005", timeout_s=120)
    first = await anext(stream)
    assert first == OutputChunk("stdout", b"first\n")
    await stream.aclose()

    assert await _pgrep(backend, "sleep 31005") == ""


# --- files -------------------------------------------------------------------------


async def test_files_round_trip_and_land_in_the_host_workspace(
    backend: DockerBackend, config: SandboxConfig
) -> None:
    payload = bytes(range(256)) * 300
    await backend.put_file("data/blob.bin", payload)

    assert await backend.get_file("/workspace/data/blob.bin") == payload
    assert config.workspace is not None
    assert (config.workspace / "data" / "blob.bin").read_bytes() == payload
    owner = await backend.run("stat -c %U data/blob.bin; ls data")
    assert owner.stdout_text.splitlines()[1:] == ["blob.bin"]

    (config.workspace / "from_host.txt").write_text("hi", encoding="utf-8")
    assert await backend.get_file("from_host.txt") == b"hi"
    with pytest.raises(SandboxFileNotFound):
        await backend.get_file("nope.txt")
    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.get_file("../etc/passwd")


# --- jobs --------------------------------------------------------------------------


async def test_job_survives_a_new_backend_instance(config: SandboxConfig) -> None:
    first = DockerBackend(config)
    await first.run("mkdir -p jobdir")
    job = await first.start_job(
        'for i in $(seq 1 30); do echo "line $i $TAG"; sleep 0.1; done; echo done >&2; exit 3',
        cwd="jobdir",
        env={"TAG": "t"},
    )
    started = await first.job_status(job)
    assert started.state is JobState.RUNNING
    assert started.pid is not None
    del first

    # A new backend object (as after a harness restart) knows nothing but the id.
    second = DockerBackend(config)
    assert job in [status.job_id for status in await second.list_jobs()]
    assert (await second.wait_job(job, 0.2)).state is JobState.RUNNING
    final = await second.wait_job(job, 30)

    assert (final.state, final.exit_code) == (JobState.EXITED, 3)
    output = await second.job_output(job)
    lines = output.text.splitlines()
    assert lines[0] == "line 1 t"
    assert lines[-1] == "done"
    assert len(lines) == 31
    assert output.next_offset == final.output_bytes
    tail = await second.job_output(job, output.next_offset - 5, max_bytes=100)
    assert tail.data == b"done\n"
    head = await second.job_output(job, 0, max_bytes=4)
    assert (head.data, head.next_offset) == (b"line", 4)
    assert config.workspace is not None
    assert (config.workspace / ".agent" / "jobs" / job / "exit_code").read_text().strip() == "3"


async def test_kill_job_stops_everything_it_started(backend: DockerBackend) -> None:
    job = await backend.start_job("sleep 31006 & setsid sleep 31006 & sleep 31006")
    assert (await backend.job_status(job)).state is JobState.RUNNING

    killed = await backend.kill_job(job)

    assert killed.state is JobState.KILLED
    assert killed.exit_code == 137
    assert await _pgrep(backend, "sleep 31006") == ""
    assert (await backend.kill_job(job)).state is JobState.KILLED


async def test_job_started_from_an_argument_vector(backend: DockerBackend) -> None:
    job = await backend.start_job(["sh", "-c", "echo $0", "hello there"])
    final = await backend.wait_job(job, 20)
    assert (final.state, final.exit_code) == (JobState.EXITED, 0)
    assert (await backend.job_output(job)).text == "hello there\n"


# --- GPU and egress overrides --------------------------------------------------------


async def test_gpu_is_visible_only_with_the_gpu_override(
    backend: DockerBackend, tmp_path: Path
) -> None:
    if shutil.which("nvidia-smi") is None:
        pytest.skip("no NVIDIA GPU on this host")
    assert (await backend.run("nvidia-smi -L")).exit_code != 0

    gpu_config = _config(tmp_path, "-gpu", gpu=True)
    gpu = DockerBackend(gpu_config)
    try:
        result = await gpu.run("nvidia-smi -L")
        assert result.ok, result.stderr_text
        assert "GPU 0" in result.stdout_text
        assert (await gpu.run("id -u")).stdout_text == "1000\n"
        assert (await gpu.run("touch /etc/x")).exit_code != 0
    finally:
        await compose_down(gpu_config, remove_volumes=True)


async def test_egress_proxy_allows_only_the_allowlist(tmp_path: Path) -> None:
    egress_config = _config(tmp_path, "-egress", network="allowlist")
    backend = DockerBackend(egress_config)
    code = "curl -sS -o /dev/null -m 20 -w '%{http_code}' "
    try:
        allowed = await backend.run(code + "https://pypi.org/simple/pip/", timeout_s=60)
        assert allowed.stdout_text == "200", allowed.stderr_text

        denied = await backend.run(code + "https://example.com/", timeout_s=60)
        assert denied.exit_code != 0
        assert "403" in denied.stderr_text

        for url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/",
            "http://[::1]/",
        ):
            blocked = await backend.run(code + url, timeout_s=60)
            assert blocked.stdout_text == "403", url

        # Without the proxy there is no way out at all.
        direct = await backend.run(
            code + "--noproxy '*' https://pypi.org/simple/pip/", timeout_s=60
        )
        assert direct.exit_code != 0
        pip = await backend.run("pip install --user --no-input cowsay", timeout_s=300)
        assert pip.ok, pip.stderr_text
    finally:
        await compose_down(egress_config, remove_volumes=True)


# --- resource limits and self-inflicted damage ---------------------------------------

_CGROUP = "/sys/fs/cgroup"


async def _works_again(backend: DockerBackend) -> None:
    """The call right after the damage may report it; the one after must work."""
    try:
        first = await backend.run("echo ok")
    except SandboxError:
        assert _state(backend) is ContainerState.FAILED
        first = await backend.run("echo ok")
    assert first.stdout_text == "ok\n"
    assert (await backend.health()).ok
    used = await backend.run(f"cat {_CGROUP}/pids.current")
    assert int(used.stdout_text) < 20


async def test_memory_and_cpu_limits_are_enforced(tmp_path: Path) -> None:
    config = _config(tmp_path, "-limits", memory_limit="256m", cpus=1.0, tmp_size="64m")
    backend = DockerBackend(config)
    try:
        limits = await backend.run(
            f"cat {_CGROUP}/memory.max {_CGROUP}/memory.swap.max {_CGROUP}/cpu.max"
        )
        assert limits.stdout_text.splitlines() == [str(256 * 1024 * 1024), "0", "100000 100000"]

        # 600 MiB of touched memory in a 256 MiB container: killed, not served.
        code = "x = b'x' * (600 * 1024 * 1024); print(len(x))"
        greedy = await backend.run(["python3", "-c", code])
        assert (greedy.exit_code, greedy.timed_out, greedy.stdout_text) == (137, False, "")

        fill = await backend.run("head -c 600M /dev/zero > /tmp/fill; echo status=$?")
        assert "status=0" not in fill.stdout_text
        assert (await backend.run("rm -f /tmp/fill; echo alive")).stdout_text == "alive\n"
        assert _state(backend) is ContainerState.RUNNING
    finally:
        await compose_down(config, remove_volumes=True)


async def test_container_wedged_by_memory_is_restarted(tmp_path: Path) -> None:
    # A tmpfs larger than the memory limit can be filled until nothing can run.
    config = _config(tmp_path, "-wedge", memory_limit="128m", tmp_size="1g")
    backend = DockerBackend(config)
    try:
        with suppress(SandboxError):
            await backend.run("head -c 600M /dev/zero > /tmp/fill", timeout_s=60)
        await _works_again(backend)
        assert (await backend.run("ls /tmp")).stdout_text == ""
    finally:
        await compose_down(config, remove_volumes=True)


async def test_default_limits_are_finite(backend: DockerBackend) -> None:
    limits = await backend.run(f"cat {_CGROUP}/memory.max {_CGROUP}/cpu.max")
    memory, cpu = limits.stdout_text.splitlines()
    assert memory == str(8 * 1024**3)
    assert not cpu.startswith("max")


async def test_agent_cannot_stop_the_container(
    backend: DockerBackend, config: SandboxConfig
) -> None:
    owners = await backend.run("ps -o user= -p 1; ps -o user= -C sleep")
    assert set(owners.stdout_text.split()) == {"nobody"}
    await backend.run("echo keep > /tmp/keep")

    attacks = ("kill -9 -1", "pkill sleep", "killall -9 sleep", "pkill -9 -u atrox", "kill -9 1")
    for attack in attacks:
        await backend.run(attack, timeout_s=20)
        assert (await compose_status(config)).running, attack

    assert (await backend.run("cat /tmp/keep")).stdout_text == "keep\n"
    assert _state(backend) is ContainerState.RUNNING
    assert (await backend.health()).ok


async def test_forged_docker_errors_are_ordinary_command_results(backend: DockerBackend) -> None:
    forged = await backend.run(
        "echo 'Error response from daemon: No such container: x' >&2; exit 1"
    )
    assert (forged.exit_code, forged.ok) == (1, False)
    assert "No such container" in forged.stderr_text
    refused = await backend.run("echo 'Cannot connect to the Docker daemon' >&2; exit 125")
    assert refused.exit_code == 125
    assert (await backend.run("echo 'OCI runtime exec failed: x'; exit 127")).exit_code == 127
    assert (await backend.run("exit 126")).exit_code == 126
    assert _state(backend) is ContainerState.RUNNING


async def test_reserved_marker_variables_cannot_be_set(backend: DockerBackend) -> None:
    with pytest.raises(SandboxError, match="reserved"):
        await backend.run("true", env={"ATROX_EXEC_ID": "spoof"})


async def test_fork_bomb_is_recovered_from(tmp_path: Path) -> None:
    config = _config(tmp_path, "-bomb", pids_limit=120)
    backend = DockerBackend(config)
    bomb = "bomb(){ bomb|bomb& }; bomb; sleep 3"
    try:
        # A bomb that "finishes": the command returns, its children keep the
        # process table full.
        with suppress(SandboxError):
            await backend.run(bomb, timeout_s=30)
        await _works_again(backend)

        # A bomb that is still the running command when its timeout fires.
        with suppress(SandboxError):
            await backend.run(bomb + "; sleep 100", timeout_s=4)
        await _works_again(backend)
        assert await _pgrep(backend, "bomb") == ""
    finally:
        await compose_down(config, remove_volumes=True)
