"""Stored-session helpers, Docker checks, the sandbox operations and ``doctor``."""

import os
from pathlib import Path

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app import (
    AppPaths,
    CheckResult,
    CheckStatus,
    ServerProber,
    build_session,
    check_docker,
    find_session,
    fork_session,
    image_exists,
    latest_session,
    list_sessions,
    load_session,
    run_doctor,
    sandbox_down,
    sandbox_status,
    sandbox_up,
    workspace_key,
)
from atrox.app.testing import FakeDocker, fake_wiring, fixed_prober
from atrox.core import (
    AtroxConfig,
    IgnoredSetting,
    LoadedConfig,
    SandboxConfig,
    SandboxError,
    SessionError,
    SessionId,
)
from atrox.providers.fake import response
from atrox.providers.health import ModelInfo
from atrox.sandbox import ProcessResult, compose, container_name_for
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner

# --- stored sessions ------------------------------------------------------------------


async def _session(tmp_path: Path, workspace: Path, text: str = "Answer.") -> SessionId:
    session = build_session(
        make_config(tmp_path), workspace=workspace, wiring=fake_wiring(response(text)).wiring
    )
    async with session:
        await session.run("question")
    return session.session_id


async def test_sessions_are_listed_per_workspace_latest_first(tmp_path: Path) -> None:
    paths = AppPaths.from_config(make_config(tmp_path))
    assert list_sessions(paths) == ()
    assert latest_session(paths, tmp_path) is None
    here = make_workspace(tmp_path)
    there = tmp_path / "there"
    there.mkdir()
    first = await _session(tmp_path, here)
    second = await _session(tmp_path, here)
    other = await _session(tmp_path, there)
    # Make "last used" unambiguous whatever the file system's clock resolution.
    for age, session_id in enumerate((other, second, first)):
        os.utime(paths.sessions / f"{session_id}.jsonl", (1_000_000 - age, 1_000_000 - age))

    assert [s.session_id for s in list_sessions(paths)] == [other, second, first]
    mine = list_sessions(paths, workspace=here)
    assert [s.session_id for s in mine] == [second, first]
    assert mine[0].model == "qwen3-test"
    assert mine[0].workspace is not None
    assert workspace_key(mine[0].workspace) == workspace_key(here)
    assert mine[0].size_bytes > 0
    assert latest_session(paths, here) == second
    assert latest_session(paths, there) == other


async def test_a_damaged_session_file_does_not_hide_the_others(tmp_path: Path) -> None:
    paths = AppPaths.from_config(make_config(tmp_path))
    good = await _session(tmp_path, make_workspace(tmp_path))
    (paths.sessions / "ses_broken.jsonl").write_text("not json\n", encoding="utf-8")
    assert [s.session_id for s in list_sessions(paths)] == [good]


async def test_find_session_by_id_prefix_or_suffix(tmp_path: Path) -> None:
    paths = AppPaths.from_config(make_config(tmp_path))
    workspace = make_workspace(tmp_path)
    first = await _session(tmp_path, workspace)
    second = await _session(tmp_path, workspace)

    assert find_session(paths, first) == first
    assert find_session(paths, second[-6:]) == second
    with pytest.raises(SessionError, match="matches 2 sessions"):
        find_session(paths, "ses_")
    with pytest.raises(SessionError, match="no session matches"):
        find_session(paths, "nope")
    with pytest.raises(SessionError, match="no session matches"):
        find_session(paths, "")


async def test_fork_copies_the_first_messages_into_a_new_session(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    paths = AppPaths.from_config(config)
    workspace = make_workspace(tmp_path)
    source = await _session(tmp_path, workspace)

    forked = fork_session(paths, source, upto=1)

    assert forked.header.parent_session_id == source
    assert forked.header.session_id != source
    assert [m.role for m in forked.messages] == ["user"]
    assert [m.role for m in load_session(paths, source).messages] == ["user", "assistant"]
    with pytest.raises(SessionError, match="cannot fork"):
        fork_session(paths, source, upto=9)
    # A fork that never ran starts as a new session with a parent, not as a resumed one.
    session = build_session(
        config,
        workspace=workspace,
        resume=forked.header.session_id,
        wiring=fake_wiring(response("Another answer.")).wiring,
    )
    async with session:
        assert not session.resumed
        await session.run("and now?")
        assert [m.role for m in session.history] == ["user", "user", "assistant"]
    # Once it has run, continuing it is a resume.
    again = build_session(
        config, workspace=workspace, resume=forked.header.session_id, wiring=fake_wiring().wiring
    )
    async with again:
        assert again.resumed


# --- docker ---------------------------------------------------------------------------


async def test_check_docker_reports_versions() -> None:
    info = await check_docker(ScriptedProcessRunner(FakeDocker()))
    assert (info.server_version, info.compose_version) == ("29.9.3", "5.7.0")


async def test_check_docker_times_out_like_a_stopped_daemon() -> None:
    runner = ScriptedProcessRunner()
    runner.queue(ProcessResult(exit_code=-1, timed_out=True))
    with pytest.raises(SandboxError, match=r"daemon is not running \(no answer\)"):
        await check_docker(runner)


async def test_image_exists_asks_docker() -> None:
    config = SandboxConfig(image="atrox-sandbox:test")
    docker = FakeDocker(image=False)
    assert await image_exists(config, ScriptedProcessRunner(docker)) is False
    assert docker.commands[-1][:3] == ("docker", "image", "inspect")
    assert docker.commands[-1][-1] == "atrox-sandbox:test"
    assert await image_exists(config, ScriptedProcessRunner(FakeDocker())) is True


async def test_sandbox_up_status_down(tmp_path: Path) -> None:
    docker = FakeDocker()
    runner = ScriptedProcessRunner(docker)
    config = SandboxConfig(workspace=make_workspace(tmp_path))
    name = container_name_for(config)

    assert (await sandbox_status(config, runner)).status == "absent"
    info = await sandbox_up(config, runner, build=True)
    assert (info.name, info.running) == (name, True)
    up = next(argv for argv in docker.commands if "up" in argv)
    assert "--build" in up
    assert (await sandbox_status(config, runner)).running
    assert await sandbox_down(config, runner, remove_volumes=True) == name
    assert "--volumes" in docker.commands[-1]
    assert (await sandbox_status(config, runner)).status == "absent"


async def test_sandbox_operations_need_docker(tmp_path: Path) -> None:
    runner = ScriptedProcessRunner(FakeDocker(installed=False))
    config = SandboxConfig(workspace=make_workspace(tmp_path))
    for operation in (sandbox_up, sandbox_down, sandbox_status):
        with pytest.raises(SandboxError, match="not installed"):
            await operation(config, runner)


# --- doctor ---------------------------------------------------------------------------

GOOD_MODEL = ModelInfo(id="qwen3.8-27b", kind="llm", loaded=True, context_length=65_536)


def _by_name(results: tuple[CheckResult, ...]) -> dict[str, CheckResult]:
    return {result.name: result for result in results}


async def _doctor(  # noqa: PLR0913 - one keyword per thing a test may replace
    tmp_path: Path,
    *,
    docker: FakeDocker | None = None,
    config: AtroxConfig | None = None,
    loaded: bool = True,
    ignored: tuple[IgnoredSetting, ...] = (),
    prober: ServerProber | None = None,
    free: int = 100 * 1024**3,
    env: dict[str, str] | None = None,
) -> dict[str, CheckResult]:
    config = config if config is not None else make_config(tmp_path, provider={"model": None})
    results = await run_doctor(
        LoadedConfig(config=config, ignored=ignored) if loaded else None,
        workspace=make_workspace(tmp_path),
        config_error=None if loaded else "invalid configuration:\n  provider.kind: bad",
        # The user's home directory (skills) is an empty one of the test's.
        env=env or {"USERPROFILE": str(tmp_path), "HOME": str(tmp_path)},
        runner=ScriptedProcessRunner(docker if docker is not None else FakeDocker()),
        prober=prober if prober is not None else fixed_prober(GOOD_MODEL),
        free_bytes=lambda path: free,
    )
    return _by_name(results)


async def test_doctor_all_good(tmp_path: Path) -> None:
    results = await _doctor(tmp_path)
    assert list(results) == [
        "config",
        "workspace",
        "docker",
        "sandbox image",
        "sandbox container",
        "model server",
        "model",
        "gpu",
        "disk (atrox home)",
        "disk (workspace)",
        "memory",
        "instructions",
        "skills",
        "mcp",
        "snapshots",
        "audit log",
    ]
    assert {r.status for r in results.values()} == {CheckStatus.OK}
    assert results["docker"].detail == "daemon 29.9.3, compose 5.7.0"
    assert results["model"].detail == "qwen3.8-27b (profile qwen3, loaded, context 65536)"
    assert "absent (started on demand)" in results["sandbox container"].detail
    assert "not needed unless sandbox.gpu is on" in results["gpu"].detail


async def test_doctor_fails_a_workspace_too_deep_for_docker_desktop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    depth = len(make_workspace(tmp_path).resolve().parts) - 1
    # As if the workspace fitted but its guardrail mounts (2 deeper) did not.
    monkeypatch.setattr(compose, "mount_depth_limit", lambda workspace: depth + 1)
    results = await _doctor(tmp_path)
    mounts = results["sandbox mounts"]
    assert mounts.status is CheckStatus.FAIL
    assert "too deep for Docker Desktop" in mounts.detail
    assert ".agent/notes" in mounts.detail
    assert mounts.fix is not None
    assert "shorter path" in mounts.fix
    assert list(results).index("sandbox mounts") == list(results).index("sandbox container") + 1


async def test_doctor_reports_what_is_wrong_and_how_to_fix_it(tmp_path: Path) -> None:
    results = await _doctor(
        tmp_path,
        docker=FakeDocker(daemon=False),
        loaded=False,
        prober=fixed_prober(reachable=False, detail="ConnectError"),
        free=100 * 1024**2,
    )
    assert results["config"].status is CheckStatus.FAIL
    assert "provider.kind: bad" in results["config"].detail
    assert results["docker"].status is CheckStatus.FAIL
    assert "daemon is not running" in results["docker"].detail
    assert "sandbox image" not in results
    server = results["model server"]
    assert server.status is CheckStatus.FAIL
    assert server.fix is not None
    assert "lms server start" in server.fix
    assert results["disk (workspace)"].status is CheckStatus.FAIL


async def test_doctor_warnings(tmp_path: Path) -> None:
    ignored = (IgnoredSetting(key="guardrails.mode", source="p", reason="untrusted"),)
    small = ModelInfo(id="qwen3.8-27b", kind="llm", loaded=True, context_length=32_768)
    results = await _doctor(
        tmp_path,
        docker=FakeDocker(image=False),
        ignored=ignored,
        prober=fixed_prober(small),
        free=2 * 1024**3,
    )
    assert results["config"].status is CheckStatus.WARN
    assert "guardrails.mode" in results["config"].detail
    assert results["sandbox image"].status is CheckStatus.WARN
    assert results["sandbox image"].fix is not None
    assert "atrox sandbox up" in results["sandbox image"].fix
    assert results["model"].status is CheckStatus.WARN
    assert results["model"].fix is not None
    assert "sessions will use 32768" in results["model"].fix
    assert results["disk (atrox home)"].status is CheckStatus.WARN


async def test_doctor_model_problems(tmp_path: Path) -> None:
    none = await _doctor(tmp_path, prober=fixed_prober(ModelInfo(id="embed-x", kind="embeddings")))
    assert none["model"].status is CheckStatus.FAIL
    assert "no chat model" in none["model"].detail

    config = make_config(tmp_path, provider={"model": "missing"})
    unlisted = await _doctor(tmp_path, config=config)
    assert unlisted["model"].status is CheckStatus.WARN
    assert "'missing' is not listed" in unlisted["model"].detail

    config = make_config(tmp_path, provider={"model": None, "profile": "nonsense"})
    bad_profile = await _doctor(tmp_path, config=config)
    assert bad_profile["model"].status is CheckStatus.FAIL
    assert "unknown model profile" in bad_profile["model"].detail


async def test_doctor_host_backend_and_gpu(tmp_path: Path) -> None:
    def docker_with_gpu(call: ProcessCall) -> ProcessResult:
        if call.argv[0] == "nvidia-smi":
            return ProcessResult(exit_code=0, stdout=b"NVIDIA GeForce RTX 3090, 24576 MiB\n")
        return FakeDocker()(call)

    config = make_config(tmp_path, sandbox={"backend": "host"}, guardrails={"mode": "off"})
    results = _by_name(
        await run_doctor(
            LoadedConfig(config=config),
            workspace=make_workspace(tmp_path),
            env={},
            runner=ScriptedProcessRunner(docker_with_gpu),
            prober=fixed_prober(GOOD_MODEL),
            free_bytes=lambda path: 100 * 1024**3,
        )
    )
    assert "GUARDRAILS OFF" in results["config"].detail
    assert results["sandbox"].status is CheckStatus.WARN
    assert "without isolation" in results["sandbox"].detail
    assert "RTX 3090" in results["gpu"].detail

    # With the host backend a missing Docker is only a warning.
    missing = await _doctor(tmp_path, docker=FakeDocker(installed=False), config=config)
    assert missing["docker"].status is CheckStatus.WARN
    # A GPU that was asked for and is not there is a failure.
    wanted = await _doctor(tmp_path, config=make_config(tmp_path, sandbox={"gpu": True}))
    assert wanted["gpu"].status is CheckStatus.FAIL


async def test_doctor_checks_the_anthropic_key(tmp_path: Path) -> None:
    config = make_config(tmp_path, provider={"kind": "anthropic", "model": None})
    missing = await _doctor(tmp_path, config=config)
    assert missing["model server"].status is CheckStatus.FAIL
    assert "ANTHROPIC_API_KEY is not set" in missing["model server"].detail
    present = await _doctor(tmp_path, config=config, env={"ANTHROPIC_API_KEY": "k"})
    assert present["model server"].status is CheckStatus.OK
    assert "model" not in present


async def test_doctor_missing_workspace(tmp_path: Path) -> None:
    results = _by_name(
        await run_doctor(
            LoadedConfig(config=make_config(tmp_path)),
            workspace=tmp_path / "nowhere",
            env={},
            runner=ScriptedProcessRunner(FakeDocker()),
            prober=fixed_prober(GOOD_MODEL),
            free_bytes=lambda path: 100 * 1024**3,
        )
    )
    assert results["workspace"].status is CheckStatus.FAIL
