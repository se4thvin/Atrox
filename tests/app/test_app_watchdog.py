"""The restart command of ``[watchdog]``: never by default, once per cool-down, audited."""

from pathlib import Path

import pytest
from app_fixtures import make_config

from atrox.app.goalctl import supervisor_settings
from atrox.app.session import Wiring
from atrox.app.watchdogctl import (
    RESTART_RULE_ID,
    CommandRestarter,
    InfrastructureCheck,
    model_watchdog,
    restarter_for,
)
from atrox.core import FakeClock, FileLock, SandboxError, load_config
from atrox.goals import MODEL_DOWN
from atrox.providers.health import ServerProbe
from atrox.safety import AuditLog
from atrox.sandbox import ProcessResult
from atrox.sandbox.fake import ScriptedProcessRunner

COMMAND = ("lms", "load", "qwen3")


def restarter(tmp_path: Path, runner: ScriptedProcessRunner, clock: FakeClock) -> CommandRestarter:
    return CommandRestarter(
        command=COMMAND,
        directory=tmp_path / "home" / "watchdog",
        clock=clock,
        runner=runner,
        timeout_s=60,
        cooldown_s=600,
        audit=AuditLog(tmp_path / "home" / "audit", clock=clock),
    )


def test_nothing_is_run_unless_the_user_configured_a_command(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    assert config.watchdog.restart_command == ()
    assert restarter_for(config, FakeClock()) is None
    configured = make_config(tmp_path, watchdog={"restart_command": list(COMMAND)})
    found = restarter_for(configured, FakeClock())
    assert found is not None
    assert found.command == COMMAND


def test_a_project_file_cannot_set_the_restart_command(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (project / ".atrox").mkdir(parents=True)
    (project / ".atrox" / "config.toml").write_text(
        '[watchdog]\nrestart_command = ["rm", "-rf", "/"]\n[hygiene]\nspill_max_age_days = 0\n'
    )
    loaded = load_config(
        project_dir=project,
        user_config=tmp_path / "none.toml",
        env={},
        project_trusted=True,
    )
    assert loaded.config.watchdog.restart_command == ()
    assert loaded.config.hygiene.spill_max_age_days == 14
    assert {item.key for item in loaded.ignored} >= {
        "watchdog.restart_command",
        "hygiene.spill_max_age_days",
    }


def test_empty_arguments_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="restart_command"):
        make_config(tmp_path, watchdog={"restart_command": ["lms", ""]})


def test_the_supervisor_paces_itself_by_the_watchdog_section(tmp_path: Path) -> None:
    config = make_config(tmp_path, watchdog={"first_wait_s": 3, "max_wait_s": 9, "max_restarts": 1})
    settings = supervisor_settings(config)
    assert (settings.error_backoff_s, settings.max_backoff_s, settings.max_restarts) == (3, 9, 1)


async def test_runs_once_then_waits_out_the_cool_down(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = ScriptedProcessRunner()
    runner.queue(ProcessResult(exit_code=0, stdout=b"Model loaded\n"))
    restart = restarter(tmp_path, runner, clock)
    first = await restart.restart(f"{MODEL_DOWN}: refused")
    assert (first.ran, first.ok) == (True, True)
    assert "Model loaded" in first.detail
    assert runner.calls[0].argv == COMMAND
    second = await restart.restart("again")
    assert not second.ran
    assert "cool-down" in second.detail
    clock.advance(601)
    third = await restart.restart("later")
    assert third.ran
    assert len(runner.calls) == 2
    records = list(AuditLog(tmp_path / "home" / "audit", clock=clock).records())
    assert [r.action for r in records] == [RESTART_RULE_ID, RESTART_RULE_ID]
    assert records[0].details["command"] == list(COMMAND)


async def test_another_process_restarting_means_no_restart_here(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = ScriptedProcessRunner()
    restart = restarter(tmp_path, runner, clock)
    with FileLock(tmp_path / "home" / "watchdog" / "restart.lock"):
        answer = await restart.restart("down")
    assert not answer.ran
    assert "another" in answer.detail
    assert runner.calls == []


async def test_failures_of_the_command_are_results(tmp_path: Path) -> None:
    clock = FakeClock()
    runner = ScriptedProcessRunner()
    runner.queue(
        ProcessResult(exit_code=3, stderr=b"no such model"),
    )
    restart = restarter(tmp_path, runner, clock)
    failed = await restart.restart("down")
    assert (failed.ran, failed.ok) == (True, False)
    assert "exit 3" in failed.detail
    assert "no such model" in failed.detail
    clock.advance(700)
    runner.queue(ProcessResult(exit_code=-1, timed_out=True))
    slow = await restart.restart("down")
    assert not slow.ok
    assert "timed out" in slow.detail
    clock.advance(700)
    runner.queue(SandboxError("lms: not found"))
    missing = await restart.restart("down")
    assert (missing.ran, missing.ok) == (True, False)
    assert "could not start lms" in missing.detail


async def test_health_says_when_the_model_server_is_away(tmp_path: Path) -> None:
    config = make_config(tmp_path, sandbox={"backend": "host"})

    async def down(_: object) -> ServerProbe:
        return ServerProbe(url="x", reachable=False, detail="connection refused")

    async def up(_: object) -> ServerProbe:
        return ServerProbe(url="x", reachable=True)

    away = InfrastructureCheck(config, {}, Wiring(prober=down))
    problem = await away.check()
    assert problem is not None
    assert problem.startswith(MODEL_DOWN)
    assert await away.check(model=False) is None
    assert await InfrastructureCheck(config, {}, Wiring(prober=up)).check() is None
    watchdog = model_watchdog(config, FakeClock(), env={}, wiring=Wiring(prober=up))
    assert watchdog.settings.first_wait_s == config.watchdog.first_wait_s
