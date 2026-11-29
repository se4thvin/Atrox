"""``atrox goal resume --all`` and ``atrox gc`` end to end over a scripted model."""

import asyncio
import json
import os
import time
from pathlib import Path

import pytest
from cli_fixtures import Cli, call

from atrox.app.goalctl import goals_root
from atrox.app.paths import AppPaths
from atrox.app.testing import fake_wiring
from atrox.cli.args import parse
from atrox.core import AtroxConfig, FileLock, GoalId, ProviderUnavailable, SystemClock
from atrox.goals import GoalControl, GoalStore
from atrox.providers.fake import Fail, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall

SCRIPT = "#!/bin/bash\ntest -f done.txt\n"


def passing(call: FakeCall) -> ExecResult:
    del call
    return ExecResult(exit_code=0, stdout=b"all good\n")


def claiming_cli(tmp_path: Path) -> Cli:
    fakes = fake_wiring(
        response(tool_calls=[call("goal_complete", summary="done.txt exists")]),
        response("Done."),
        shell=passing,
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    (cli.workspace / "check.sh").write_text(SCRIPT, encoding="utf-8")
    return cli


def store_of(cli: Cli) -> GoalStore:
    config = AtroxConfig.model_validate({"paths": {"home": str(cli.home)}})
    workspace = cli.workspace.resolve()
    return GoalStore(goals_root(AppPaths.from_config(config), workspace), workspace)


def new_active_goal(cli: Cli) -> GoalId:
    """A goal that is active but has no supervisor (as after a crash or a reboot)."""
    code = cli(
        "goal",
        "new",
        "--objective",
        "Create done.txt",
        "--criterion",
        "it exists",
        "--verify",
        "check.sh",
    )
    assert code == 0, cli.err
    store = store_of(cli)
    goal = store.ids()[-1]
    asyncio.run(GoalControl(store, clock=SystemClock()).activate(goal))
    return goal


def test_resume_all_parses() -> None:
    invocation = parse(["goal", "resume", "--all", "--all-workspaces", "--rescan", "5m"])
    assert invocation.command == "goal.resume"
    options = invocation.goal
    assert options is not None
    assert (options.all_goals, options.all_workspaces, options.rescan) == (True, True, "5m")
    assert options.goal is None
    gc = parse(["gc", "--dry-run", "--json"])
    assert gc.command == "gc"
    assert gc.dry_run
    assert gc.as_json


def test_resume_all_takes_up_every_goal_nobody_runs(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    assert cli("goal", "resume", "--all") == 0, cli.err
    assert f"{goal}: started (active)" in cli.out
    assert f"{goal}: ended (completed)" in cli.out
    assert cli("goal", "resume", "--all") == 0
    assert "no goal to take up" in cli.out


def test_resume_all_skips_a_goal_another_process_runs(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    store = store_of(cli)
    with FileLock(store.home(goal) / "run.lock"):
        assert cli("goal", "resume", "--all") == 0, cli.err
    assert "already running in another process" in cli.out
    assert store.load_record(goal).state.value == "active"


def test_resume_all_finds_the_goals_of_every_workspace(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    assert (store_of(cli).root / "workspace.json").is_file()
    (tmp_path / "elsewhere").mkdir()
    elsewhere = Cli(
        tmp_path / "elsewhere", wiring=cli.wiring, env={"ATROX_PATHS__HOME": str(cli.home)}
    )
    assert elsewhere("goal", "resume", "--all") == 0
    assert "no goal to take up" in elsewhere.out
    assert elsewhere("goal", "resume", "--all", "--all-workspaces") == 0, elsewhere.err
    assert f"{goal}: ended (completed)" in elsewhere.out


def test_resume_all_refuses_mixed_options(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    assert cli("goal", "resume", "--all", "goal_01") == 1
    assert "no goal id" in cli.err
    assert cli("goal", "resume", "goal_01", "--rescan", "5m") == 1
    assert cli("goal", "resume", "--all", "--rescan", "0") == 1
    assert "at least 1s" in cli.err


def test_status_names_the_running_supervisor(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    store = store_of(cli)
    with FileLock(store.home(goal) / "run.lock"):
        store.write_owner(goal, "2026-01-01T00:00:00Z")
        assert cli("goal", "status", goal) == 0, cli.err
        assert "run by    process" in cli.out
        assert cli("goal", "status", goal, "--json") == 0
        assert json.loads(cli.out)["owner"]["since"] == "2026-01-01T00:00:00Z"


@pytest.mark.parametrize("dry_run", [True, False])
def test_gc_removes_old_traces(tmp_path: Path, dry_run: bool) -> None:
    cli = claiming_cli(tmp_path)
    cli.env["ATROX_HYGIENE__TRACES_MAX_AGE_DAYS"] = "1"
    trace = cli.home / "traces" / "ses_01JDV5Q8K0000000000000000A.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text("{}\n")
    old = time.time() - 5 * 86_400
    os.utime(trace, (old, old))
    args = ["gc", "--json", *(["--dry-run"] if dry_run else [])]
    assert cli(*args) == 0, cli.err
    report = json.loads(cli.out)
    assert report["dry_run"] is dry_run
    assert [Path(item["path"]).name for item in report["removed"]] == [trace.name]
    assert trace.exists() is dry_run
    assert cli("gc") == 0
    assert ("trace" in cli.out) is dry_run or "nothing to clean up" in cli.out


def outage_cli(tmp_path: Path, **env: str) -> Cli:
    fakes = fake_wiring([Fail(ProviderUnavailable("connection refused"))], response("All done."))
    return Cli(tmp_path, wiring=fakes.wiring, env=env)


def test_a_headless_run_waits_for_the_model_server_when_asked(tmp_path: Path) -> None:
    cli = outage_cli(
        tmp_path,
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="60",
        ATROX_WATCHDOG__FIRST_WAIT_S="0.01",
    )
    assert cli("-p", "do it", "--format", "jsonl") == 0, cli.err
    events = cli.events()
    codes = [e["code"] for e in events if e["type"] == "warning"]
    assert "model.waiting" in codes
    assert "model.back" in codes
    ended = [e["reason"] for e in events if e["type"] == "turn.ended"]
    assert ended == ["provider_unavailable", "completed"]


def test_by_default_a_headless_run_does_not_wait(tmp_path: Path) -> None:
    cli = outage_cli(tmp_path)
    assert cli("-p", "do it", "--format", "jsonl") != 0
    codes = [e.get("code") for e in cli.events() if e["type"] == "warning"]
    assert "model.waiting" not in codes
