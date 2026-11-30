"""``atrox goal resume --all`` and ``atrox gc`` end to end over a scripted model."""

import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from cli_fixtures import Cli, call

from atrox.app.goalctl import goals_root
from atrox.app.paths import AppPaths
from atrox.app.testing import fake_wiring
from atrox.cli.args import parse
from atrox.cli.headless import EXIT_STOPPED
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


def test_resume_all_takes_up_the_goals_of_every_workspace(tmp_path: Path) -> None:
    """The README's login command, run from anywhere, finds every goal (#117)."""
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    assert (store_of(cli).root / "workspace.json").is_file()
    (tmp_path / "elsewhere").mkdir()
    elsewhere = Cli(
        tmp_path / "elsewhere", wiring=cli.wiring, env={"ATROX_PATHS__HOME": str(cli.home)}
    )
    assert elsewhere("goal", "resume", "--all") == 0, elsewhere.err
    assert f"{goal}: ended (completed)" in elsewhere.out
    assert elsewhere("goal", "resume", "--all") == 0
    assert "no goal to take up in 2 workspaces" in elsewhere.out


def test_resume_all_with_this_workspace_keeps_to_it_and_names_the_others(
    tmp_path: Path,
) -> None:
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    (tmp_path / "elsewhere").mkdir()
    elsewhere = Cli(
        tmp_path / "elsewhere", wiring=cli.wiring, env={"ATROX_PATHS__HOME": str(cli.home)}
    )
    assert elsewhere("goal", "resume", "--all", "--this-workspace") == 0, elsewhere.err
    assert "no goal to take up in" in elsewhere.out
    assert "1 runnable goal in other workspaces" in elsewhere.out
    assert store_of(cli).load_record(goal).state.value == "active"  # not taken up
    # --all-workspaces, which older service files pass, is what --all does anyway.
    assert elsewhere("goal", "resume", "--all", "--all-workspaces") == 0, elsewhere.err
    assert f"{goal}: ended (completed)" in elsewhere.out


def test_resume_all_refuses_mixed_options(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    assert cli("goal", "resume", "--all", "goal_01") == 1
    assert "no goal id" in cli.err
    assert cli("goal", "resume", "goal_01", "--rescan", "5m") == 1
    assert cli("goal", "resume", "--all", "--rescan", "0") == 1
    assert "at least 1s" in cli.err
    assert cli("goal", "resume", "goal_01", "--this-workspace") == 1
    assert cli("goal", "resume", "--all", "--this-workspace", "--all-workspaces") == 1
    assert "exclude each other" in cli.err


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


def test_a_carried_on_turn_has_one_end_per_turn_and_names_the_turn_it_continues(
    tmp_path: Path,
) -> None:
    # Issue #120: the stream shape a consumer can rely on after a watchdog recovery.
    cli = outage_cli(
        tmp_path,
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="60",
        ATROX_WATCHDOG__FIRST_WAIT_S="0.01",
    )
    assert cli("-p", "do it", "--format", "jsonl") == 0, cli.err
    events = cli.events()
    started = [e for e in events if e["type"] == "turn.started"]
    ended = [e for e in events if e["type"] == "turn.ended"]
    # Exactly one turn.ended per turn, in the order the turns started.
    assert [e["turn_id"] for e in ended] == [e["turn_id"] for e in started]
    assert len({e["turn_id"] for e in started}) == 2
    first, carried_on = started
    assert first["continues"] is None
    assert carried_on["continues"] == first["turn_id"]
    # The first end is the outage, the last says how the task ended, and so does
    # session.ended, the last event.
    assert [e["reason"] for e in ended] == ["provider_unavailable", "completed"]
    waited = [i for i, e in enumerate(events) if e.get("code") == "model.waiting"]
    assert events.index(ended[0]) < waited[0] < events.index(carried_on)
    assert events[-1]["type"] == "session.ended"
    assert events[-1]["reason"] == "completed"
    # The task is sent once.
    assert len([e for e in events if e["type"] == "message.user"]) <= 1


def test_the_text_transcript_says_it_waits_instead_of_stopped(tmp_path: Path) -> None:
    cli = outage_cli(
        tmp_path,
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="60",
        ATROX_WATCHDOG__FIRST_WAIT_S="0.01",
    )
    assert cli("-p", "do it", "--format", "text") == 0, cli.err
    lines = cli.out.splitlines()
    assert "stopped" not in cli.out
    assert any(line.startswith("-- waiting for the model server") for line in lines)
    assert [line for line in lines if line.startswith("-- done")] == [lines[-1]]
    assert lines[-1].startswith("-- done: 2 steps")


def test_by_default_a_headless_run_does_not_wait(tmp_path: Path) -> None:
    cli = outage_cli(tmp_path)
    assert cli("-p", "do it", "--format", "jsonl") != 0
    codes = [e.get("code") for e in cli.events() if e["type"] == "warning"]
    assert "model.waiting" not in codes


# --- one back-off, one wait cap and one budget per turn (#100) -------------------------


SKIPPED_SLEEP_S = 5.0


class SkippingClock(SystemClock):
    """The real clock, except that a short sleep (the watchdog's) moves it on at once.

    Long ones (the turn's time limit, request timeouts) are real, so they do not end
    the turn early.
    """

    def __init__(self) -> None:
        self.offset = 0.0

    def monotonic(self) -> float:
        return super().monotonic() + self.offset

    async def sleep(self, seconds: float) -> None:
        if seconds > SKIPPED_SLEEP_S:
            await super().sleep(seconds)
            return
        self.offset += seconds
        await asyncio.sleep(0)


DOWN = Fail(ProviderUnavailable("503 server busy"))


def busy_cli(tmp_path: Path, *scripts: Any, files: dict[str, str] | None = None, **env: str) -> Cli:
    """A server that answers the health check (the fake provider) but refuses the chat."""
    fakes = fake_wiring(*scripts, files=files, clock=SkippingClock())
    settings = {"ATROX_WATCHDOG__FIRST_WAIT_S": "0.25", "ATROX_WATCHDOG__MAX_WAIT_S": "60"}
    return Cli(tmp_path, wiring=fakes.wiring, env={**settings, **env})


def waits_of(events: list[dict[str, Any]]) -> list[float]:
    return [
        e["details"]["wait_s"]
        for e in events
        if e["type"] == "warning" and e["code"] == "model.waiting"
    ]


def test_repeated_outages_in_one_turn_share_one_back_off(tmp_path: Path) -> None:
    cli = busy_cli(
        tmp_path,
        [DOWN],
        [DOWN],
        [DOWN],
        response("All done."),
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="60",
    )
    assert cli("-p", "do it", "--format", "jsonl") == 0, cli.err
    events = cli.events()
    # Each outage starts at twice the last wait, not at first_wait_s again.
    assert waits_of(events) == [0.25, 0.5, 1.0]
    ended = [e["reason"] for e in events if e["type"] == "turn.ended"]
    assert ended == ["provider_unavailable"] * 3 + ["completed"]
    user = [e for e in events if e["type"] == "message.user"]
    assert len(user) <= 1  # the task is not sent twice


def test_the_back_off_stops_at_max_wait_s(tmp_path: Path) -> None:
    cli = busy_cli(
        tmp_path,
        [DOWN],
        [DOWN],
        [DOWN],
        response("All done."),
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="60",
        ATROX_WATCHDOG__MAX_WAIT_S="0.4",
    )
    assert cli("-p", "do it", "--format", "jsonl") == 0, cli.err
    assert waits_of(cli.events()) == [0.25, 0.4, 0.4]


def test_the_wait_cap_is_per_turn_and_the_turn_stays_resumable(tmp_path: Path) -> None:
    cli = busy_cli(
        tmp_path,
        [DOWN],
        [DOWN],
        [DOWN],
        [DOWN],
        response("Done later."),
        ATROX_WATCHDOG__INTERACTIVE_WAIT_S="1",
    )
    assert cli("-p", "do it", "--format", "jsonl") == EXIT_STOPPED, cli.err
    events = cli.events()
    waits = waits_of(events)
    # 0.25 + 0.5 + what is left of the cap: the waits add up to at most 1 s.
    assert waits[:2] == [0.25, 0.5]
    assert len(waits) == 3
    assert sum(waits) == pytest.approx(1.0, abs=0.05)
    codes = [e["code"] for e in events if e["type"] == "warning"]
    assert codes[-1] == "model.gave_up"
    ended = [e["reason"] for e in events if e["type"] == "turn.ended"]
    assert ended == ["provider_unavailable"] * 4
    session_id = events[0]["session_id"]
    assert f"atrox --resume {session_id}" in cli.err
    # Resumable: the turn carries on later, once the server answers.
    assert cli("--resume", session_id, "--format", "jsonl") == 0, cli.err
    ended = [e["reason"] for e in cli.events() if e["type"] == "turn.ended"]
    assert ended == ["completed"]


def test_a_resumed_turn_keeps_its_step_budget(tmp_path: Path) -> None:
    # Two model requests per turn, both used before the turn can carry on (the tool
    # step and the refused one): the turn may not get two fresh ones after it.
    fakes_scripts = (
        response(tool_calls=[call("read", path="a.txt")]),
        [DOWN],
        response(tool_calls=[call("read", path="a.txt")]),
        response("never sent"),
    )
    fakes = fake_wiring(*fakes_scripts, files={"a.txt": "x\n"}, clock=SkippingClock())
    cli = Cli(
        tmp_path,
        wiring=fakes.wiring,
        env={
            "ATROX_WATCHDOG__INTERACTIVE_WAIT_S": "60",
            "ATROX_WATCHDOG__FIRST_WAIT_S": "0.25",
            "ATROX_ENGINE__MAX_STEPS": "2",
        },
    )
    assert cli("-p", "read it", "--format", "jsonl") == EXIT_STOPPED, cli.err
    ended = [e["reason"] for e in cli.events() if e["type"] == "turn.ended"]
    assert ended == ["provider_unavailable", "step_limit"]
    assert fakes.provider.remaining >= 1  # "never sent" was not asked for


def test_an_outage_after_a_tool_step_resumes_with_the_steps_left(tmp_path: Path) -> None:
    fakes = fake_wiring(
        response(tool_calls=[call("read", path="a.txt")]),
        [DOWN],
        response("It says x."),
        files={"a.txt": "x\n"},
        clock=SkippingClock(),
    )
    cli = Cli(
        tmp_path,
        wiring=fakes.wiring,
        env={
            "ATROX_WATCHDOG__INTERACTIVE_WAIT_S": "60",
            "ATROX_WATCHDOG__FIRST_WAIT_S": "0.25",
            "ATROX_ENGINE__MAX_STEPS": "3",
        },
    )
    assert cli("-p", "read it", "--format", "jsonl") == 0, cli.err
    assert len(fakes.provider.calls) == 3


def test_resume_all_at_a_terminal_names_the_workspaces_and_asks(tmp_path: Path) -> None:
    """A person running --all by hand is asked before other workspaces' goals start."""
    cli = claiming_cli(tmp_path)
    goal = new_active_goal(cli)
    (tmp_path / "elsewhere").mkdir()
    env = {"ATROX_PATHS__HOME": str(cli.home)}
    refused = Cli(tmp_path / "elsewhere", wiring=cli.wiring, env=env, terminal=True, stdin="n\n")
    assert refused("goal", "resume", "--all") == 1
    assert f"taking up 1 goal in {cli.workspace.resolve()}" in refused.out
    assert "Take up the goals of these workspaces?" in refused.out
    assert store_of(cli).load_record(goal).state.value == "active"
    agreed = Cli(tmp_path / "elsewhere", wiring=cli.wiring, env=env, terminal=True)
    assert agreed("goal", "resume", "--all", "--yes") == 0, agreed.err
    assert "Take up the goals" not in agreed.out
    assert f"{goal}: ended (completed)" in agreed.out
