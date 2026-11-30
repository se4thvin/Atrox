"""``atrox goal ...`` end to end over a scripted model and a fake sandbox."""

import json
import re
from pathlib import Path

import pytest
from cli_fixtures import Cli, call

from atrox.app.testing import fake_wiring
from atrox.cli.args import parse
from atrox.providers.fake import response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall

SCRIPT = "#!/bin/bash\ntest -f done.txt\n"


def passing(call: FakeCall) -> ExecResult:
    del call
    return ExecResult(exit_code=0, stdout=b"all good\n")


def claiming_cli(tmp_path: Path, *, terminal: bool = False, stdin: str = "") -> Cli:
    fakes = fake_wiring(
        response(tool_calls=[call("goal_complete", summary="done.txt exists")]),
        response("Done."),
        shell=passing,
    )
    cli = Cli(tmp_path, wiring=fakes.wiring, terminal=terminal, stdin=stdin)
    (cli.workspace / "check.sh").write_text(SCRIPT, encoding="utf-8")
    return cli


def created_id(cli: Cli) -> str:
    match = re.search(r"created (goal_[0-9A-Z]{26})", cli.out)
    assert match is not None, cli.out
    return match.group(1)


def test_goal_commands_parse() -> None:
    invocation = parse(
        [
            "goal",
            "new",
            "--objective",
            "Make it work",
            "--criterion",
            "tests pass",
            "--criterion",
            "docs updated",
            "--verify",
            "check.sh",
            "--tokens",
            "2M",
            "--start",
        ]
    )
    assert invocation.command == "goal.new"
    assert invocation.goal is not None
    assert invocation.goal.criteria == ("tests pass", "docs updated")
    assert invocation.goal.tokens == "2M"
    assert invocation.goal.start
    resume = parse(["goal", "resume", "goal_01", "--message", "use sqlite"])
    assert resume.command == "goal.resume"
    assert resume.goal is not None
    assert resume.goal.goal == "goal_01"
    assert resume.goal.message == "use sqlite"
    assert parse(["goal", "list"]).goal is not None
    assert parse(["sessions", "list"]).goal is None


def test_new_start_status_and_watch(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    code = cli(
        "goal",
        "new",
        "--objective",
        "Create done.txt",
        "--criterion",
        "done.txt exists",
        "--verify",
        "check.sh",
        "--max-sessions",
        "3",
    )
    assert code == 0, cli.err
    goal = created_id(cli)
    script = cli.workspace / ".agent" / "goals" / goal / "verify.sh"
    assert script.read_text(encoding="utf-8") == SCRIPT
    assert cli("goal", "list") == 0
    assert "draft" in cli.out

    assert cli("goal", "start", goal[:12]) == 0, cli.err
    assert "verify.sh passed" in cli.out
    assert "completed" in cli.out
    # Every event once: the end of the run prints what the follower had not (#119).
    lines = [line for line in cli.out.splitlines() if line.strip()]
    assert len(lines) == len(set(lines)), cli.out
    assert sum("supervising" in line for line in lines) == 1, cli.out

    assert cli("goal", "status", goal, "--json") == 0
    status = json.loads(cli.out)
    assert status["state"] == "completed"
    assert status["sessions"] == 1
    assert status["max_sessions"] == 3

    assert cli("goal", "watch", goal, "--json") == 0
    kinds = [json.loads(line)["type"] for line in cli.out.splitlines()]
    assert "goal.verified" in kinds
    assert kinds[-1] == "goal.ended"


def test_new_needs_a_verifier_decision_when_nobody_can_be_asked(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    assert cli("goal", "new", "--objective", "x", "--criterion", "y") == 2
    assert "--no-verify" in cli.err


def test_new_asks_in_a_terminal(tmp_path: Path) -> None:
    answers = "Create done.txt\ndone.txt exists\nit is not empty\n\ncheck.sh\n"
    cli = claiming_cli(tmp_path, terminal=True, stdin=answers)
    assert cli("goal", "new") == 0, cli.err
    goal = created_id(cli)
    text = (cli.workspace / ".agent" / "goals" / goal / "goal.md").read_text(encoding="utf-8")
    assert "- done.txt exists\n- it is not empty\n" in text
    assert "verify: verify.sh" in text


def test_a_draft_cannot_be_paused(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    cli("goal", "new", "--objective", "Create done.txt", "--criterion", "it exists", "--no-verify")
    goal = created_id(cli)
    assert cli("goal", "pause", goal) == 1
    assert "cannot be paused" in cli.err


def test_a_blocked_goal_resumes_with_the_users_answer(tmp_path: Path) -> None:
    fakes = fake_wiring(
        response(tool_calls=[call("goal_blocked", reason="which file should I create?")]),
        response("Waiting."),
        response(tool_calls=[call("goal_complete", summary="created it")]),
        response("Done."),
        shell=passing,
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    (cli.workspace / "check.sh").write_text(SCRIPT, encoding="utf-8")
    cli(
        "goal",
        "new",
        "--objective",
        "Create a file",
        "--criterion",
        "it exists",
        "--verify",
        "check.sh",
    )
    goal = created_id(cli)
    assert cli("goal", "start", goal) == 3
    assert "which file should I create?" in cli.out
    assert cli("goal", "resume", goal, "--message", "create done.txt") == 0, cli.err
    first_messages = [c.messages[1].content for c in fakes.provider.calls if len(c.messages) == 2]
    assert "create done.txt" in str(first_messages[-1])


def test_a_goal_without_verifier_is_confirmed_by_the_user(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    cli("goal", "new", "--objective", "Create done.txt", "--criterion", "it exists", "--no-verify")
    goal = created_id(cli)
    assert cli("goal", "start", goal) == 3  # blocked: completion needs a person
    assert cli("goal", "status", goal, "--json") == 0
    assert json.loads(cli.out)["state"] == "blocked"
    assert cli("goal", "confirm", goal) == 0
    assert cli("goal", "status", goal, "--json") == 0
    assert json.loads(cli.out)["state"] == "completed"


def test_approve_shows_the_change_and_needs_a_confirmation(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    cli(
        "goal",
        "new",
        "--objective",
        "Create done.txt",
        "--criterion",
        "it exists",
        "--verify",
        "check.sh",
    )
    goal = created_id(cli)
    script = cli.workspace / ".agent" / "goals" / goal / "verify.sh"
    script.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")
    assert cli("goal", "approve", goal) == 1
    assert "+exit 0" in cli.out
    assert "--yes" in cli.err
    assert cli("goal", "approve", goal, "--yes") == 0
    assert "approved" in cli.out
    assert cli("goal", "approve", goal, "--yes") == 0
    assert "approved definition" in cli.out


def test_extend_a_goal_that_ran_out_of_sessions(tmp_path: Path) -> None:
    fakes = fake_wiring(
        response("Working on it."),
        response(tool_calls=[call("goal_complete", summary="done")]),
        response("Done."),
        shell=passing,
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    (cli.workspace / "check.sh").write_text(SCRIPT, encoding="utf-8")
    cli(
        "goal",
        "new",
        "--objective",
        "Create done.txt",
        "--criterion",
        "it exists",
        "--verify",
        "check.sh",
        "--max-sessions",
        "1",
    )
    goal = created_id(cli)
    assert cli("goal", "start", goal) == 1  # failed: one session, no claim
    assert cli("goal", "extend", goal) == 1
    assert "positive" in cli.err
    assert cli("goal", "extend", goal, "--sessions", "2") == 0, cli.err
    assert "extended (+2 sessions)" in cli.out
    assert cli("goal", "resume", goal) == 0, cli.err
    assert cli("goal", "status", goal, "--json") == 0
    status = json.loads(cli.out)
    assert status["state"] == "completed"
    assert status["max_sessions"] == 3


@pytest.mark.parametrize(
    "action", ["start", "resume", "pause", "cancel", "watch", "confirm", "extend"]
)
def test_an_unknown_goal_is_reported(tmp_path: Path, action: str) -> None:
    cli = claiming_cli(tmp_path)
    assert cli("goal", action, "goal_NOPE") == 1
    assert "no goal" in cli.err


def test_status_shows_what_a_waiting_goal_waits_for_and_wake_wakes_it(tmp_path: Path) -> None:
    from atrox.app.goalctl import Goals  # noqa: PLC0415 - only to set the scene
    from atrox.core import AtroxConfig, GoalId  # noqa: PLC0415
    from atrox.goals import GoalState, OwnedJob, WakeRecord  # noqa: PLC0415
    from atrox.sandbox import JobId  # noqa: PLC0415

    cli = claiming_cli(tmp_path)
    cli("goal", "new", "--objective", "Run the suite", "--criterion", "it passes", "--no-verify")
    goal = GoalId(created_id(cli))
    config = AtroxConfig.model_validate({"paths": {"home": str(cli.home)}})
    store = Goals(config, cli.workspace).store
    record = store.load_record(goal)
    record.state = GoalState.WAITING_ON_JOB
    record.wake = WakeRecord(
        "job", at="2026-01-01T04:00:00Z", job_id="job-1", reason="the suite", since="x"
    )
    store.save_record(record)
    store.job_registry(goal).put(
        OwnedJob(
            JobId("job-1"),
            "make test",
            "2026-01-01T00:00:00Z",
            group=15,
            group_started=6488139,
            tail=("tests/test_a.py ....", "12 passed"),
            checked_at="2026-01-01T01:00:00Z",
        )
    )
    assert cli("goal", "status", goal) == 0, cli.err
    assert "waiting for job-1 (at most until 2026-01-01T04:00:00Z)" in cli.out
    assert "make test" in cli.out
    assert "| 12 passed" in cli.out
    # Every process group the goal spares at a session's end is listed.
    assert "sparing   job-1: process session 15 (leader started at tick 6488139)" in cli.out
    assert cli("goal", "status", goal, "--json") == 0
    data = json.loads(cli.out)
    assert data["wake"]["job_id"] == "job-1"
    assert data["job"]["tail"][-1] == "12 passed"
    assert [job["group"] for job in data["sparing"]] == [15]
    assert cli("goal", "wake", goal) == 0, cli.err
    assert "atrox goal resume" in cli.out
    woken = store.load_record(goal).wake
    assert woken is not None
    assert woken.forced
    assert cli("goal", "status", goal) == 0
    assert "woken" in cli.out


def test_pause_can_keep_the_goals_jobs() -> None:
    assert parse(["goal", "pause", "g", "--keep-jobs"]).goal is not None
    options = parse(["goal", "pause", "g", "--keep-jobs"]).goal
    assert options is not None
    assert options.keep_jobs
    plain = parse(["goal", "pause", "g"]).goal
    assert plain is not None
    assert not plain.keep_jobs


def test_status_shows_the_work_sessions_permission_mode(tmp_path: Path) -> None:
    cli = claiming_cli(tmp_path)
    cli("goal", "new", "--objective", "Create done.txt", "--criterion", "it exists", "--no-verify")
    goal = created_id(cli)
    # Unattended goals edit like `atrox -p`: accept-edits unless a mode is chosen.
    assert cli("goal", "status", goal) == 0, cli.err
    assert re.search(r"mode\s+accept-edits \(unattended", cli.out), cli.out
    assert cli("goal", "status", goal, "--json") == 0
    status = json.loads(cli.out)
    assert status["permission_mode"] == "accept-edits"
    assert status["guardrails"] is True
    # An explicit mode is respected, also `default`.
    assert cli("goal", "status", goal, "--permission-mode", "default", "--json") == 0
    assert json.loads(cli.out)["permission_mode"] == "default"
    assert cli("goal", "status", goal, "--permission-mode", "plan") == 0
    assert re.search(r"mode\s+plan", cli.out), cli.out


def test_status_writes_out_control_and_bidi_characters_of_the_blocked_reason(
    tmp_path: Path,
) -> None:
    from atrox.app.goalctl import Goals  # noqa: PLC0415 - only to set the scene
    from atrox.core import AtroxConfig, GoalId  # noqa: PLC0415
    from atrox.goals import GoalState  # noqa: PLC0415

    cli = claiming_cli(tmp_path)
    cli("goal", "new", "--objective", "Create done.txt", "--criterion", "it exists", "--no-verify")
    goal = GoalId(created_id(cli))
    config = AtroxConfig.model_validate({"paths": {"home": str(cli.home)}})
    store = Goals(config, cli.workspace).store
    record = store.load_record(goal)
    record.state = GoalState.BLOCKED
    record.reason = "the agent needs the user: evil\u202etxt.exe"
    record.blocked_reason = "evil\u202etxt.exe\x1b[2J\u2066"
    store.save_record(record)
    assert cli("goal", "status", goal) == 0, cli.err
    assert "\u202e" not in cli.out
    assert "\u2066" not in cli.out
    assert "\x1b" not in cli.out
    assert "evil<U+202E>txt.exe\\x1b[2J<U+2066>" in cli.out
