"""The permission mode of a goal's work sessions (issue #112).

Goals run unattended, so their sessions use ``accept-edits`` unless the user chose a
mode; what always asks still needs a person (no TUI: the goal is blocked, naming the
action); the goal file can only make the mode stricter.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from app_fixtures import make_config, make_workspace

from atrox.app.goalctl import Goals, goal_permission_mode, mode_chosen
from atrox.app.testing import fake_wiring
from atrox.core import AtroxConfig, IdGenerator, load_config
from atrox.goals import GoalFileError, GoalSpec, GoalState, SupervisorSettings, parse_goal
from atrox.goals.spec import render_goal
from atrox.providers.fake import RawToolCall, response
from atrox.sandbox import ExecResult

FIXED = "def add(a, b):\n    return a + b\n"
BROKEN = "def add(a, b):\n    return a - b\n"


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def spec(permission_mode: str | None = None) -> GoalSpec:
    return GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title="Fix add() in calc.py",
        created="2026-01-01T00:00:00Z",
        objective="add() in calc.py returns the wrong result; fix it.",
        criteria=("add(2, 3) == 5",),
        has_verifier=False,
        permission_mode=permission_mode,
    )


async def run_goal(goals: Goals, goal: GoalSpec) -> GoalState:
    control = goals.control()
    await control.create(goal, None)
    await control.activate(goal.goal_id)
    return await goals.supervisor(goal.goal_id).run()


def tool_results(fakes_calls: Sequence[object]) -> str:
    return " ".join(str(getattr(c, "messages", "")) for c in fakes_calls)


# --- the mode -------------------------------------------------------------------------


def test_the_mode_is_accept_edits_unless_the_user_chose_one(tmp_path: Path) -> None:
    unset = make_config(tmp_path)
    assert goal_permission_mode(unset, chosen=False) == "accept-edits"
    # An explicit `default` (user config, environment, --permission-mode) is respected.
    assert goal_permission_mode(unset, chosen=True) == "default"
    plan = make_config(tmp_path, permissions={"mode": "plan"})
    assert goal_permission_mode(plan, chosen=False) == "plan"


def test_the_goal_file_can_only_make_the_mode_stricter(tmp_path: Path) -> None:
    unset = make_config(tmp_path)
    assert goal_permission_mode(unset, chosen=False, goal_mode="default") == "default"
    assert goal_permission_mode(unset, chosen=False, goal_mode="plan") == "plan"
    explicit_default = make_config(tmp_path)
    assert (
        goal_permission_mode(explicit_default, chosen=True, goal_mode="accept-edits") == "default"
    )
    plan = make_config(tmp_path, permissions={"mode": "plan"})
    assert goal_permission_mode(plan, chosen=True, goal_mode="accept-edits") == "plan"
    assert goal_permission_mode(unset, chosen=False, goal_mode="bypass") == "plan"


def test_a_goal_file_names_no_mode_above_accept_edits_and_no_guardrails() -> None:
    text = render_goal(spec("default"))
    assert "permission_mode: default" in text
    assert parse_goal(text).permission_mode == "default"
    # Without one, the canonical form (and so the definition digest) is unchanged.
    assert "permission_mode" not in render_goal(spec())
    for line in ("permission_mode: bypass", "permission_mode: dontAsk"):
        with pytest.raises(GoalFileError, match="permission_mode"):
            parse_goal(text.replace("permission_mode: default", line))
    with pytest.raises(GoalFileError, match="unknown key 'guardrails'"):
        parse_goal(text.replace("permission_mode: default", "guardrails: off"))


def test_a_project_config_cannot_choose_the_mode(tmp_path: Path) -> None:
    home = tmp_path / "home"
    user = tmp_path / "user.toml"
    user.write_text(f'[paths]\nhome = "{home.as_posix()}"\n', encoding="utf-8")
    project = tmp_path / "project"
    (project / ".atrox").mkdir(parents=True)
    (project / ".atrox" / "config.toml").write_text(
        '[permissions]\nmode = "accept-edits"\n', encoding="utf-8"
    )
    loaded = load_config(user_config=user, project_dir=project, env={}, project_trusted=True)
    assert loaded.config.permissions.mode == "default"
    assert not mode_chosen(loaded)
    chosen = load_config(
        user_config=user,
        project_dir=project,
        env={},
        overrides={"permissions": {"mode": "default"}},
    )
    assert mode_chosen(chosen)


# --- unattended work sessions ---------------------------------------------------------


async def test_an_unattended_goal_edits_workspace_files(tmp_path: Path) -> None:
    config: AtroxConfig = make_config(tmp_path)  # no mode chosen
    fakes = fake_wiring(
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("goal_complete", summary="add fixed")]),
        response("Done."),
        files={"calc.py": BROKEN},
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(
        config,
        make_workspace(tmp_path),
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False),
    )
    goal = spec()
    assert goals.permission_mode(goal) == "accept-edits"
    # No verifier: the claim waits for the user's confirmation.
    assert await run_goal(goals, goal) is GoalState.BLOCKED
    assert fakes.sandbox.backend.files["/workspace/calc.py"] == FIXED.encode()
    record = goals.store.load_record(goal.goal_id)
    assert record.claim is not None


async def test_an_always_ask_action_blocks_the_unattended_goal(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("write", path=".envrc", content="export A=1")]),
        response("I could not write .envrc."),
        files={"calc.py": BROKEN},
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(
        config,
        make_workspace(tmp_path),
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False),
    )
    goal = spec()
    assert await run_goal(goals, goal) is GoalState.BLOCKED
    files = fakes.sandbox.backend.files
    assert files["/workspace/calc.py"] == FIXED.encode()  # the edit ran
    assert "/workspace/.envrc" not in files  # the always-ask write did not
    record = goals.store.load_record(goal.goal_id)
    assert record.sessions == 1
    assert record.blocked_reason is not None
    assert "nobody could be asked" in record.blocked_reason
    assert "write" in record.blocked_reason
    assert "builtin.host-executed-file" in record.blocked_reason
    # The model was told the goal waits for the user.
    assert "The goal will wait for the user" in tool_results(fakes.provider.calls)


async def test_permissions_unattended_allow_still_lets_untainted_requests_through(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, permissions={"unattended": "allow"})
    fakes = fake_wiring(
        response(tool_calls=[call("write", path=".envrc", content="export A=1")]),
        response(tool_calls=[call("goal_blocked", reason="done for now")]),
        response("Blocked."),
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(
        config,
        make_workspace(tmp_path),
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False),
    )
    goal = spec()
    assert await run_goal(goals, goal) is GoalState.BLOCKED
    assert fakes.sandbox.backend.files["/workspace/.envrc"] == b"export A=1"
    assert goals.store.load_record(goal.goal_id).blocked_reason == "done for now"


async def test_a_goal_file_cannot_relax_an_explicit_default(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response("Could not edit."),
        files={"calc.py": BROKEN},
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(
        config,
        make_workspace(tmp_path),
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False),
        mode_chosen=True,  # e.g. `--permission-mode default`
    )
    goal = spec("accept-edits")
    assert goals.permission_mode(goal) == "default"
    assert await run_goal(goals, goal) is GoalState.BLOCKED
    assert fakes.sandbox.backend.files["/workspace/calc.py"] == BROKEN.encode()
    reason = goals.store.load_record(goal.goal_id).blocked_reason
    assert reason is not None
    assert "nobody could be asked" in reason


async def test_a_goal_file_can_make_the_sessions_stricter(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("goal_blocked", reason="plan only")]),
        response("Blocked."),
        files={"calc.py": BROKEN},
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(
        config,
        make_workspace(tmp_path),
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False),
    )
    goal = spec("plan")
    assert goals.permission_mode(goal) == "plan"
    assert await run_goal(goals, goal) is GoalState.BLOCKED
    assert fakes.sandbox.backend.files["/workspace/calc.py"] == BROKEN.encode()
