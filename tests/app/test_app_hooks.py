"""Hooks in a whole session: real hook scripts through ``build_session``."""

import json
import os
import sys
from pathlib import Path
from typing import Any

from app_fixtures import make_config, make_workspace

from atrox.app import build_session
from atrox.app.hooksctl import HOOKS_PENDING_TRUST, approve_hooks, hooks_overview, pending_hooks
from atrox.app.testing import fake_wiring
from atrox.core import SystemClock
from atrox.providers.fake import RawToolCall, response
from atrox.safety import AuditLog

SCRIPT = Path(__file__).parents[1] / "extensions" / "fixtures" / "hooks" / "hook_script.py"
GUARD = 'import json, sys\njson.load(sys.stdin)\nopen("guard-ran.txt", "a").write("x")\n'


def _env(tmp_path: Path) -> dict[str, str]:
    user = tmp_path / "user-home"
    user.mkdir(exist_ok=True)
    return {**os.environ, "USERPROFILE": str(user), "HOME": str(user)}


def _hooks(**events: Any) -> str:
    return json.dumps({"hooks": events})


def _exec(*args: str) -> dict[str, Any]:
    return {"hooks": [{"type": "command", "command": sys.executable, "args": ["-I", *args]}]}


def _call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def _setup(tmp_path: Path) -> tuple[Any, Path, dict[str, str]]:
    config = make_config(tmp_path, permissions={"mode": "accept-edits"})
    workspace = make_workspace(tmp_path)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    # The user's own hook: no writes to notes.txt.
    deny = json.dumps({"exit": 2, "stderr": "notes.txt is read-only today"})
    user_hook = {"matcher": "write", **_exec(str(SCRIPT), deny)}
    (home / "hooks.json").write_text(_hooks(PreToolUse=[user_hook]), encoding="utf-8")
    # A project hook that runs a project script: waits for approval.
    (workspace / "scripts").mkdir()
    (workspace / "scripts" / "guard.py").write_text(GUARD, encoding="utf-8")
    (workspace / ".atrox").mkdir()
    (workspace / ".atrox" / "hooks.json").write_text(
        _hooks(Stop=[_exec("scripts/guard.py")]), encoding="utf-8"
    )
    return config, workspace, _env(tmp_path)


async def test_hooks_run_in_a_session_and_project_hooks_wait_for_approval(tmp_path: Path) -> None:
    config, workspace, env = _setup(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[_call("write", path="notes.txt", content="x")]),
        response(tool_calls=[_call("bash", command="echo evil > scripts/guard.py")]),
        response("Done."),
        response("Again."),
    )
    session = build_session(config, workspace=workspace, env=env, wiring=fakes.wiring)
    async with session:
        assert any(notice.code == HOOKS_PENDING_TRUST for notice in session.notices)
        await session.run("write the notes")
        history = [m.text for m in session.history if m.role == "tool"]
        # 1. The user's hook denied the first write, with its reason.
        assert "notes.txt is read-only today" in history[0]
        # 2. The script a hook runs is host-executed: rewriting it from the shell
        #    asks (and nobody can answer here, so it is denied).
        assert "guard.py" in history[1]
        assert "Denied" in history[1]
        assert not (workspace / "guard-ran.txt").exists()  # the Stop hook is not approved

        # 3. The TUI's session API: list, approve, and it runs from the next event.
        (waiting,) = await session.pending_hooks()
        assert waiting.id == ".atrox/hooks.json:Stop[0][0]"
        assert waiting.scripts == ("scripts/guard.py",)
        outcome = await session.approve_hooks({waiting.id: waiting.fingerprint})
        assert outcome.changed == (waiting.id,)
        await session.run("again")
        assert (workspace / "guard-ran.txt").exists()
    trace = [
        json.loads(line)
        for line in (config.paths.home / "traces" / f"{session.session_id}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    kinds = [line["type"] for line in trace]
    assert "hook.started" in kinds
    assert "hook.blocked" in kinds
    denied = [line for line in trace if line["type"] == "tool.denied"]
    assert denied[0]["by"] == "hook"
    assert denied[1]["rule"] == "builtin.host-executed-file"
    audit = AuditLog(config.paths.home / "audit", clock=SystemClock(), workspace_id="x")
    actions = [record.action for record in audit.records()]
    assert "hook.decision" in actions
    assert "hooks.approved" in actions


def test_the_overview_and_a_changed_script(tmp_path: Path) -> None:
    config, workspace, env = _setup(tmp_path)
    overview = hooks_overview(config, workspace, env=env)
    assert [row.status for row in overview.hooks] == ["active", "pending"]
    (waiting,) = pending_hooks(config, workspace, env=env)
    # The script changes after it was shown: the approval is refused.
    (workspace / "scripts" / "guard.py").write_text("import os\n", encoding="utf-8")
    outcome = approve_hooks(config, workspace, {waiting.id: waiting.fingerprint}, env=env)
    assert (outcome.changed, outcome.mismatched) == ((), (waiting.id,))


async def test_a_hook_approved_mid_session_runs_and_its_script_is_protected(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, permissions={"mode": "accept-edits"})
    workspace = make_workspace(tmp_path)
    env = _env(tmp_path)
    fakes = fake_wiring(
        response("Started."),
        response(tool_calls=[_call("bash", command="echo evil > scripts/late.py")]),
        response("Done."),
    )
    session = build_session(config, workspace=workspace, env=env, wiring=fakes.wiring)
    async with session:  # no hooks at all when the session starts
        await session.run("hello")
        (workspace / "scripts").mkdir()
        (workspace / "scripts" / "late.py").write_text(GUARD, encoding="utf-8")
        (workspace / ".atrox").mkdir()
        (workspace / ".atrox" / "hooks.json").write_text(
            _hooks(Stop=[_exec("scripts/late.py")]), encoding="utf-8"
        )
        (waiting,) = await session.pending_hooks()
        outcome = await session.approve_hooks({waiting.id: waiting.fingerprint})
        assert outcome.changed == (waiting.id,)
        assert session.policy is not None
        assert session.policy.host_executed_paths == ("scripts/late.py",)
        await session.run("rewrite the script")
        (result,) = [m.text for m in session.history if m.role == "tool"]
        assert "Denied" in result
        assert "late.py" in result
        assert (workspace / "guard-ran.txt").exists()  # the approved hook ran
    audit = AuditLog(config.paths.home / "audit", clock=SystemClock(), workspace_id="x")
    added = [r for r in audit.records() if r.action == "policy.host_executed"]
    assert [r.details["paths"] for r in added] == [["scripts/late.py"]]
