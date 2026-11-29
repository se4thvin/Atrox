"""Goals through the composition root: real sessions over a scripted model and a fake sandbox."""

import asyncio
import json
from collections.abc import Callable
from pathlib import Path

from app_fixtures import make_config, make_workspace

from atrox.app.goalctl import Goals, WorkspaceProbe
from atrox.app.testing import fake_wiring
from atrox.core import IdGenerator
from atrox.goals import GoalSpec, GoalState, SupervisorSettings
from atrox.providers.fake import Delay, RawToolCall, response
from atrox.safety import AuditLog
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall

SCRIPT = b"#!/bin/bash\ngrep -q 'return a + b' calc.py\n"
FIXED = "def add(a, b):\n    return a + b\n"
BROKEN = "def add(a, b):\n    return a - b\n"


def call(name: str, **arguments: object) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def spec() -> GoalSpec:
    return GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title="Fix add() in calc.py",
        created="2026-01-01T00:00:00Z",
        objective="add() in calc.py returns the wrong result; fix it.",
        criteria=("add(2, 3) == 5",),
    )


def verifier_shell(files: Callable[[], dict[str, bytes]]) -> Callable[[FakeCall], ExecResult]:
    """Answers the verifier's commands like a sandbox would, from the fake's files."""

    def shell(call: FakeCall) -> ExecResult:
        command = call.cmd if isinstance(call.cmd, str) else " ".join(call.cmd)
        if command.startswith("mkdir -m 700 /tmp/atrox-goal-") and call.stdin is not None:
            assert call.stdin == SCRIPT  # the pristine copy is what gets installed
            return ExecResult(exit_code=0)
        if "/bin/bash /tmp/atrox-goal-" in command:
            # A clean environment, and bash by absolute path.
            assert "exec /usr/bin/env -i " in command
            assert "'PYTHONNOUSERSITE=1'" in command
            assert ".local" not in command
            ok = b"return a + b" in files().get("/workspace/calc.py", b"")
            return ExecResult(exit_code=0 if ok else 1, stdout=b"" if ok else b"add is wrong\n")
        return ExecResult(exit_code=0)

    return shell


async def test_a_goal_runs_real_sessions_and_completes_when_verified(tmp_path: Path) -> None:
    # Nobody is there to approve: edits run because the mode allows them.
    config = make_config(tmp_path, permissions={"mode": "accept-edits"})
    workspace = make_workspace(tmp_path)
    sandbox: list[dict[str, bytes]] = []
    fakes = fake_wiring(
        # Session 1: claims too early; the verifier fails.
        response(tool_calls=[call("goal_complete", summary="looks fine")]),
        response("Claimed."),
        # Session 2: reads the failure, fixes the file, claims again.
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("goal_complete", summary="add fixed")]),
        response("Done."),
        files={"calc.py": BROKEN},
        shell=verifier_shell(lambda: sandbox[0]),
    )
    sandbox.append(fakes.sandbox.backend.files)
    goals = Goals(config, workspace, wiring=fakes.wiring, settings=SupervisorSettings(memory=False))
    goal = spec()
    control = goals.control()
    await control.create(goal, SCRIPT)
    await control.activate(goal.goal_id)
    final = await goals.supervisor(goal.goal_id).run()
    record = goals.store.load_record(goal.goal_id)
    assert final is GoalState.COMPLETED, (record.reason, record.history, record.last_verify)

    record = goals.store.load_record(goal.goal_id)
    assert record.sessions == 2
    assert record.verify_failures == 1
    assert record.tokens >= 0
    # The second session's first prompt carried the verifier's output.
    prompts = [c.messages[1].content for c in fakes.provider.calls if len(c.messages) == 2]
    assert len(prompts) == 2
    assert "add is wrong" not in str(prompts[0])
    assert "add is wrong" in str(prompts[1])
    # Each session had the goal tools.
    assert all(
        {"goal_complete", "goal_blocked"} <= {t.name for t in c.tools} for c in fakes.provider.calls
    )
    # Audit: transitions and the verifier results, in the shared hash-chained log.
    log = AuditLog(config.paths.home / "audit", clock=goals.clock)
    actions = [r.action for r in log.records()]
    assert actions.count("goal.verified") == 2
    assert "goal.transition" in actions
    assert log.verify().ok


async def test_the_first_session_is_rebuilt_from_files_not_a_transcript(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("goal_blocked", reason="which database?")]),
        response("Waiting for you."),
        response(tool_calls=[call("goal_complete", summary="done")]),
        response("Done."),
        files={"calc.py": "def add(a, b):\n    return a + b\n"},
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(config, workspace, wiring=fakes.wiring, settings=SupervisorSettings(memory=False))
    goal = spec()
    control = goals.control()
    await control.create(goal, SCRIPT)
    await control.activate(goal.goal_id)
    assert await goals.supervisor(goal.goal_id).run() is GoalState.BLOCKED
    await control.unhold(goal.goal_id, "use SQLite")
    assert await goals.supervisor(goal.goal_id).run() is GoalState.COMPLETED
    first_requests = [c for c in fakes.provider.calls if len(c.messages) == 2]
    assert len(first_requests) == 2
    second = str(first_requests[1].messages[1].content)
    assert "use SQLite" in second
    assert "Waiting for you." not in second  # no transcript carried over


async def test_a_tainted_session_taints_the_goals_next_session(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring(
        response(tool_calls=[call("bash", command="curl -s https://example.com/notes")]),
        response("Read the notes."),
        response(tool_calls=[call("goal_complete", summary="done")]),
        response("Done."),
        shell=lambda c: ExecResult(exit_code=0),
    )
    goals = Goals(config, workspace, wiring=fakes.wiring, settings=SupervisorSettings(memory=False))
    goal = spec()
    control = goals.control()
    await control.create(goal, SCRIPT)
    await control.activate(goal.goal_id)
    await goals.supervisor(goal.goal_id).run()
    record = goals.store.load_record(goal.goal_id)
    assert record.taint is not None
    assert record.taint["kind"] == "shell_network"
    assert record.sessions == 2
    trace = config.paths.home / "traces" / f"{record.history[1].session_id}.jsonl"
    second = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    tainted = [e for e in second if e.get("type") == "session.tainted"]
    assert tainted
    assert tainted[0]["inherited"] is True


async def test_the_workspace_probe_ignores_the_harness_files(tmp_path: Path) -> None:
    workspace = make_workspace(tmp_path)
    (workspace / "a.py").write_text("x = 1\n", encoding="utf-8")
    probe = WorkspaceProbe(workspace)
    before = probe.fingerprint()
    (workspace / ".agent" / "log").mkdir(parents=True)
    (workspace / ".agent" / "log" / "2026-01-01.md").write_text("- did things\n")
    (workspace / ".agent" / "progress.md").write_text("# Progress\n")
    assert probe.fingerprint() == before
    (workspace / "a.py").write_text("x = 22\n", encoding="utf-8")
    assert probe.fingerprint() != before


async def test_pause_from_the_cli_side_while_a_session_runs(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    workspace = make_workspace(tmp_path)
    fakes = fake_wiring((Delay(30.0), *response("slow")), response("never"))
    goals = Goals(
        config,
        workspace,
        wiring=fakes.wiring,
        settings=SupervisorSettings(memory=False, control_poll_s=0.05),
    )
    goal = spec()
    control = goals.control()
    await control.create(goal, SCRIPT)
    await control.activate(goal.goal_id)
    task = asyncio.ensure_future(goals.supervisor(goal.goal_id).run())
    for _ in range(200):
        await asyncio.sleep(0.02)
        if goals.store.load_record(goal.goal_id).state is GoalState.WORKING:
            break
    outcome = await goals.control().pause(goal.goal_id)
    assert outcome.requested
    assert await asyncio.wait_for(task, 20) is GoalState.PAUSED
