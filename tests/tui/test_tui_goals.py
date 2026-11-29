"""Goals supervised inside the terminal UI (#73), over a scripted model and a fake sandbox.

The goal's supervisor runs in the UI's process, its work sessions built like the
UI's session (same fakes); a goal another process supervises is simulated by
holding its run lock (an operating-system lock: exclusive between two objects in
one process too).
"""

import json
from collections.abc import Callable
from pathlib import Path

from tui_fixtures import Harness, call, running

from atrox.app.goalctl import Goals
from atrox.core import GoalId
from atrox.goals import GoalState
from atrox.providers.fake import Delay, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall
from atrox.tui.goalwatch import WatchState

SCRIPT = b"#!/bin/bash\ngrep -q 'return a + b' calc.py\n"
FIXED = "def add(a, b):\n    return a + b\n"
BROKEN = "def add(a, b):\n    return a - b\n"


def verifier_shell(files: Callable[[], dict[str, bytes]]) -> Callable[[FakeCall], ExecResult]:
    """Answers the verifier's commands like a sandbox would, from the fake's files."""

    def shell(fake: FakeCall) -> ExecResult:
        command = fake.cmd if isinstance(fake.cmd, str) else " ".join(fake.cmd)
        if "/bin/bash /tmp/atrox-goal-" in command:
            ok = b"return a + b" in files().get("/workspace/calc.py", b"")
            return ExecResult(exit_code=0 if ok else 1, stdout=b"" if ok else b"add is wrong\n")
        return ExecResult(exit_code=0)

    return shell


def goals_of(ui: Harness) -> Goals:
    session = ui.app.session
    return Goals(session.config, session.workspace)


async def new_goal(ui: Harness, *, verifier: bool) -> GoalId:
    """Define a goal through ``/goal new`` and return its id."""
    words = "Fix add() in calc.py"
    if verifier:
        (ui.app.session.workspace / "verify.sh").write_bytes(SCRIPT)
        words += " --verify verify.sh"
    await ui.send(f"/goal new {words}")
    await ui.wait_for(lambda: "as a draft" in ui.screen_text())
    (goal_id,) = goals_of(ui).store.ids()
    return goal_id


def stepped_aside(ui: Harness) -> bool:
    return ui.app.session.stepped_aside


def state_of(ui: Harness, goal_id: GoalId) -> GoalState:
    return goals_of(ui).store.load_record(goal_id).state


async def test_a_goal_is_supervised_here_and_the_chat_is_read_only_meanwhile(
    tmp_path: Path,
) -> None:
    files: list[dict[str, bytes]] = []
    async with running(
        tmp_path,
        # The goal's one work session: slow first, so the chat can be tried meanwhile.
        (Delay(1.5), *response(tool_calls=[call("write", path="calc.py", content=FIXED)])),
        response(tool_calls=[call("bash", command="python -m pytest -q")]),
        response(tool_calls=[call("goal_complete", summary="add fixed")]),
        response("Done."),
        # The UI's own turn, after the goal.
        response("back to you"),
        files={"calc.py": BROKEN},
        shell=verifier_shell(lambda: files[0]),
        permissions={"mode": "accept-edits"},
    ) as ui:
        files.append(ui.fakes.sandbox.backend.files)
        goal_id = await new_goal(ui, verifier=True)
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: "supervised here" in ui.screen_text())
        watch = ui.app.goal_watch
        assert watch is not None
        assert watch.state is WatchState.SUPERVISING
        assert stepped_aside(ui)
        # One writer per workspace: the chat does not start a turn while the goal runs.
        await ui.send("are you there?")
        await ui.wait_for(lambda: "the chat is read-only" in ui.screen_text())
        await ui.send("/undo")
        await ui.pilot.pause()
        assert not ui.app.busy
        await ui.wait_for(lambda: "is completed; the chat is yours again" in ui.screen_text())
        assert state_of(ui, goal_id) is GoalState.COMPLETED
        assert ui.app.goal_watch is None
        record = goals_of(ui).store.load_record(goal_id)
        assert record.sessions == 1
        assert record.last_verify is not None
        assert record.last_verify.passed
        # The goal's session wrote the handoff (memory) through its own manifest; the
        # UI's session reads the manifest again and keeps it.
        progress = ui.app.session.workspace / ".agent" / "progress.md"
        written = progress.read_bytes()
        assert written
        await ui.send("thanks")
        await ui.settle()
        assert progress.read_bytes() == written
        assert "restored" not in ui.screen_text()
        assert not stepped_aside(ui)
        last = ui.fakes.provider.calls[-1]
        assert last.messages[-1].text == "thanks"


async def test_goal_sessions_ask_for_approval_on_a_card_marked_with_the_goal(
    tmp_path: Path,
) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("goal_complete", summary="add fixed")]),
        response("Done."),
        files={"calc.py": BROKEN},
    ) as ui:
        goal_id = await new_goal(ui, verifier=False)
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        assert card.origin == f"goal {goal_id} (its work session)"
        await ui.wait_for(lambda: f"from goal {goal_id}" in ui.screen_text())
        await ui.pilot.press("1")
        # No verifier: the claim waits for the user's confirmation.
        await ui.wait_for(lambda: state_of(ui, goal_id) is GoalState.BLOCKED)
        await ui.wait_for(lambda: ui.app.goal_watch is None)
        assert ui.fakes.sandbox.backend.files["/workspace/calc.py"] == FIXED.encode()
        await ui.send(f"/goal confirm {goal_id}")
        await ui.wait_for(lambda: state_of(ui, goal_id) is GoalState.COMPLETED)


async def test_pause_and_resume_from_the_ui(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        (Delay(30.0), *response("never seen")),
        response(tool_calls=[call("goal_blocked", reason="needs a person")]),
        response("Blocked."),
    ) as ui:
        goal_id = await new_goal(ui, verifier=False)
        await ui.send(f"/goal start {goal_id}")
        # Paused while its session waits for the model (the slow first answer).
        await ui.wait_for(lambda: len(ui.fakes.provider.calls) == 1)
        await ui.send(f"/goal pause {goal_id}")
        await ui.wait_for(lambda: state_of(ui, goal_id) is GoalState.PAUSED)
        await ui.wait_for(lambda: ui.app.goal_watch is None)
        await ui.send(f"/goal resume {goal_id} carry on please")
        await ui.wait_for(lambda: state_of(ui, goal_id) is GoalState.BLOCKED)
        await ui.wait_for(lambda: ui.app.goal_watch is None)
        record = goals_of(ui).store.load_record(goal_id)
        assert record.blocked_reason == "needs a person"
        assert record.sessions == 2


async def test_closing_the_ui_pauses_the_goal_it_supervises(tmp_path: Path) -> None:
    async with running(tmp_path, (Delay(30.0), *response("never seen"))) as ui:
        goal_id = await new_goal(ui, verifier=False)
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: len(ui.fakes.provider.calls) == 1)
        await ui.app.leave()
        assert state_of(ui, goal_id) is GoalState.PAUSED
        assert not goals_of(ui).store.running(goal_id)


async def test_a_goal_supervised_elsewhere_is_followed_never_run_twice(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        goal_id = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(goal_id)
        lock = goals.store.run_lock(goal_id)
        lock.acquire()  # "atrox goal resume" in another terminal
        try:
            await ui.send(f"/goal resume {goal_id}")
            await ui.wait_for(lambda: "following it here" in ui.screen_text())
            watch = ui.app.goal_watch
            assert watch is not None
            assert watch.state is WatchState.VIEWING
            await ui.wait_for(lambda: "watching" in ui.screen_text())
            # The other supervisor's events are followed.
            event = {"type": "goal.progress", "status": "session 1 started", "seq": 1}
            goals.store.append_event(goal_id, json.dumps(event))
            await ui.wait_for(lambda: f"goal {goal_id}: session 1 started" in ui.screen_text())
            # Read-only here too, and nothing ran in this process.
            await ui.send("hello")
            await ui.wait_for(lambda: "the chat is read-only" in ui.screen_text())
            # Requests go to the other supervisor through the control file.
            await ui.send(f"/goal pause {goal_id}")
            await ui.wait_for(lambda: "asked the running supervisor" in ui.screen_text())
            taken = goals.store.take_request(goal_id)
            assert taken is not None
            assert taken[0] == "pause"
        finally:
            lock.release()
        await ui.wait_for(lambda: ui.app.goal_watch is None)
        await ui.wait_for(lambda: "the chat is yours again" in ui.screen_text())
        assert ui.fakes.provider.calls == []


async def test_a_goal_started_elsewhere_meanwhile_is_followed(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        goal_id = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(goal_id)
        lock = goals.store.run_lock(goal_id)
        lock.acquire()
        try:
            # Found by the UI's look for goals another process has started.
            await ui.wait_for(lambda: "supervised by another process" in ui.screen_text())
            assert ui.app.goal_running
            assert stepped_aside(ui)
            await ui.send("hello")
            await ui.wait_for(lambda: "the chat is read-only" in ui.screen_text())
            assert ui.fakes.provider.calls == []
        finally:
            lock.release()
        await ui.wait_for(lambda: not ui.app.goal_running)
