"""Goals supervised inside the terminal UI (#73), over a scripted model and a fake sandbox.

The goal's supervisor runs in the UI's process, its work sessions built like the
UI's session (same fakes); a goal another process supervises is simulated by
holding its run lock (an operating-system lock: exclusive between two objects in
one process too).
"""

import asyncio
import json
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from tui_fixtures import Harness, call, running

from atrox.app.goalctl import Goals
from atrox.core import AtroxError, GoalId
from atrox.goals import GoalError, GoalState
from atrox.providers.fake import Delay, response
from atrox.safety import AuditLog, TaintSources
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall
from atrox.tui.goalwatch import GoalWatch, WatchState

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


class Elsewhere:
    """The locks a supervisor in another process holds (taken by other objects here)."""

    def __init__(self, goals: Goals, goal_id: GoalId) -> None:
        self.run = goals.store.run_lock(goal_id)
        self.workspace = goals.store.workspace_lock()
        self.run.acquire()
        self.workspace.acquire()
        goals.store.mark_active(goal_id)

    def release(self) -> None:
        self.workspace.release()
        self.run.release()


def stepped_aside(ui: Harness) -> bool:
    return ui.app.session.stepped_aside


def state_of(ui: Harness, goal_id: GoalId) -> GoalState:
    return goals_of(ui).store.load_record(goal_id).state


async def test_a_goal_is_supervised_here_and_the_chat_is_read_only_meanwhile(
    tmp_path: Path,
) -> None:
    T0 = time.monotonic()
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
        print('T', round(time.monotonic()-T0,2), 'await ui.send(f"/goal start {goal_id}")', flush=True)
        await ui.send(f"/goal start {goal_id}")
        print('T', round(time.monotonic()-T0,2), 'await ui.wait_for(lambda: "supervised here" in ui.', flush=True)
        await ui.wait_for(lambda: "supervised here" in ui.screen_text())
        watch = ui.app.goal_watch
        assert watch is not None
        assert watch.state is WatchState.SUPERVISING
        assert stepped_aside(ui)
        # One writer per workspace: the chat does not start a turn while the goal runs.
        print('T', round(time.monotonic()-T0,2), 'await ui.send("are you there?")', flush=True)
        await ui.send("are you there?")
        print('T', round(time.monotonic()-T0,2), 'await ui.wait_for(lambda: "the chat is read-only" ', flush=True)
        await ui.wait_for(lambda: "the chat is read-only" in ui.screen_text())
        print('T', round(time.monotonic()-T0,2), 'await ui.send("/undo")', flush=True)
        await ui.send("/undo")
        print('T', round(time.monotonic()-T0,2), 'await ui.pilot.pause()', flush=True)
        await ui.pilot.pause()
        assert not ui.app.busy
        print('T', round(time.monotonic()-T0,2), 'await ui.wait_for(lambda: "is completed; the chat ', flush=True)
        try:
            await ui.wait_for(lambda: "is completed; the chat is yours again" in ui.screen_text())
        except AssertionError:
            print("DIAG-T", round(time.monotonic()-T0,2), flush=True)
            print("DIAG-EVENTS", goals_of(ui).store.events_path(goal_id).read_text(encoding="utf-8"), flush=True)
            print("DIAG-RECORD", goals_of(ui).store.load_record(goal_id), flush=True)
            print("DIAG-SCREEN", ui.screen_text(), flush=True)
            import faulthandler, sys
            faulthandler.dump_traceback(sys.stdout)
            for t in asyncio.all_tasks():
                t.print_stack(limit=6, file=sys.stdout)
            raise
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
        print('T', round(time.monotonic()-T0,2), 'await ui.send("thanks")', flush=True)
        await ui.send("thanks")
        print('T', round(time.monotonic()-T0,2), 'await ui.settle()', flush=True)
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
        lock = Elsewhere(goals, goal_id)  # "atrox goal resume" in another terminal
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
        lock = Elsewhere(goals, goal_id)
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


async def test_a_queued_message_does_not_start_a_turn_while_a_goal_runs(tmp_path: Path) -> None:
    async with running(tmp_path, (Delay(30.0), *response("never seen"))) as ui:
        goal_id = await new_goal(ui, verifier=False)
        ui.app.session.queue("queued before the goal")
        ui.app.show_queue()
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: len(ui.fakes.provider.calls) == 1)
        # Enter on an empty prompt would send the queued message: not while the goal runs.
        await ui.pilot.press("enter")
        await ui.wait_for(lambda: "the chat is read-only" in ui.screen_text())
        assert ui.app.queued == ["queued before the goal"]
        assert not ui.app.busy
        assert len(ui.fakes.provider.calls) == 1
        await ui.send(f"/goal pause {goal_id}")
        await ui.wait_for(lambda: ui.app.goal_watch is None)


async def test_a_session_that_stepped_aside_starts_no_turn_while_a_goal_runs(
    tmp_path: Path,
) -> None:
    async with running(tmp_path, response("back")) as ui:
        goal_id = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(goal_id)
        session = ui.app.session
        session.step_aside()
        lock = Elsewhere(goals, goal_id)
        try:
            with pytest.raises(AtroxError, match="only writer"):
                await session.run("hello")
            with pytest.raises(AtroxError, match="only writer"):
                session.take_back()
            assert stepped_aside(ui)
        finally:
            lock.release()
        result = await session.run("hello")  # the goal has stopped: the turn takes it back
        assert result.text == "back"
        assert not stepped_aside(ui)


async def test_only_one_goal_runs_in_a_workspace(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        first = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(first)
        await ui.send("/goal new Another objective")
        await ui.wait_for(lambda: len(goals_of(ui).store.ids()) == 2)
        (second,) = [g for g in goals_of(ui).store.ids() if g != first]
        lock = Elsewhere(goals, first)
        try:
            await ui.send(f"/goal start {second}")
            await ui.wait_for(lambda: "one goal at a time" in ui.screen_text())
            assert state_of(ui, second) is GoalState.DRAFT
            await ui.wait_for(lambda: ui.app.goal_running)  # the first one is followed
            watch = ui.app.goal_watch
            assert watch is not None
            assert watch.goal_id == first
            # Following never replaces the goal on screen.
            with pytest.raises(GoalError, match="one goal at a time"):
                await ui.app.follow_goal(goals, second, supervise=False)
            assert ui.app.goal_watch is watch
        finally:
            lock.release()
        await ui.wait_for(lambda: not ui.app.goal_running)
        assert ui.fakes.provider.calls == []


async def test_a_card_carries_the_goals_taint_from_its_state_file(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("goal_blocked", reason="stop here")]),
        response("Blocked."),
        files={"calc.py": BROKEN},
    ) as ui:
        goal_id = await new_goal(ui, verifier=False)
        store = goals_of(ui).store
        record = store.load_record(goal_id)
        record.taint = TaintSources.workspace("/elsewhere").to_json()
        store.save_record(record)
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        assert card.tainted
        await ui.pilot.press("3")
        await ui.wait_for(lambda: ui.app.goal_watch is None)


async def test_a_hard_stop_pauses_the_goal_as_a_pause_would(tmp_path: Path) -> None:
    async with running(tmp_path, (Delay(30.0), *response("never seen"))) as ui:
        goal_id = await new_goal(ui, verifier=False)
        await ui.send(f"/goal start {goal_id}")
        await ui.wait_for(lambda: len(ui.fakes.provider.calls) == 1)
        watch = ui.app.goal_watch
        assert watch is not None
        # The supervisor does not stop in time: it is cancelled, then paused by hand.
        await watch.stop("paused: the terminal UI closed", wait_s=0.0)
        assert state_of(ui, goal_id) is GoalState.PAUSED
        assert not goals_of(ui).store.running(goal_id)
        actions = [
            r.action
            for r in AuditLog(ui.app.session.paths.audit, clock=goals_of(ui).clock).records()
        ]
        assert "goal.transition" in actions


async def test_the_event_tail_survives_truncation_and_replacement(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        goal_id = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(goal_id)
        watch = GoalWatch(goals, goal_id, supervise=False)
        await watch.start()
        store = goals.store

        def event(seq: int, status: str) -> str:
            return json.dumps({"type": "goal.progress", "status": status, "seq": seq})

        start = store.load_record(goal_id).event_seq
        for n in range(3):
            store.append_event(goal_id, event(start + n, f"step {n}"))
        view = await watch.poll()
        assert [line.text for line in view.lines] == ["step 0", "step 1", "step 2"]
        # Cut short and carried on: only what is new is shown.
        path = store.events_path(goal_id)
        path.write_bytes(b"")
        store.append_event(goal_id, event(start + 3, "step 3"))
        view = await watch.poll()
        assert [line.text for line in view.lines] == ["step 3"]
        # Replaced by a stream that started over: all of it is new.
        path.unlink()
        store.append_event(goal_id, event(1, "fresh start"))
        view = await watch.poll()
        assert [line.text for line in view.lines] == ["fresh start"]


def rewrite_in_place(path: Path, lines: list[str]) -> None:
    """Truncate ``path`` and write ``lines`` into the same file (same inode)."""
    with open(path, "r+b") as handle:
        handle.truncate(0)
        handle.write("".join(f"{line}\n" for line in lines).encode())


async def test_a_replaced_event_stream_on_the_same_inode_is_read_from_its_start(
    tmp_path: Path,
) -> None:
    # Linux gives a deleted file's inode to the next new file at once; rewriting the
    # file in place forces that reuse on every platform (same device, inode and
    # creation time), with the new stream longer than what was read of the old one.
    async with running(tmp_path) as ui:
        goal_id = await new_goal(ui, verifier=False)
        goals = goals_of(ui)
        await goals.control().activate(goal_id)
        watch = GoalWatch(goals, goal_id, supervise=False)
        await watch.start()
        store = goals.store

        def event(seq: int, status: str) -> str:
            return json.dumps({"type": "goal.progress", "status": status, "seq": seq})

        start = store.load_record(goal_id).event_seq
        store.append_event(goal_id, event(start + 10, "old"))
        view = await watch.poll()
        assert [line.text for line in view.lines] == ["old"]
        path = store.events_path(goal_id)
        before = path.stat()
        long = "a fresh start " + "x" * before.st_size  # longer than all that was read
        fresh = [event(1, long), event(2, "then more")]
        rewrite_in_place(path, fresh)
        after = path.stat()
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
        assert after.st_size > before.st_size
        view = await watch.poll()
        assert [line.text for line in view.lines] == [long, "then more"]
        # And the stream carries on from there as usual.
        store.append_event(goal_id, event(3, "next"))
        view = await watch.poll()
        assert [line.text for line in view.lines] == ["next"]
