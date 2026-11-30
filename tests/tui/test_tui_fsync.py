"""The terminal UI on a slow disk: the event loop keeps running while files are flushed (#107).

``FsyncProbe`` makes every ``os.fsync`` slow, as on the Windows runners where one
took up to 1.2 s, and tells which ones ran on the event loop's thread. A heartbeat
task on the app's loop measures how long the loop was held at a time.
"""

import asyncio
import itertools
import json
import os
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from test_tui_goals import BROKEN, FIXED, goals_of, new_goal, verifier_shell
from tui_fixtures import call, running

from atrox.core.testing import FsyncProbe
from atrox.goals import GoalState
from atrox.providers.fake import response


class Heartbeat:
    """Ticks every 10 ms on the running loop; :attr:`largest_gap` is the longest stall."""

    def __init__(self) -> None:
        self.ticks: list[float] = []

    async def run(self) -> None:
        while True:
            self.ticks.append(time.perf_counter())
            await asyncio.sleep(0.01)

    @property
    def largest_gap(self) -> float:
        pairs = itertools.pairwise(self.ticks)
        return max((later - earlier for earlier, later in pairs), default=0.0)


@asynccontextmanager
async def beating() -> AsyncIterator[Heartbeat]:
    heart = Heartbeat()
    task = asyncio.ensure_future(heart.run())
    try:
        yield heart
    finally:
        task.cancel()


def lines_of(path: Path, keep: Callable[[dict[str, object]], bool]) -> list[dict[str, object]]:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return [record for record in records if keep(record)]


async def test_a_turn_on_a_slow_disk_never_stalls_the_ui(tmp_path: Path) -> None:
    slow_s = 0.5
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="notes.txt", content="hello")]),
        response("written"),
        permissions={"mode": "accept-edits"},
    ) as ui:
        with FsyncProbe(delay_s=slow_s) as probe:
            async with beating() as heart:
                await ui.send("write the notes")
                await ui.wait_for(lambda: "written" in ui.screen_text(), limit_s=60)
                await ui.settle(limit_s=60)
        # The turn flushed its files (session log, action log through the integrity
        # manifest, trace), each flush taking half a second ...
        assert len(probe.calls) >= 3
        # ... in worker threads: the UI's loop was never held for one.
        assert probe.on_loop == ()
        assert heart.largest_gap < slow_s * 0.8
        # And in order: by the time the turn was over on screen, its record and the
        # action's line were on disk.
        session = ui.app.session
        log = next(session.paths.sessions.glob("*.jsonl"))
        assert lines_of(log, lambda record: record.get("record") == "turn")
        actions = "".join(
            path.read_text(encoding="utf-8")
            for path in (session.workspace / ".agent" / "log").glob("*.md")
        )
        assert 'write path="notes.txt"' in actions


async def test_a_goal_supervised_on_a_slow_disk_leaves_the_ui_responsive(tmp_path: Path) -> None:
    slow_s = 0.05
    files: list[dict[str, bytes]] = []
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="calc.py", content=FIXED)]),
        response(tool_calls=[call("bash", command="python -m pytest -q")]),
        response(tool_calls=[call("goal_complete", summary="add fixed")]),
        response("Done."),
        files={"calc.py": BROKEN},
        shell=verifier_shell(lambda: files[0]),
        permissions={"mode": "accept-edits"},
    ) as ui:
        files.append(ui.fakes.sandbox.backend.files)
        goal_id = await new_goal(ui, verifier=True)
        with FsyncProbe(delay_s=slow_s) as probe:
            async with beating() as heart:
                await ui.send(f"/goal start {goal_id}")
                await ui.wait_for(
                    lambda: "is completed; the chat is yours again" in ui.screen_text(),
                    limit_s=120,
                )
        assert goals_of(ui).store.load_record(goal_id).state is GoalState.COMPLETED
        # About a hundred flushes, nearly all of them off the loop. Left on it, one
        # each: the UI's session handing the workspace over (`Session.step_aside`)
        # and the supervisor's synchronous `SessionControls` callbacks (the work
        # session's id, and its spend after each model response).
        assert len(probe.calls) >= 50
        # One atomic write is one flush on Windows, two elsewhere (the directory).
        assert len(probe.on_loop) <= (5 if os.name == "nt" else 10)
        assert heart.largest_gap < 1.0
