"""``/goal``: the workspace's long-horizon goals, from inside the terminal UI.

::

    /goal                         list the goals and where they stand
    /goal status ID               one goal in detail
    /goal new OBJECTIVE [--verify PATH]
                                  define a goal (a draft); PATH is a script that
                                  exits 0 when the goal is met
    /goal start ID                start a draft
    /goal pause ID | cancel ID    pause or cancel (a running supervisor is asked)
    /goal wake ID                 wake a sleeping or waiting goal at once
    /goal resume ID [MESSAGE]     carry on after a pause or a block, with a note
    /goal confirm ID              confirm completion of a goal without verifier

The supervisor itself runs in a terminal of its own (``atrox goal resume ID``), not
inside this UI: its work sessions write the workspace's memory and goal files, and
two sessions working on one workspace at the same time would each take the other's
writes for foreign changes (``atrox.safety.integrity``). So ``/goal start`` and
``/goal resume`` make the goal ready and say what to run. Goal files this UI
writes are reported to this session's integrity manifest, so the session does not
undo them.
"""

import shlex
from pathlib import Path
from typing import Final

from rich.console import Group, RenderableType
from rich.table import Table
from rich.text import Text

from atrox.app import Session
from atrox.app.goalctl import Goals
from atrox.core import AtroxError, GoalId, IdGenerator
from atrox.goals import (
    DEFAULT_BUDGETS,
    GoalControl,
    GoalError,
    GoalSpec,
    GoalState,
    sparing_lines,
    wait_lines,
)
from atrox.goals.store import MAX_SCRIPT_BYTES
from atrox.tui.blocks import NoticeKind
from atrox.tui.controls import Reply
from atrox.tui.exact import visible
from atrox.tui.theme import Palette

__all__ = ["GOAL_ACTIONS", "GoalCommands"]

GOAL_ACTIONS: Final[tuple[str, ...]] = (
    "list",
    "status",
    "new",
    "start",
    "pause",
    "resume",
    "cancel",
    "confirm",
    "wake",
)
_TITLE_CHARS: Final[int] = 80
_USAGE: Final[str] = (
    "/goal [list | status ID | new OBJECTIVE [--verify PATH] | start ID | pause ID | "
    "resume ID [MESSAGE] | cancel ID | confirm ID | wake ID]"
)


class GoalCommands:
    """Runs ``/goal`` for one session's workspace (see the module docstring)."""

    def __init__(self, session: Session) -> None:
        """Create the command over ``session``'s workspace and configuration."""
        self._session: Final[Session] = session

    def _goals(self) -> Goals:
        session = self._session
        return Goals(session.config, session.workspace, witness=session.integrity_witness)

    async def run(self, argument: str, palette: Palette) -> Reply:  # noqa: PLR0911 - one per action
        """Run ``/goal ARGUMENT``."""
        try:
            words = shlex.split(argument)
        except ValueError:
            return Reply(_USAGE, NoticeKind.WARNING)
        action = words[0] if words else "list"
        rest = words[1:]
        goals = self._goals()
        try:
            if action == "list":
                return self._list(goals, palette)
            if action == "new":
                return await self._new(goals, rest)
            if not rest:
                return Reply(_USAGE, NoticeKind.WARNING)
            goal_id = goals.store.find(rest[0])
            control = goals.control()
            if action == "status":
                return self._status(goals, rest[0], palette)
            if action == "start":
                await control.activate(goal_id)
                return Reply(_run_hint(goals, goal_id, "started"), NoticeKind.DONE)
            if action == "resume":
                note = " ".join(rest[1:]) or None
                outcome = await control.unhold(goal_id, note)
                return Reply(_run_hint(goals, goal_id, outcome.message), NoticeKind.DONE)
            if action == "wake":
                outcome = await control.wake(goal_id)
                return Reply(f"{goal_id}: {outcome.message}", NoticeKind.DONE)
            if action in ("pause", "cancel", "confirm"):
                return await _simple(control, action, goal_id)
        except (AtroxError, OSError) as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        return Reply(_USAGE, NoticeKind.WARNING)

    def _list(self, goals: Goals, palette: Palette) -> Reply:
        records = list(goals.store.iter_records())
        unapproved = goals.store.unapproved()
        if not records and not unapproved:
            return Reply("no goals in this workspace: /goal new OBJECTIVE")
        table = Table.grid(padding=(0, 2))
        for style in (palette.muted, palette.accent, palette.foreground, palette.foreground):
            table.add_column(style=style)
        for record in records:
            try:
                title = goals.store.pristine(record.goal_id)[0].title
            except GoalError:
                title = "?"
            running = " (running)" if goals.store.running(record.goal_id) else ""
            table.add_row(
                record.goal_id,
                record.state.value + running,
                f"{record.sessions} sessions",
                visible(title),
            )
        for goal_id in unapproved:
            table.add_row(goal_id, "not approved", "", "atrox goal approve " + goal_id)
        return Reply(table)

    def _status(self, goals: Goals, text: str, palette: Palette) -> Reply:
        goal_id = goals.store.find(text)
        record = goals.store.load_record(goal_id)
        spec, _ = goals.store.pristine(goal_id)
        parts: list[RenderableType] = [
            Text(f"{goal_id}: {visible(spec.title)}", style=f"bold {palette.foreground}"),
            Text(f"state: {record.state.value} ({visible(record.reason or '-')})"),
            Text(
                f"sessions {record.sessions} of {spec.budgets.max_sessions}, tokens "
                f"{record.tokens} of {spec.budgets.tokens}"
            ),
        ]
        if record.blocked_reason:
            parts.append(Text(f"blocked: {visible(record.blocked_reason)}", style=palette.warning))
        if record.taint is not None:
            parts.append(Text("tainted: later sessions start tainted", style=palette.warning))
        if record.state in (GoalState.SLEEPING, GoalState.WAITING_ON_JOB):
            wake = record.wake
            job = None
            if wake is not None and wake.job_id is not None:
                try:
                    job = goals.store.job_registry(goal_id).get(wake.job_id)
                except GoalError:
                    job = None
            for line in wait_lines(record, job):
                parts.append(Text(visible(line), style=palette.muted))
        for line in sparing_lines(goals.store.job_registry(goal_id).running()):
            parts.append(Text(f"sparing: {visible(line)}", style=palette.muted))
        if record.jobs_note:
            parts.append(Text(f"jobs: {visible(record.jobs_note)}", style=palette.muted))
        result = record.last_verify
        if result is not None:
            verdict = "passed" if result.passed else "failed"
            parts.append(Text(f"verifier: {verdict} (exit {result.exit_code}) at {result.at}"))
            if not result.passed and result.output.strip():
                tail = "\n".join(result.output.strip().splitlines()[-8:])
                parts.append(Text(visible(tail), style=palette.muted))
        return Reply(Group(*parts))

    async def _new(self, goals: Goals, words: list[str]) -> Reply:
        script: bytes | None = None
        if "--verify" in words:
            index = words.index("--verify")
            if index + 1 >= len(words):
                return Reply("--verify needs the path of a script", NoticeKind.WARNING)
            path = Path(words[index + 1])
            path = path if path.is_absolute() else goals.workspace / path
            if path.stat().st_size > MAX_SCRIPT_BYTES:
                return Reply(f"{path} is too large for a verifier", NoticeKind.WARNING)
            script = path.read_bytes()
            words = words[:index] + words[index + 2 :]
        objective = " ".join(words).strip()
        if not objective:
            return Reply("/goal new OBJECTIVE [--verify PATH]", NoticeKind.WARNING)
        title = objective if len(objective) <= _TITLE_CHARS else objective[:77].rstrip() + "..."
        criteria: tuple[str, ...] = ("the objective is met as described",)
        if script is not None:
            criteria = (*criteria, "the goal's verifier passes")
        spec = GoalSpec(
            goal_id=IdGenerator().goal_id(),
            title=title,
            created=goals.clock.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
            objective=objective,
            criteria=criteria,
            has_verifier=script is not None,
            budgets=DEFAULT_BUDGETS,
        )
        await goals.control().create(spec, script)
        how = (
            "verify.sh approved"
            if script is not None
            else "no verifier: you confirm completion (/goal confirm)"
        )
        return Reply(
            f"created {spec.goal_id} as a draft ({how}). /goal start {spec.goal_id} makes it "
            "ready; budgets and criteria can be set with `atrox goal new` instead",
            NoticeKind.DONE,
        )


async def _simple(control: GoalControl, action: str, target: GoalId) -> Reply:
    if action == "pause":
        outcome = await control.pause(target)
    elif action == "cancel":
        outcome = await control.cancel(target)
    else:
        outcome = await control.confirm(target)
    kind = NoticeKind.DONE if outcome.state is not GoalState.FAILED else NoticeKind.WARNING
    return Reply(f"{target}: {outcome.message}", kind)


def _run_hint(goals: Goals, goal_id: GoalId, what: str) -> str:
    if goals.store.running(goal_id):
        return f"{goal_id}: {what}; its supervisor is running"
    return (
        f"{goal_id}: {what}. Run `atrox goal resume {goal_id}` in another terminal to "
        "supervise it, and leave this session idle while it works (both would write "
        "the same memory files)"
    )
