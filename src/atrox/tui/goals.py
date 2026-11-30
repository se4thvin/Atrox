"""``/goal``: the workspace's long-horizon goals, from inside the terminal UI.

::

    /goal                         list the goals and where they stand
    /goal status ID               one goal in detail
    /goal new OBJECTIVE [--verify PATH]
                                  define a goal (a draft); PATH is a script that
                                  exits 0 when the goal is met
    /goal start ID                start a draft and supervise it here
    /goal resume ID [MESSAGE]     carry on after a pause or a block (with a note for
                                  the next session), supervised here
    /goal watch ID                follow a goal another process supervises
    /goal pause ID | cancel ID    pause or cancel (its supervisor is asked)
    /goal wake ID                 wake a sleeping or waiting goal at once
    /goal extend ID [--sessions N] [--tokens N] [--time DURATION]
                                  raise the budget of a goal that ran out of one
    /goal confirm ID              confirm completion of a goal without verifier

**One writer per workspace.** ``/goal start`` and ``/goal resume`` run the goal's
supervisor in this process (``atrox.tui.goalwatch``), with live status above the
prompt and the approval requests of its work sessions as cards. If another process
already supervises the goal (its run lock is held), the UI follows it instead of
starting a second supervisor. Either way, while the goal runs the chat is
read-only: the UI's own session hands the workspace over (``Session.step_aside``)
and takes it back with its next turn, after the goal has ended. The integrity
manifest is re-read from disk by every holder, so the goal's witnessed memory writes
count for the UI's session afterwards (``atrox.safety.integrity``). Goal files this
UI writes are reported to that manifest too.
"""

import asyncio
import shlex
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol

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
    parse_duration,
    parse_tokens,
    sparing_lines,
    wait_lines,
)
from atrox.goals.store import MAX_SCRIPT_BYTES
from atrox.tui.blocks import NoticeKind
from atrox.tui.controls import Reply
from atrox.tui.exact import visible
from atrox.tui.goalwatch import GoalWatch
from atrox.tui.theme import Palette

__all__ = ["GOAL_ACTIONS", "GoalCommands", "GoalHost"]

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
    "watch",
    "extend",
)
_TITLE_CHARS: Final[int] = 80
_USAGE: Final[str] = (
    "/goal [list | status ID | new OBJECTIVE [--verify PATH] | start ID | "
    "resume ID [MESSAGE] | watch ID | pause ID | cancel ID | wake ID | "
    "extend ID [--sessions N] [--tokens N] [--time DURATION] | confirm ID]"
)
_EXTEND_USAGE: Final[str] = "/goal extend ID [--sessions N] [--tokens N] [--time DURATION]"


class GoalHost(Protocol):
    """What ``/goal`` needs from the UI to supervise or follow a goal (the app)."""

    @property
    def goal_watch(self) -> GoalWatch | None:
        """The goal the UI follows now, if any."""
        ...

    def goal_refusal(self) -> str | None:
        """Why the UI cannot take up a goal now (a turn runs, another goal does)."""
        ...

    async def follow_goal(self, goals: Goals, goal_id: GoalId, *, supervise: bool) -> None:
        """Supervise ``goal_id`` here, or follow the process that does."""
        ...


class GoalCommands:
    """Runs ``/goal`` for one session's workspace (see the module docstring)."""

    def __init__(
        self,
        session: Session,
        *,
        goals: Callable[[], Goals] | None = None,
        host: GoalHost | None = None,
    ) -> None:
        """Create the command over ``session``'s workspace and configuration.

        Args:
            session: The UI's session.
            goals: Builds the workspace's goals; default: plain ones over
                ``session``'s configuration and manifest.
            host: The UI that supervises and follows goals; without one, ``start``
                and ``resume`` only make the goal ready and say what to run.
        """
        self._session: Final[Session] = session
        self._factory: Final[Callable[[], Goals] | None] = goals
        self._host: Final[GoalHost | None] = host

    def _goals(self) -> Goals:
        if self._factory is not None:
            return self._factory()
        # Built like the session (also whether the user chose a permission mode).
        return Goals.for_session(self._session)

    def _watch_of(self, goal_id: GoalId) -> GoalWatch | None:
        """The UI's watch of ``goal_id``, while it follows it."""
        host = self._host
        watch = host.goal_watch if host is not None else None
        return watch if watch is not None and watch.active and watch.goal_id == goal_id else None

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
                return await asyncio.to_thread(self._list, goals, palette)
            if action == "new":
                return await self._new(goals, rest)
            if not rest:
                return Reply(_USAGE, NoticeKind.WARNING)
            goal_id = goals.store.find(rest[0])
            control = goals.control()
            if action == "status":
                return await asyncio.to_thread(self._status, goals, rest[0], palette)
            if action in ("start", "resume", "watch"):
                return await self._take_up(goals, action, goal_id, rest[1:])
            if action == "extend":
                return await _extend(control, goal_id, rest[1:])
            watch = self._watch_of(goal_id)
            if watch is not None and action in ("pause", "cancel", "wake"):
                message = await (
                    watch.pause()
                    if action == "pause"
                    else watch.cancel()
                    if action == "cancel"
                    else watch.wake()
                )
                return Reply(f"{goal_id}: {message}", NoticeKind.DONE)
            if action == "wake":
                outcome = await control.wake(goal_id)
                return Reply(f"{goal_id}: {outcome.message}", NoticeKind.DONE)
            if action in ("pause", "cancel", "confirm"):
                return await _simple(control, action, goal_id)
        except (AtroxError, OSError) as exc:
            return Reply(str(exc), NoticeKind.ERROR)
        return Reply(_USAGE, NoticeKind.WARNING)

    async def _take_up(  # noqa: PLR0911 - one answer per case
        self, goals: Goals, action: str, goal_id: GoalId, words: list[str]
    ) -> Reply:
        """``start``, ``resume`` and ``watch``: supervise the goal here, or follow it."""
        host = self._host
        control = goals.control()
        note = " ".join(words) or None
        if host is None:
            if action == "start":
                await control.activate(goal_id)
                return Reply(_run_hint(goals, goal_id, "started"), NoticeKind.DONE)
            if action == "resume":
                outcome = await control.unhold(goal_id, note)
                return Reply(_run_hint(goals, goal_id, outcome.message), NoticeKind.DONE)
            return Reply("this UI cannot follow goals", NoticeKind.WARNING)
        if self._watch_of(goal_id) is not None:
            return Reply(f"{goal_id} is already on screen (above the prompt)")
        refusal = host.goal_refusal()
        if refusal is not None:
            return Reply(refusal, NoticeKind.WARNING)
        # One active goal per workspace, whichever process runs it (probed in a thread).
        active = await asyncio.to_thread(goals.store.active_goal)
        if active is not None and active != goal_id:
            return Reply(
                f"{active} is running in this workspace: one goal at a time (/goal pause "
                f"{active} first, or /goal watch {active})",
                NoticeKind.WARNING,
            )
        if active == goal_id or await asyncio.to_thread(goals.store.running, goal_id):
            # Never a second supervisor: follow the one that runs.
            await host.follow_goal(goals, goal_id, supervise=False)
            return Reply(
                f"{goal_id} is supervised by another process: following it here (its "
                "approvals are asked there)",
                NoticeKind.DONE,
            )
        if action == "watch":
            return Reply(
                f"nobody supervises {goal_id} right now: /goal resume {goal_id} runs it here",
                NoticeKind.WARNING,
            )
        if action == "start":
            message = (await control.activate(goal_id)).message
        else:
            message = (await control.unhold(goal_id, note)).message
        await host.follow_goal(goals, goal_id, supervise=True)
        return Reply(
            f"{goal_id}: {message}; supervised here. The chat is read-only until the goal "
            "ends (/goal pause or /goal cancel stops it)",
            NoticeKind.DONE,
        )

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
            here = self._watch_of(record.goal_id)
            if here is not None:
                running = " (supervised here)" if here.supervising else " (followed here)"
            else:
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
            f"created {spec.goal_id} as a draft ({how}). /goal start {spec.goal_id} runs it "
            "here; budgets and criteria can be set with `atrox goal new` instead",
            NoticeKind.DONE,
        )


async def _extend(control: GoalControl, goal_id: GoalId, words: list[str]) -> Reply:
    """``/goal extend ID [--sessions N] [--tokens N] [--time DURATION]``."""
    amounts = {"--sessions": 0, "--tokens": 0, "--time": 0}
    pairs = list(zip(words[::2], words[1::2], strict=False))
    if len(words) % 2 or not pairs or any(flag not in amounts for flag, _ in pairs):
        return Reply(_EXTEND_USAGE, NoticeKind.WARNING)
    for flag, value in pairs:
        if flag == "--sessions":
            if not value.isdigit():
                return Reply(_EXTEND_USAGE, NoticeKind.WARNING)
            amounts[flag] = int(value)
        elif flag == "--tokens":
            amounts[flag] = parse_tokens(value)
        else:
            amounts[flag] = parse_duration(value)
    outcome = await control.extend(
        goal_id,
        sessions=amounts["--sessions"],
        tokens=amounts["--tokens"],
        wall_clock_s=amounts["--time"],
    )
    return Reply(f"{goal_id}: {outcome.message}; /goal resume {goal_id} runs it", NoticeKind.DONE)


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
