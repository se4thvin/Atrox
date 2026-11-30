"""``atrox goal ...``: define, run and oversee long-horizon goals.

The work is done by ``atrox.app.goalctl`` and ``atrox.goals``; this module asks for
what is missing, words the results and follows the goal's event stream.

``start`` and ``resume`` run the supervisor in the foreground and print the goal's
events as they happen. Ctrl+C once pauses the goal cleanly (the running session is
interrupted and writes its handoff); twice stops at once, and the goal carries on
from its state file with ``atrox goal resume``, as after a crash.

Exit codes: ``0`` done (the goal completed, or the command did what it said),
``1`` the goal failed or was cancelled, or the command could not be carried out,
``2`` a usage or configuration error, ``3`` the goal waits for you (paused or
blocked) or the supervisor stopped while it could still run.
"""

import asyncio
import contextlib
import difflib
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from atrox.app.fleet import FleetNotice, GoalFleet
from atrox.app.goalctl import Goals, mode_chosen
from atrox.app.paths import workspace_key
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.goalargs import GoalOptions
from atrox.cli.render import clean_text, visible_text
from atrox.cli.runtime import Runtime, load_settings
from atrox.core import AtroxError, ConfigError, GoalId, IdGenerator
from atrox.goals import (
    DEFAULT_BUDGETS,
    GOAL_FILE,
    GOALS_DIR,
    RUNNABLE_STATES,
    Budgets,
    GoalError,
    GoalFileError,
    GoalRecord,
    GoalSpec,
    GoalState,
    OwnedJob,
    criteria_from_lines,
    known_workspaces,
    parse_duration,
    parse_tokens,
    sparing_lines,
    wait_lines,
)
from atrox.goals.pins import pin_files
from atrox.goals.store import MAX_SCRIPT_BYTES, EventCursor

__all__ = ["run_goal"]

_OK: Final[int] = 0
_PROBLEM: Final[int] = 1
_USAGE: Final[int] = 2
_WAITING: Final[int] = 3
_TITLE_CHARS: Final[int] = 80
_WATCH_POLL_S: Final[float] = 0.5
_OUTPUT_LINES: Final[int] = 12
_CUT_OFF: Final[frozenset[str]] = frozenset({"crashed"})
_EXIT_FOR: Final[Mapping[GoalState, int]] = MappingProxyType(
    {
        GoalState.COMPLETED: _OK,
        GoalState.FAILED: _PROBLEM,
        GoalState.CANCELLED: _PROBLEM,
    }
)


async def run_goal(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """Run one ``atrox goal`` action and return its exit code."""
    options = invocation.goal if invocation.goal is not None else GoalOptions()
    try:
        settings = load_settings(invocation, runtime)
    except ConfigError as exc:
        console.error(str(exc))
        return _USAGE
    loaded = settings.loaded
    goals = Goals(
        loaded.config,
        settings.workspace,
        ignored=loaded.ignored,
        env=runtime.env,
        project_permissions=loaded.project_permissions,
        project_trusted=settings.workspace_trusted,
        wiring=runtime.wiring,
        mode_chosen=mode_chosen(loaded),
    )
    action = invocation.command.removeprefix("goal.")
    handler = _HANDLERS[action]
    try:
        return await handler(_Context(goals, options, invocation, runtime, console))
    except (AtroxError, OSError) as exc:
        console.error(str(exc))
        return _PROBLEM


@dataclass(frozen=True, slots=True)
class _Context:
    """What every action gets."""

    goals: Goals
    options: GoalOptions
    invocation: Invocation
    runtime: Runtime
    console: Console


Handler = Callable[[_Context], Awaitable[int]]


# --- new ------------------------------------------------------------------------------


def _ask(runtime: Runtime, console: Console, question: str) -> str:
    console.out(question)
    return runtime.stdin.readline().strip()


def _budgets(options: GoalOptions) -> Budgets:
    base = DEFAULT_BUDGETS
    return Budgets(
        wall_clock_s=(
            parse_duration(options.wall_clock) if options.wall_clock else base.wall_clock_s
        ),
        tokens=parse_tokens(options.tokens) if options.tokens else base.tokens,
        max_sessions=options.max_sessions or base.max_sessions,
        session_steps=options.session_steps or base.session_steps,
        no_progress_sessions=options.no_progress or base.no_progress_sessions,
        verify_timeout_s=(
            parse_duration(options.verify_timeout)
            if options.verify_timeout
            else base.verify_timeout_s
        ),
    )


async def _new(ctx: "_Context") -> int:  # noqa: PLR0911, PLR0912, PLR0915 - asks step by step
    goals = ctx.goals
    options = ctx.options
    runtime = ctx.runtime
    console = ctx.console
    interactive = runtime.stdin.isatty()
    objective = (options.objective or "").strip()
    if not objective and interactive:
        objective = _ask(runtime, console, "Objective (one paragraph): ")
    if not objective:
        console.error("a goal needs an objective (--objective TEXT)")
        return _USAGE
    criteria = criteria_from_lines(options.criteria)
    if not criteria and interactive:
        console.line("Success criteria, one per line; an empty line ends the list:")
        lines: list[str] = []
        while True:
            line = _ask(runtime, console, "  - ")
            if not line:
                break
            lines.append(line)
        criteria = criteria_from_lines(lines)
    if not criteria:
        console.error("a goal needs at least one success criterion (--criterion TEXT)")
        return _USAGE
    verify_path = options.verify
    if verify_path is None and not options.no_verify and interactive:
        answer = _ask(
            runtime,
            console,
            "Verifier script (exits 0 when the goal is met; empty for none, then you "
            "confirm completion yourself): ",
        )
        if answer:
            verify_path = Path(answer)
        else:
            options = replace(options, no_verify=True)
    if verify_path is None and not options.no_verify:
        console.error(
            "pass --verify PATH (a script that exits 0 when the goal is met) or --no-verify"
        )
        return _USAGE
    script: bytes | None = None
    if verify_path is not None:
        path = verify_path if verify_path.is_absolute() else runtime.cwd / verify_path
        if path.stat().st_size > MAX_SCRIPT_BYTES:
            console.error(f"{path} is larger than {MAX_SCRIPT_BYTES} bytes")
            return _USAGE
        script = path.read_bytes()
    if options.pins:
        if script is None:
            console.error("--pin needs a verifier (--verify PATH)")
            return _USAGE
        script = pin_files(script, goals.workspace, options.pins)
    try:
        budgets = _budgets(options)
    except GoalError as exc:
        console.error(str(exc))
        return _USAGE
    title = (options.title or objective.splitlines()[0]).strip()
    if len(title) > _TITLE_CHARS:
        title = title[: _TITLE_CHARS - 3].rstrip() + "..."
    clock = goals.clock
    spec = GoalSpec(
        goal_id=IdGenerator().goal_id(),
        title=title,
        created=clock.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        objective=objective,
        criteria=criteria,
        notes=(options.notes or "").strip(),
        has_verifier=script is not None,
        verify_network=options.verify_network,
        budgets=budgets,
    )
    control = goals.control()
    await control.create(spec, script)
    console.line(clean_text(f"created {spec.goal_id}: {spec.title}"))
    workspace_file = goals.store.workspace_file(spec.goal_id, GOAL_FILE)
    console.line(clean_text(f"  {workspace_file}"))
    if script is not None:
        console.line("  verify.sh approved; the supervisor only ever runs this copy")
    else:
        console.line("  no verifier: you confirm completion with `atrox goal confirm`")
    if not options.start:
        console.line(clean_text(f"start it with `atrox goal start {spec.goal_id}`"))
        return _OK
    await control.activate(spec.goal_id)
    return await _supervise(goals, spec.goal_id, runtime, console)


# --- listing and status ---------------------------------------------------------------


def _summary(goals: Goals, record: GoalRecord) -> dict[str, Any]:
    spec: GoalSpec | None
    try:
        spec, _ = goals.store.pristine(record.goal_id)
        title, budgets = spec.title, spec.budgets
    except GoalError:
        spec, title, budgets = None, "?", DEFAULT_BUDGETS
    return {
        "id": record.goal_id,
        "title": title,
        "state": record.state.value,
        "reason": record.reason,
        "sessions": record.sessions,
        "max_sessions": budgets.max_sessions,
        "tokens": record.tokens,
        "token_budget": budgets.tokens,
        "deadline": record.deadline,
        "running": goals.store.running(record.goal_id),
        "blocked_reason": record.blocked_reason,
        "last_verify": record.last_verify.to_json() if record.last_verify else None,
        "tainted": record.taint is not None,
        "permission_mode": goals.permission_mode(spec),
        "guardrails": goals.config.guardrails.enabled,
        "updated_at": record.updated_at,
    }


async def _list(ctx: "_Context") -> int:
    goals = ctx.goals
    invocation = ctx.invocation
    console = ctx.console
    rows = [_summary(goals, record) for record in goals.store.iter_records()]
    unapproved = list(goals.store.unapproved())
    if invocation.as_json:
        console.line(json.dumps({"goals": rows, "unapproved": unapproved}, ensure_ascii=False))
        return _OK
    if not rows and not unapproved:
        console.line("no goals in this workspace (`atrox goal new`)")
        return _OK
    for row in rows:
        running = " (running)" if row["running"] else ""
        console.line(
            clean_text(
                f"{row['id']}  {row['state']:<14} {row['sessions']:>3}/{row['max_sessions']} "
                f"sessions  {row['title']}{running}"
            )
        )
    for goal_id in unapproved:
        console.line(clean_text(f"{goal_id}  (not approved: `atrox goal approve {goal_id}`)"))
    return _OK


async def _status(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    invocation = ctx.invocation
    console = ctx.console
    if options.goal is None:
        return await _list(ctx)
    goal_id = goals.store.find(options.goal)
    record = goals.store.load_record(goal_id)
    row = _summary(goals, record)
    row["history"] = [entry.to_json() for entry in record.history]
    row["claim"] = record.claim.to_json() if record.claim else None
    job = _waited_job(goals, record)
    row["wake"] = record.wake.to_json() if record.wake else None
    row["jobs_note"] = record.jobs_note
    row["sandbox_note"] = record.sandbox_note
    owned = goals.store.job_registry(goal_id).running()
    row["sparing"] = [job.to_json() for job in owned]
    row["job"] = job.to_json() if job is not None else None
    row["owner"] = goals.store.owner(goal_id) if row["running"] else None
    row["outage"] = record.outage
    if invocation.as_json:
        console.line(json.dumps(row, ensure_ascii=False))
        return _OK
    lines = [
        f"{row['id']}: {row['title']}",
        f"  state     {row['state']}{' (a supervisor is running it)' if row['running'] else ''}",
        f"  why       {visible_text(row['reason'] or '-')}",
        f"  sessions  {row['sessions']} of {row['max_sessions']}",
        f"  tokens    {row['tokens']} of {row['token_budget']}",
        f"  deadline  {row['deadline'] or '- (starts when the goal starts)'}",
        f"  mode      {_mode_line(row)}",
    ]
    lines += _run_lines(row.get("owner"), record)
    if record.taint is not None:
        lines.append("  tainted   yes: later sessions start tainted (read untrusted content)")
    if record.blocked_reason:
        lines.append(f"  blocked   {visible_text(record.blocked_reason)}")
    if record.state in (GoalState.SLEEPING, GoalState.WAITING_ON_JOB):
        waiting = wait_lines(record, job)
        if waiting:
            lines.append(f"  idle      {waiting[0]}")
            lines += [f"  {line}" for line in waiting[1:]]
    for index, line in enumerate(sparing_lines(owned)):
        lines.append(f"  {'sparing' if index == 0 else '':<9} {line}")
    notes = (("jobs", record.jobs_note), ("sandbox", record.sandbox_note))
    lines += [f"  {name:<9} {note}" for name, note in notes if note]
    result = record.last_verify
    if result is not None:
        verdict = "passed" if result.passed else "failed"
        lines.append(f"  verifier  {verdict} at {result.at} (exit {result.exit_code})")
        if not result.passed and result.output.strip():
            tail = result.output.strip().splitlines()[-_OUTPUT_LINES:]
            lines += [f"            | {line}" for line in tail]
    for entry in record.history[-5:]:
        mark = "+" if entry.progress else " "
        # A session a crash cut off charged its tokens as it went, but
        # its step count was never reported.
        steps = "steps unknown" if entry.ended in _CUT_OFF else f"{entry.steps} steps"
        lines.append(
            f"  {mark} {entry.session_id}  {entry.ended:<12} {entry.tokens} tokens, {steps}"
        )
    for line in lines:
        console.line(clean_text(line))
    return _OK


def _mode_line(row: Mapping[str, Any]) -> str:
    """The work sessions' permission mode, as this configuration would run them."""
    if not row["guardrails"]:
        return f"{row['permission_mode']}, GUARDRAILS OFF (nothing asks, nothing is checked)"
    return (
        f"{row['permission_mode']} (unattended: what needs approval blocks the goal; "
        "in the TUI you are asked)"
    )


def _run_lines(owner: object, record: GoalRecord) -> list[str]:
    """Who runs the goal, and the outage it waits out (``atrox goal status``)."""
    lines: list[str] = []
    if isinstance(owner, dict) and owner.get("pid"):
        lines.append(
            f"  run by    process {owner.get('pid')} on {owner.get('host', '?')} "
            f"since {owner.get('since', '?')}"
        )
    if record.outage:
        lines.append(f"  outage    {record.outage} (waiting for it to end)")
    return lines


def _waited_job(goals: Goals, record: GoalRecord) -> OwnedJob | None:
    wake = record.wake
    if wake is None or wake.job_id is None:
        return None
    try:
        return goals.store.job_registry(record.goal_id).get(wake.job_id)
    except GoalError:
        return None


# --- running --------------------------------------------------------------------------


async def _start(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    runtime = ctx.runtime
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    record = goals.store.load_record(goal_id)
    if record.state is not GoalState.DRAFT:
        console.error(
            f"{goal_id} is {record.state.value}, not a draft: use `atrox goal resume {goal_id}`"
        )
        return _PROBLEM
    await goals.control().activate(goal_id)
    return await _supervise(goals, goal_id, runtime, console)


async def _resume(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    runtime = ctx.runtime
    console = ctx.console
    if options.all_goals:
        return await _resume_all(ctx)
    if options.all_workspaces or options.this_workspace or options.rescan:
        raise GoalError("--all-workspaces, --this-workspace and --rescan go with --all")
    goal_id = goals.store.find(_need(options))
    if goals.store.running(goal_id):
        console.error(f"{goal_id} is already running (`atrox goal watch {goal_id}`)")
        return _PROBLEM
    outcome = await goals.control().unhold(goal_id, options.message)
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    return await _supervise(goals, goal_id, runtime, console)


async def _resume_all(ctx: "_Context") -> int:
    """Run every runnable goal (of every workspace, or of this one) until all have stopped.

    ``--all`` covers every workspace that has goals (the ATROX home lists them), so
    the command the README and the login service run takes up every goal, wherever
    it was started from (#117); ``--this-workspace`` keeps to the current one.
    Ctrl+C stops every supervisor at once: the goals keep their states and the next
    ``resume --all`` takes them up again (the login service relies on that).
    """
    options = ctx.options
    console = ctx.console
    if options.goal is not None or options.message is not None:
        raise GoalError("--all takes no goal id and no --message")
    if options.this_workspace and options.all_workspaces:
        raise GoalError("--this-workspace and --all-workspaces exclude each other")
    rescan = float(parse_duration(options.rescan)) if options.rescan else None
    if rescan is not None and rescan < 1:
        raise GoalError("--rescan must be at least 1s")
    fleet_goals = [ctx.goals] if options.this_workspace else _all_workspaces(ctx)
    if not _confirm_workspaces(ctx, fleet_goals):
        console.err("atrox: nothing taken up (run with --yes, or --this-workspace)")
        return _PROBLEM
    loop = asyncio.get_running_loop()

    def tell(notice: FleetNotice) -> None:
        console.line(clean_text(f"{notice.goal_id}: {notice.event.value} ({notice.detail})"))

    fleet = GoalFleet(fleet_goals, notify=tell)
    task = asyncio.ensure_future(fleet.run(rescan_s=rescan))
    restore = ctx.runtime.on_interrupt(lambda: _soon(loop, task.cancel))
    try:
        try:
            results = await task
        except asyncio.CancelledError:
            console.err("atrox: stopped; the goals carry on with `atrox goal resume --all`")
            return _WAITING
    finally:
        restore()
    if not results:
        console.line(clean_text(_nothing_to_take_up(ctx, fleet_goals)))
        return _OK
    failed = [goal for goal, state in results.items() if state is None]
    return _PROBLEM if failed else _OK


def _confirm_workspaces(ctx: "_Context", fleet_goals: list[Goals]) -> bool:
    """Name the workspaces whose goals ``--all`` takes up; ask in a terminal (#117).

    A person at a terminal who runs ``--all`` (without ``--rescan``, ``--yes`` or
    ``--this-workspace``) is asked before goals of *other* workspaces start. A
    service, a script or a pipe (no terminal) goes ahead, as do ``--yes`` and
    ``--rescan`` (the login service's form).
    """
    console = ctx.console
    options = ctx.options
    runnable = [(goals.workspace, _runnable(goals)) for goals in fleet_goals]
    busy = [(workspace, count) for workspace, count in runnable if count]
    for workspace, count in busy:
        console.line(
            clean_text(f"taking up {count} goal{'s' if count != 1 else ''} in {workspace}")
        )
    here = workspace_key(ctx.goals.workspace)
    elsewhere = any(workspace_key(workspace) != here for workspace, _ in busy)
    if not elsewhere or options.this_workspace or options.yes or options.rescan:
        return True
    if not ctx.runtime.stdin.isatty():
        return True
    answer = _ask(ctx.runtime, console, "Take up the goals of these workspaces? [y/N] ")
    return answer.lower() in ("y", "yes")


def _nothing_to_take_up(ctx: "_Context", looked_at: list[Goals]) -> str:
    """What ``resume --all`` says when it took up nothing (and where else to look)."""
    stay = "paused, blocked and finished goals stay as they are"
    if not ctx.options.this_workspace:
        count = len(looked_at)
        return f"no goal to take up in {count} workspace{'s' if count != 1 else ''} ({stay})"
    here = ctx.goals.workspace
    elsewhere = sum(_runnable(goals) for goals in _all_workspaces(ctx)[1:])
    line = f"no goal to take up in {here} ({stay})"
    if elsewhere:
        line += (
            f"; {elsewhere} runnable goal{'s' if elsewhere != 1 else ''} in other "
            "workspaces: run `atrox goal resume --all` without --this-workspace"
        )
    return line


def _runnable(goals: Goals) -> int:
    """How many goals of ``goals`` could be taken up now (runnable, nobody runs them)."""
    store = goals.store
    count = 0
    for goal_id in store.ids():
        try:
            state = store.load_record(goal_id).state
        except GoalFileError:
            continue
        if state in RUNNABLE_STATES and not store.running(goal_id):
            count += 1
    return count


def _all_workspaces(ctx: "_Context") -> list[Goals]:
    """A :class:`Goals` for every workspace that has goals (its own configuration)."""
    found: list[Goals] = [ctx.goals]
    seen = {workspace_key(ctx.goals.workspace)}
    for _, workspace in known_workspaces(ctx.goals.paths.home / GOALS_DIR):
        key = workspace_key(workspace)
        if key in seen or not workspace.is_dir():
            continue
        seen.add(key)
        invocation = replace(ctx.invocation, workspace=workspace)
        try:
            settings = load_settings(invocation, ctx.runtime)
        except ConfigError as exc:
            ctx.console.error(f"{workspace}: {exc}")
            continue
        loaded = settings.loaded
        found.append(
            Goals(
                loaded.config,
                settings.workspace,
                ignored=loaded.ignored,
                env=ctx.runtime.env,
                project_permissions=loaded.project_permissions,
                project_trusted=settings.workspace_trusted,
                wiring=ctx.runtime.wiring,
                mode_chosen=mode_chosen(loaded),
            )
        )
    return found


async def _supervise(goals: Goals, goal_id: GoalId, runtime: Runtime, console: Console) -> int:
    """Run the supervisor in the foreground, printing the goal's events."""
    supervisor = goals.supervisor(goal_id)
    followed = _Followed(_events_end(goals, goal_id))
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(supervisor.run())
    presses = 0

    def press() -> None:
        nonlocal presses
        presses += 1
        if presses == 1:
            console.err("atrox: pausing the goal (Ctrl+C again to stop at once)")
            supervisor.request_pause("paused with Ctrl+C")
        else:
            task.cancel()

    restore = runtime.on_interrupt(lambda: _soon(loop, press))
    printer = asyncio.ensure_future(_follow(goals, goal_id, followed, console, as_json=False))
    try:
        try:
            final = await task
        except asyncio.CancelledError:
            console.err(f"atrox: stopped; the goal carries on with `atrox goal resume {goal_id}`")
            return _WAITING
    finally:
        restore()
        await asyncio.sleep(0)
        printer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await printer
        # What the printer had not printed yet: from where it stopped, not from the
        # start (which printed every line a second time, #119).
        _print_new(goals, goal_id, followed.position, console, as_json=False)
    return _EXIT_FOR.get(final, _WAITING)


# --- requests -------------------------------------------------------------------------


async def _pause(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    outcome = await goals.control().pause(goal_id, keep_jobs=options.keep_jobs)
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    return _OK


async def _cancel(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    outcome = await goals.control().cancel(goal_id)
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    return _OK


async def _wake(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    outcome = await goals.control().wake(goal_id)
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    return _OK


async def _confirm(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    outcome = await goals.control().confirm(goal_id)
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    return _OK


async def _approve(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    runtime = ctx.runtime
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    control = goals.control()
    known = goal_id in goals.store.ids()
    if known:
        old_text, new_text, old_script, new_script = control.changes(goal_id)
        diff = [
            *difflib.unified_diff(
                old_text.splitlines(),
                new_text.splitlines(),
                "approved/goal.md",
                "goal.md",
                lineterm="",
            ),
            *difflib.unified_diff(
                (old_script or b"").decode("utf-8", "replace").splitlines(),
                (new_script or b"").decode("utf-8", "replace").splitlines(),
                "approved/verify.sh",
                "verify.sh",
                lineterm="",
            ),
        ]
        if not diff:
            console.line(f"{goal_id}: the workspace copy is the approved definition")
            return _OK
        for line in diff:
            console.line(clean_text(line))
    else:
        spec, script = goals.store.read_workspace(goal_id)
        console.line(clean_text(f"{goal_id}: {spec.title} (written by hand; not approved yet)"))
        if script is not None:
            console.line("verify.sh:")
            for line in script.decode("utf-8", "replace").splitlines():
                console.line(clean_text(f"  {line}"))
    if not options.yes:
        if not runtime.stdin.isatty():
            console.error("approving needs a confirmation: run this in a terminal, or pass --yes")
            return _PROBLEM
        if _ask(runtime, console, "Approve as shown? [y/N] ").lower() not in ("y", "yes"):
            console.err("atrox: nothing approved")
            return _PROBLEM
    _, changed = await control.approve(goal_id)
    console.line(f"{goal_id}: {'approved' if changed else 'nothing changed'}")
    return _OK


async def _extend(ctx: "_Context") -> int:
    goals, options, console = ctx.goals, ctx.options, ctx.console
    goal_id = goals.store.find(_need(options))
    try:
        tokens = parse_tokens(options.tokens) if options.tokens else 0
        seconds = parse_duration(options.wall_clock) if options.wall_clock else 0
    except GoalError as exc:
        console.error(str(exc))
        return _USAGE
    outcome = await goals.control().extend(
        goal_id, tokens=tokens, wall_clock_s=seconds, sessions=options.sessions or 0
    )
    console.line(clean_text(f"{goal_id}: {outcome.message}"))
    console.line(clean_text(f"carry on with `atrox goal resume {goal_id}`"))
    return _OK


# --- watching -------------------------------------------------------------------------


async def _watch(ctx: "_Context") -> int:
    goals = ctx.goals
    options = ctx.options
    invocation = ctx.invocation
    runtime = ctx.runtime
    console = ctx.console
    goal_id = goals.store.find(_need(options))
    loop = asyncio.get_running_loop()
    task = asyncio.ensure_future(
        _follow(goals, goal_id, _Followed(EventCursor()), console, as_json=invocation.as_json)
    )
    restore = runtime.on_interrupt(lambda: _soon(loop, task.cancel))
    try:
        await task
    except asyncio.CancelledError:
        return _OK
    finally:
        restore()
    return _OK


def _events_end(goals: Goals, goal_id: GoalId) -> EventCursor:
    return goals.store.events_cursor(goal_id)


@dataclass(slots=True)
class _Followed:
    """How far a follower has printed a goal's event stream."""

    position: EventCursor


async def _follow(
    goals: Goals, goal_id: GoalId, followed: _Followed, console: Console, *, as_json: bool
) -> None:
    """Print the goal's events after ``followed``, until it is final and nothing runs it.

    ``followed.position`` moves past every line printed, so whoever stops the
    follower can print the rest without repeating anything.
    """
    clock = goals.clock
    while True:
        followed.position = _print_new(goals, goal_id, followed.position, console, as_json=as_json)
        record = goals.store.load_record(goal_id)
        final = record.state in (GoalState.COMPLETED, GoalState.FAILED, GoalState.CANCELLED)
        if final and not goals.store.running(goal_id):
            followed.position = _print_new(
                goals, goal_id, followed.position, console, as_json=as_json
            )
            return
        await clock.sleep(_WATCH_POLL_S)


def _print_new(
    goals: Goals,
    goal_id: GoalId,
    offset: EventCursor,
    console: Console,
    *,
    as_json: bool,
) -> EventCursor:
    lines, position = goals.store.follow_events(goal_id, offset)
    for line in lines:
        if as_json:
            console.line(line)
            continue
        text = _describe(line)
        if text is not None:
            console.line(visible_text(text))
    return position


def _describe(line: str) -> str | None:  # noqa: PLR0911 - one form per event type
    try:
        event = json.loads(line)
    except ValueError:
        return None
    if not isinstance(event, dict):
        return None
    kind = event.get("type")
    stamp = str(event.get("ts", ""))[11:19]
    if kind == "goal.progress":
        detail = f"  ({event['detail']})" if event.get("detail") else ""
        return f"{stamp}  {event.get('status')}{detail}"
    if kind == "goal.verified":
        verdict = "passed" if event.get("passed") else "FAILED"
        seconds = int(event.get("duration_ms") or 0) / 1000
        head = f"{stamp}  verify.sh {verdict} (exit {event.get('exit_code')}, {seconds:.1f}s)"
        if event.get("passed") or not str(event.get("output", "")).strip():
            return head
        tail = str(event["output"]).strip().splitlines()[-_OUTPUT_LINES:]
        return "\n".join([head, *(f"          | {item}" for item in tail)])
    if kind == "warning":
        return f"{stamp}  warning: {event.get('message')}"
    if kind == "goal.started":
        return f"{stamp}  supervising {event.get('goal_id')} ({event.get('status')})"
    if kind == "goal.ended":
        detail = f": {event['detail']}" if event.get("detail") else ""
        return f"{stamp}  supervisor stopped, goal {event.get('outcome')}{detail}"
    return None


def _soon(loop: asyncio.AbstractEventLoop, callback: Callable[[], object]) -> None:
    """Hand ``callback`` to the event loop (from a signal handler)."""
    loop.call_soon_threadsafe(callback)


def _need(options: GoalOptions) -> str:
    if not options.goal:
        raise GoalError("name the goal (its id, or a unique start of it)")
    return options.goal


_HANDLERS: Final[Mapping[str, Handler]] = MappingProxyType(
    {
        "new": _new,
        "list": _list,
        "status": _status,
        "start": _start,
        "resume": _resume,
        "pause": _pause,
        "cancel": _cancel,
        "confirm": _confirm,
        "wake": _wake,
        "approve": _approve,
        "watch": _watch,
        "extend": _extend,
    }
)
