"""The parser of ``atrox goal``: long-horizon goals with a supervisor.

Kept apart from :mod:`atrox.cli.args` like :mod:`atrox.cli.opsargs`; it imports
nothing from ATROX's lower layers. The grammar::

    atrox goal new [--objective TEXT] [--title TEXT] [--criterion TEXT ...]
                   [--verify PATH | --no-verify] [--verify-network] [--pin PATH ...]
                   [--notes TEXT]
                   [--wall-clock DUR] [--tokens N] [--max-sessions N]
                   [--session-steps N] [--no-progress N] [--verify-timeout DUR]
                   [--start]
    atrox goal list [--json]
    atrox goal status [ID] [--json]
    atrox goal start ID
    atrox goal resume ID [--message TEXT]
    atrox goal resume --all [--this-workspace | --yes] [--rescan DUR]
    atrox goal pause ID [--keep-jobs]
    atrox goal cancel ID
    atrox goal wake ID
    atrox goal watch ID [--json]
    atrox goal approve ID [--yes]
    atrox goal confirm ID
    atrox goal extend ID [--tokens N] [--wall-clock DUR] [--sessions N]
"""

import argparse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

__all__ = ["GOAL_COMMANDS", "GoalOptions", "add_goal_commands", "goal_options"]

GOAL_COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "goal.new",
        "goal.list",
        "goal.status",
        "goal.start",
        "goal.resume",
        "goal.pause",
        "goal.cancel",
        "goal.wake",
        "goal.watch",
        "goal.approve",
        "goal.confirm",
        "goal.extend",
    }
)
"""The :attr:`~atrox.cli.args.Invocation.command` values of ``atrox goal``."""

AddOptions = Callable[[argparse.ArgumentParser], None]


@dataclass(frozen=True, slots=True)
class GoalOptions:
    """The options of ``atrox goal ...``.

    Attributes:
        goal: The goal id (or a unique start of it).
        objective: ``new --objective``.
        title: ``new --title``.
        criteria: ``new --criterion`` (repeatable).
        verify: ``new --verify``: the script to copy in as ``verify.sh``.
        no_verify: ``new --no-verify``: a goal a person confirms.
        verify_network: ``new --verify-network``: the verifier may use the network.
        pins: ``new --pin``: workspace files whose hashes ``verify.sh`` checks.
        notes: ``new --notes``.
        wall_clock: ``new --wall-clock``.
        tokens: ``new --tokens``.
        max_sessions: ``new --max-sessions``.
        session_steps: ``new --session-steps``.
        no_progress: ``new --no-progress``.
        verify_timeout: ``new --verify-timeout``.
        start: ``new --start``: start the goal at once.
        sessions: ``extend --sessions``: work sessions to add.
        message: ``resume --message``: a note for the next session.
        yes: ``approve --yes``: approve without asking; ``resume --all --yes``: take
            up the goals of other workspaces without asking.
        keep_jobs: ``pause --keep-jobs``: leave the goal's background jobs running.
        all_goals: ``resume --all``: every runnable goal of every workspace with goals.
        all_workspaces: ``resume --all --all-workspaces``: what ``--all`` does anyway
            (kept for service files written before #117).
        this_workspace: ``resume --all --this-workspace``: only this workspace's goals.
        rescan: ``resume --all --rescan``: keep running, looking again this often.
    """

    goal: str | None = None
    objective: str | None = None
    title: str | None = None
    criteria: tuple[str, ...] = ()
    verify: Path | None = None
    no_verify: bool = False
    verify_network: bool = False
    pins: tuple[str, ...] = ()
    notes: str | None = None
    wall_clock: str | None = None
    tokens: str | None = None
    max_sessions: int | None = None
    session_steps: int | None = None
    no_progress: int | None = None
    verify_timeout: str | None = None
    start: bool = False
    sessions: int | None = None
    message: str | None = None
    yes: bool = False
    keep_jobs: bool = False
    all_goals: bool = False
    all_workspaces: bool = False
    this_workspace: bool = False
    rescan: str | None = None


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _goal_id(parser: argparse.ArgumentParser, *, optional: bool = False) -> None:
    parser.add_argument(
        "goal",
        metavar="ID",
        nargs="?" if optional else None,
        help="the goal (its id, or a unique start of it)",
    )


def add_goal_commands(commands: Any, add_config_options: AddOptions) -> None:  # noqa: PLR0915 - one parser per action
    """Add ``atrox goal`` and its actions to ``commands`` (``add_subparsers()``)."""
    goal = commands.add_parser(
        "goal",
        help="long-horizon goals: a supervisor runs sessions until a verifier passes",
        description="A goal outlives any single session: a supervisor runs fresh work "
        "sessions, each rebuilt from the goal file, the handoff and the todo list, and "
        "completes the goal only when its verify.sh passes.",
        allow_abbrev=False,
    )
    sub = goal.add_subparsers(dest="action", metavar="ACTION", required=True)

    new = sub.add_parser(
        "new",
        help="define a goal (asks for what is missing when run in a terminal)",
        allow_abbrev=False,
    )
    new.add_argument("--objective", metavar="TEXT", help="what should be achieved")
    new.add_argument("--title", metavar="TEXT", help="one line (default: from the objective)")
    new.add_argument(
        "--criterion",
        dest="criteria",
        metavar="TEXT",
        action="append",
        default=[],
        help="a success criterion (repeat for several)",
    )
    verify = new.add_mutually_exclusive_group()
    verify.add_argument(
        "--verify",
        metavar="PATH",
        type=Path,
        help="a script that exits 0 when the goal is met; it is copied and approved now",
    )
    verify.add_argument(
        "--no-verify",
        action="store_true",
        help="no verifier: you confirm completion yourself (`atrox goal confirm`)",
    )
    new.add_argument(
        "--pin",
        dest="pins",
        metavar="PATH",
        action="append",
        default=[],
        help="a workspace file the agent must not change (its hash is checked first by "
        "verify.sh; repeat for several, e.g. the tests)",
    )
    new.add_argument(
        "--verify-network",
        action="store_true",
        help="give the verifier's container a network (it has none by default)",
    )
    new.add_argument("--notes", metavar="TEXT", help="free text for the agent")
    budgets = new.add_argument_group("budgets (over all sessions together)")
    budgets.add_argument("--wall-clock", metavar="DUR", help="e.g. 8h, 2d (default 1d)")
    budgets.add_argument("--tokens", metavar="N", help="e.g. 2000000 or 2M (default 5M)")
    budgets.add_argument("--max-sessions", metavar="N", type=_positive, help="(default 20)")
    budgets.add_argument(
        "--session-steps", metavar="N", type=_positive, help="model requests per session (60)"
    )
    budgets.add_argument(
        "--no-progress",
        metavar="N",
        type=_positive,
        help="sessions in a row without progress before the goal waits for you (3)",
    )
    budgets.add_argument("--verify-timeout", metavar="DUR", help="how long verify.sh may run (10m)")
    new.add_argument("--start", action="store_true", help="start the goal right away")
    add_config_options(new)

    listing = sub.add_parser("list", help="the goals of this workspace")
    listing.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    add_config_options(listing)

    status = sub.add_parser("status", help="where a goal stands (without ID: all of them)")
    _goal_id(status, optional=True)
    status.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    add_config_options(status)

    pause = sub.add_parser(
        "pause",
        help="pause a goal (a running supervisor stops its session cleanly; the goal's "
        "background jobs are stopped)",
    )
    _goal_id(pause)
    pause.add_argument(
        "--keep-jobs", action="store_true", help="leave the goal's background jobs running"
    )
    add_config_options(pause)

    for name, text in (
        ("start", "start a draft and run its supervisor here until it stops"),
        ("cancel", "cancel a goal for good (its background jobs are stopped)"),
        ("confirm", "confirm the completion of a goal that has no verifier"),
        ("wake", "wake a sleeping goal, or one waiting for a job, at once"),
    ):
        parser = sub.add_parser(name, help=text)
        _goal_id(parser)
        add_config_options(parser)

    resume = sub.add_parser(
        "resume",
        help="carry on with a goal: after a pause, a block, a crash or a reboot",
    )
    _goal_id(resume, optional=True)
    resume.add_argument(
        "--message", metavar="TEXT", help="a note for the next session (an answer, a hint)"
    )
    resume.add_argument(
        "--all",
        dest="all_goals",
        action="store_true",
        help="every goal that can run and nobody runs, in every workspace that has goals "
        "(paused and blocked ones stay); for running at login",
    )
    resume.add_argument(
        "--yes",
        action="store_true",
        help="with --all: do not ask before taking up goals of other workspaces",
    )
    resume.add_argument(
        "--this-workspace",
        action="store_true",
        help="with --all: only the goals of this directory's workspace",
    )
    resume.add_argument(
        "--all-workspaces",
        action="store_true",
        help="with --all: every workspace that has goals (what --all does anyway; kept "
        "for older service files)",
    )
    resume.add_argument(
        "--rescan",
        metavar="DUR",
        help="with --all: never stop; look for goals to take up again this often (5m)",
    )
    add_config_options(resume)

    watch = sub.add_parser("watch", help="follow a goal's events as they happen")
    _goal_id(watch)
    watch.add_argument("--json", dest="as_json", action="store_true", help="the raw JSONL lines")
    add_config_options(watch)

    extend = sub.add_parser(
        "extend",
        help="raise the budgets of a goal that failed because one ran out (then resume it)",
    )
    _goal_id(extend)
    extend.add_argument("--tokens", metavar="N", help="tokens to add, e.g. 1M")
    extend.add_argument("--wall-clock", metavar="DUR", help="time to add, e.g. 4h")
    extend.add_argument("--sessions", metavar="N", type=_positive, help="sessions to add")
    add_config_options(extend)

    approve = sub.add_parser(
        "approve",
        help="approve the goal files as they are in the workspace now (after editing them)",
    )
    _goal_id(approve)
    approve.add_argument("--yes", action="store_true", help="approve without asking")
    add_config_options(approve)


def goal_options(values: Mapping[str, Any]) -> GoalOptions | None:
    """Pick the parsed values of ``atrox goal``; ``None`` for other commands."""
    if values.get("group") != "goal":
        return None
    return GoalOptions(
        goal=values.get("goal"),
        objective=values.get("objective"),
        title=values.get("title"),
        criteria=tuple(values.get("criteria") or ()),
        verify=values.get("verify"),
        no_verify=bool(values.get("no_verify")),
        verify_network=bool(values.get("verify_network")),
        pins=tuple(values.get("pins") or ()),
        notes=values.get("notes"),
        wall_clock=values.get("wall_clock"),
        tokens=values.get("tokens"),
        max_sessions=values.get("max_sessions"),
        session_steps=values.get("session_steps"),
        no_progress=values.get("no_progress"),
        verify_timeout=values.get("verify_timeout"),
        start=bool(values.get("start")),
        sessions=values.get("sessions"),
        message=values.get("message"),
        yes=bool(values.get("yes")),
        keep_jobs=bool(values.get("keep_jobs")),
        all_goals=bool(values.get("all_goals")),
        all_workspaces=bool(values.get("all_workspaces")),
        this_workspace=bool(values.get("this_workspace")),
        rescan=values.get("rescan"),
    )
