"""The ``atrox`` command line: its parser and the parsed result.

Built on :mod:`argparse` from the standard library: the command line is small, a
dependency would have to be imported on every start, and ``atrox --help`` should
answer at once. For the same reason this module imports nothing from ATROX's lower
layers (no pydantic, no HTTP client); the commands import what they need when they
run.

The grammar::

    atrox [options]                         open the terminal UI
    atrox [options] -p TASK                 run one task headless
    atrox [options] --resume ID [-p TASK]   continue a stored session (no -p: in the UI)
    atrox [options] --continue [-p TASK]    continue this workspace's last session
    atrox sessions list|show|resume|fork
    atrox config show [--sources]
    atrox sandbox up|down|status|shell
    atrox trust [DIR] | --list | --revoke [DIR]
    atrox doctor
    atrox eval run [--suite S] [--tasks T] [--repeat N] [--out DIR] | report R | compare A B
    atrox mcp|hooks|plugin|undo|rewind|snapshots|audit|integrity|memory|skills ...
        (atrox.cli.opsargs)

The configuration options (``--model``, ``--sandbox`` ...) are accepted before and
after a subcommand. They become the ``overrides`` of ``load_config``, the last and
strongest configuration source.
"""

import argparse
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from atrox import __version__
from atrox.cli.goalargs import GOAL_COMMANDS, GoalOptions, add_goal_commands, goal_options
from atrox.cli.opsargs import OPS_COMMANDS, add_ops_commands, ops_command, ops_values

__all__ = [
    "COMMANDS",
    "PROVIDER_KINDS",
    "Invocation",
    "build_parser",
    "config_overrides",
    "parse",
]

PROVIDER_KINDS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "chat_completions": "chat_completions",
        "openai": "chat_completions",
        "local": "chat_completions",
        "anthropic": "anthropic",
        "claude": "anthropic",
    }
)
"""What ``--provider`` accepts, and the ``provider.kind`` each name stands for."""

COMMANDS: Final[frozenset[str]] = frozenset(
    {
        "run",
        "interactive",
        "sessions.list",
        "sessions.show",
        "sessions.resume",
        "sessions.fork",
        "config.show",
        "sandbox.up",
        "sandbox.down",
        "sandbox.status",
        "sandbox.shell",
        "trust.add",
        "trust.list",
        "trust.revoke",
        "doctor",
        "eval.run",
        "eval.report",
        "eval.compare",
        "eval.tbench",
        *OPS_COMMANDS,
        *GOAL_COMMANDS,
    }
)
"""Every value :attr:`Invocation.command` can take."""

_DESCRIPTION: Final[str] = "ATROX: a local-LLM-first agent harness for the terminal."
_EPILOG: Final[str] = """\
examples:
  atrox                                      open the terminal UI in this directory
  atrox -p "fix the failing test"            run one task; events as JSONL when piped
  atrox -p "explain this repo" --format text human-readable output
  atrox --continue -p "now add a test"       carry on with this directory's last session
  atrox sessions list                        stored sessions of this directory
  atrox doctor                               check Docker, the sandbox and the model server
  atrox undo                                 take back the agent's last write step
  atrox goal new --verify check.sh --start   a long-horizon goal, done when check.sh passes

exit codes of -p: 0 done, 1 failed, 2 usage or startup error,
3 stopped at a limit (resumable), 130 interrupted.
"""


@dataclass(frozen=True, slots=True)
class Invocation:
    """One parsed command line.

    Attributes:
        command: What to do; one of :data:`COMMANDS`. ``interactive`` is ``atrox``
            with nothing to run.
        prompt: The task of ``-p``; ``-`` means "read it from standard input".
        output_format: ``--format``, or ``None`` to follow the configuration.
        resume: The session ``--resume`` (or ``sessions resume``) names.
        continue_last: Whether ``--continue`` was given.
        workspace: ``--workspace``, or ``None`` for the current directory.
        trust_project: Whether ``--trust-project`` was given.
        show_reasoning: ``--show-reasoning``, or ``None`` to follow the
            configuration.
        overrides: The configuration options, as a nested mapping for
            ``load_config``.
        session: The session a ``sessions`` subcommand works on.
        at: ``sessions fork --at``: how many messages to copy.
        all_workspaces: ``sessions list --all``.
        sources: ``config show --sources``.
        as_json: ``--json`` of the listing commands.
        build: ``sandbox up --build``.
        replace: ``sandbox up --replace``.
        volumes: ``sandbox down --volumes``.
        path: The directory of ``atrox trust``; ``None`` means the workspace.
        suites: ``eval run --suite``: the suites to run; empty means all.
        task_names: ``eval run --tasks``: the tasks to run; empty means all.
        repeat: ``eval run --repeat``: runs per task.
        parallel: ``eval run --parallel``: most runs at the same time.
        out: ``eval run --out``: the directory for the results.
        tasks_dir: ``eval run --tasks-dir``: the directory holding the suites.
        work_dir: ``eval run --work-dir``: where temporary workspaces are created.
        eval_home: ``eval run --eval-home``: the ATROX home of the runs.
        replay: ``eval run --replay``: play the tasks' scripted solutions.
        eval_resume: ``eval run --resume``: continue the evaluation in ``--out``.
        no_fail: ``eval run --no-fail``: failed runs do not make the exit code 1.
        results: The results files of ``eval report`` (one) and ``eval compare`` (two).
        dataset: ``eval tbench --dataset``: the Harbor dataset, ``name@version``.
        subset: ``eval tbench --subset``: how many tasks of the ranking to run.
        timeout_multiplier: ``eval tbench --timeout-multiplier``: Harbor's factor
            for every task timeout.
        list_only: ``eval tbench --list``: print the chosen tasks, run nothing.
        names: The names of ``mcp trust|login|import`` and the snapshot ids of
            ``snapshots diff``.
        steps: ``rewind N``.
        force: ``undo --force`` / ``rewind --force``.
        probe: ``mcp list --probe``.
        apply: ``memory garden --apply``.
        overwrite: ``mcp import --overwrite``.
        dry_run: ``mcp import --dry-run``.
        everything: ``mcp trust --all``.
        revoke: ``mcp trust --revoke``.
        tool: ``mcp trust --tool``: the names are changed tools.
        fingerprint: ``mcp trust --fingerprint``: the definition that was shown.
        options: ``plugin install --set``: ``KEY=VALUE`` values of plugin options.
        keep_data: ``plugin remove --keep-data``.
        goal: The options of ``atrox goal ...``; ``None`` for other commands.
    """

    command: str
    prompt: str | None = None
    output_format: str | None = None
    resume: str | None = None
    continue_last: bool = False
    workspace: Path | None = None
    trust_project: bool = False
    show_reasoning: bool | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    session: str | None = None
    at: int | None = None
    all_workspaces: bool = False
    sources: bool = False
    as_json: bool = False
    build: bool = False
    replace: bool = False
    volumes: bool = False
    path: Path | None = None
    suites: tuple[str, ...] = ()
    task_names: tuple[str, ...] = ()
    repeat: int = 1
    parallel: int = 1
    out: Path | None = None
    tasks_dir: Path | None = None
    work_dir: Path | None = None
    eval_home: Path | None = None
    replay: bool = False
    eval_resume: bool = False
    no_fail: bool = False
    results: tuple[Path, ...] = ()
    dataset: str | None = None
    subset: int | None = None
    timeout_multiplier: float = 1.0
    list_only: bool = False
    names: tuple[str, ...] = ()
    steps: int | None = None
    force: bool = False
    probe: bool = False
    apply: bool = False
    overwrite: bool = False
    dry_run: bool = False
    everything: bool = False
    revoke: bool = False
    tool: bool = False
    fingerprint: str | None = None
    options: tuple[str, ...] = ()
    keep_data: bool = False
    goal: GoalOptions | None = None


def _names(text: str) -> list[str]:
    """Split a comma-separated list of names."""
    return [name.strip() for name in text.split(",") if name.strip()]


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _non_negative(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    """Add the options that override configuration.

    Every default is ``SUPPRESS``: an option that was not given leaves no attribute
    behind, so a subcommand's parser cannot overwrite a value given before the
    subcommand.
    """
    group = parser.add_argument_group("configuration (overrides config files and environment)")
    suppress = argparse.SUPPRESS
    group.add_argument(
        "--workspace",
        metavar="DIR",
        type=Path,
        default=suppress,
        help="the project directory to work on (default: the current directory)",
    )
    group.add_argument("--model", metavar="ID", default=suppress, help="model id to request")
    group.add_argument(
        "--provider",
        choices=sorted(PROVIDER_KINDS),
        default=suppress,
        help="API to speak: chat_completions (alias openai, local) or anthropic (alias claude)",
    )
    group.add_argument(
        "--base-url",
        metavar="URL",
        default=suppress,
        help="root URL of the model server (default: http://localhost:1234/v1, LM Studio)",
    )
    group.add_argument(
        "--sandbox",
        choices=("docker", "host"),
        default=suppress,
        help="where tool commands run: the docker sandbox (default) or this machine",
    )
    group.add_argument(
        "--max-steps",
        metavar="N",
        type=_positive,
        default=suppress,
        help="most model requests in one turn",
    )
    group.add_argument(
        "--no-guardrails",
        action="store_true",
        default=suppress,
        help="turn the guardrails off (guardrails.mode = off): no approval prompts, no "
        "policy checks. The sandbox stays on unless --sandbox host is given too",
    )
    group.add_argument(
        "--permission-mode",
        choices=("default", "accept-edits", "plan"),
        default=suppress,
        help="what runs without asking (permissions.mode): default asks before file "
        "edits, accept-edits lets edits inside the workspace through, plan allows "
        "read-only tools only. A headless run (-p) and a goal's sessions use "
        "accept-edits unless a mode is set, because there a question is a denial",
    )
    group.add_argument(
        "--trust-project",
        action="store_true",
        default=suppress,
        help="apply security-sensitive settings from this project's .atrox/config.toml "
        "for this run only (`atrox trust` remembers the decision)",
    )


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    suppress = argparse.SUPPRESS
    group = parser.add_argument_group("running a task")
    group.add_argument(
        "-p",
        "--print",
        dest="prompt",
        metavar="TASK",
        default=suppress,
        help="run TASK to completion without a UI and exit (`-` reads it from stdin)",
    )
    group.add_argument(
        "--format",
        dest="output_format",
        choices=("jsonl", "text"),
        default=suppress,
        help="output of -p: the event stream as JSONL, or text for people "
        "(default: text on a terminal, jsonl when piped)",
    )
    group.add_argument(
        "--show-reasoning",
        action="store_true",
        default=suppress,
        help="show the model's reasoning in text output",
    )


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915 - one block per command
    """Build the argument parser of the ``atrox`` command."""
    parser = argparse.ArgumentParser(
        prog="atrox",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    _add_run_options(parser)
    resume = parser.add_argument_group("continuing a session")
    resume.add_argument(
        "--resume",
        metavar="SESSION",
        default=argparse.SUPPRESS,
        help="continue a stored session (an id, or an unambiguous start or end of one): "
        "in the terminal UI, or headless with -p. Without -p and without a terminal an "
        "interrupted turn is carried on",
    )
    resume.add_argument(
        "-c",
        "--continue",
        dest="continue_last",
        action="store_true",
        default=argparse.SUPPRESS,
        help="continue the most recent session of this workspace",
    )
    _add_config_options(parser)
    commands = parser.add_subparsers(dest="group", metavar="COMMAND", title="commands")

    sessions = commands.add_parser(
        "sessions", help="list, show, resume and fork stored sessions", allow_abbrev=False
    )
    sessions_sub = sessions.add_subparsers(dest="action", metavar="ACTION", required=True)
    listing = sessions_sub.add_parser(
        "list", help="list the sessions of this workspace", allow_abbrev=False
    )
    listing.add_argument("--all", dest="all_workspaces", action="store_true", help="all workspaces")
    listing.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    _add_config_options(listing)
    show = sessions_sub.add_parser("show", help="show a session's turns", allow_abbrev=False)
    show.add_argument("session", metavar="SESSION")
    show.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    _add_config_options(show)
    resume_cmd = sessions_sub.add_parser(
        "resume", help="continue a session (same as --resume)", allow_abbrev=False
    )
    resume_cmd.add_argument("session", metavar="SESSION")
    _add_run_options(resume_cmd)
    _add_config_options(resume_cmd)
    fork = sessions_sub.add_parser(
        "fork", help="copy a session into a new one and print its id", allow_abbrev=False
    )
    fork.add_argument("session", metavar="SESSION")
    fork.add_argument(
        "--at",
        metavar="N",
        type=_non_negative,
        default=None,
        help="copy only the first N messages (default: all)",
    )
    _add_config_options(fork)

    config = commands.add_parser("config", help="show the configuration", allow_abbrev=False)
    config_sub = config.add_subparsers(dest="action", metavar="ACTION", required=True)
    config_show = config_sub.add_parser(
        "show", help="print the effective configuration", allow_abbrev=False
    )
    config_show.add_argument(
        "--sources",
        action="store_true",
        help="say where each value comes from, and which settings were ignored",
    )
    config_show.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    _add_config_options(config_show)

    sandbox = commands.add_parser(
        "sandbox", help="manage the sandbox container", allow_abbrev=False
    )
    sandbox_sub = sandbox.add_subparsers(dest="action", metavar="ACTION", required=True)
    up = sandbox_sub.add_parser(
        "up", help="create and start the container (builds the image if needed)", allow_abbrev=False
    )
    up.add_argument("--build", action="store_true", help="rebuild the image first")
    up.add_argument(
        "--replace",
        action="store_true",
        help="take over a container that is running for another workspace",
    )
    _add_config_options(up)
    down = sandbox_sub.add_parser("down", help="remove the container", allow_abbrev=False)
    down.add_argument(
        "--volumes", action="store_true", help="also delete its package volume (pip, npm installs)"
    )
    _add_config_options(down)
    _add_config_options(
        sandbox_sub.add_parser("status", help="show the container's state", allow_abbrev=False)
    )
    _add_config_options(
        sandbox_sub.add_parser("shell", help="open a shell in the container", allow_abbrev=False)
    )

    doctor = commands.add_parser(
        "doctor", help="check Docker, the sandbox, the model server and the configuration"
    )
    _add_config_options(doctor)

    trust = commands.add_parser(
        "trust",
        help="trust a project, so the security-sensitive settings of its config apply",
        description="Trust a project directory: the security-sensitive settings of its "
        ".atrox/config.toml (guardrails, sandbox, provider address ...) then apply. Trust "
        "holds for the file as it is now; if it changes, the project must be trusted again.",
        allow_abbrev=False,
    )
    trust.add_argument(
        "path",
        metavar="DIR",
        nargs="?",
        type=Path,
        default=None,
        help="the project directory (default: the workspace)",
    )
    trust_action = trust.add_mutually_exclusive_group()
    trust_action.add_argument(
        "--list", dest="trust_list", action="store_true", help="list the trusted projects"
    )
    trust_action.add_argument("--revoke", action="store_true", help="stop trusting the project")
    trust.add_argument(
        "--json", dest="as_json", action="store_true", help="with --list: one JSON object"
    )
    _add_config_options(trust)
    _add_eval_commands(commands)
    add_ops_commands(commands, _add_config_options)
    add_goal_commands(commands, _add_config_options)
    return parser


def _add_eval_commands(commands: Any) -> None:
    """Add ``atrox eval run|report|compare``."""
    evals = commands.add_parser(
        "eval",
        help="run the evaluation suites and report on their results",
        description="Run evaluation tasks (evals/tasks/<suite>/<task>/), each in a fresh "
        "sandbox workspace, and report pass rates with confidence intervals.",
        allow_abbrev=False,
    )
    sub = evals.add_subparsers(dest="action", metavar="ACTION", required=True)
    run = sub.add_parser(
        "run",
        help="run tasks and write results.json and a summary table",
        description="Run every chosen task --repeat times. Exit code 0 if every run "
        "passed; 1 if a run failed, ended in an infrastructure error or was not made; 2 "
        "for a usage error.",
        allow_abbrev=False,
    )
    run.add_argument(
        "--suite",
        dest="suites",
        metavar="NAME[,NAME]",
        type=_names,
        action="extend",
        default=[],
        help="only these suites (default: all)",
    )
    run.add_argument(
        "--tasks",
        dest="task_names",
        metavar="TASK[,TASK]",
        type=_names,
        action="extend",
        default=[],
        help="only these tasks: a task id, or suite/task-id",
    )
    run.add_argument("--repeat", metavar="N", type=_positive, default=1, help="runs per task")
    run.add_argument(
        "--parallel",
        metavar="N",
        type=_positive,
        default=1,
        help="most runs at the same time (default 1; keep 1 for a single-slot model server)",
    )
    run.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        default=None,
        help="directory for results.json, summary.md, sessions and traces (default: "
        "<atrox home>/evals/<time>); one that holds results needs --resume",
    )
    run.add_argument(
        "--resume",
        dest="eval_resume",
        action="store_true",
        help="continue the evaluation in --out: judged runs are kept; missing runs and "
        "infrastructure errors are made",
    )
    run.add_argument(
        "--no-fail",
        dest="no_fail",
        action="store_true",
        help="exit with 0 even if runs failed (infrastructure errors still give 1)",
    )
    run.add_argument(
        "--tasks-dir",
        metavar="DIR",
        type=Path,
        default=None,
        help="the directory holding the suites (default: ./evals/tasks)",
    )
    run.add_argument(
        "--eval-home",
        metavar="DIR",
        type=Path,
        default=None,
        help="the ATROX home of the runs: its config.toml, mcp.json, skills/ and "
        "user/ (the home directory sessions see) are used, and the sessions and "
        "traces go there. Default: an empty home under --out, so no setting, "
        "skill or MCP server of this machine's user affects the results",
    )
    run.add_argument(
        "--work-dir",
        metavar="DIR",
        type=Path,
        default=None,
        help="where the temporary workspaces are created (default: the system's)",
    )
    run.add_argument(
        "--replay",
        action="store_true",
        help="no model and no Docker: play each task's replay.json against an "
        "in-memory sandbox (tests the runner, not a model)",
    )
    _add_config_options(run)
    report = sub.add_parser("report", help="print the summary of a results file")
    report.add_argument("results", metavar="RESULTS", type=Path, nargs=1)
    report.add_argument("--json", dest="as_json", action="store_true", help="one JSON object")
    compare = sub.add_parser("compare", help="compare two results files task by task")
    compare.add_argument("results", metavar="RESULTS", type=Path, nargs=2)
    _add_tbench_command(sub)


def _add_tbench_command(sub: Any) -> None:
    """Add ``atrox eval tbench``."""
    tbench = sub.add_parser(
        "tbench",
        help="run Terminal-Bench tasks through Harbor (needs the tbench extra)",
        description="Run Terminal-Bench tasks with ATROX as a Harbor agent, each in the "
        "task's own container, and print the pass rate. Default: the weekly 20-task "
        "subset of Terminal-Bench 2.1. Needs pip install 'atrox[tbench]' (Python 3.12+) "
        "and Docker. Exit code 0 if every trial was judged, 1 if a trial ended in an "
        "infrastructure error, 2 for a usage error.",
        allow_abbrev=False,
    )
    tbench.add_argument(
        "--dataset",
        metavar="NAME@VERSION",
        default=None,
        help="the Harbor registry dataset (default: terminal-bench/terminal-bench-2-1@6)",
    )
    choice = tbench.add_mutually_exclusive_group()
    choice.add_argument(
        "--subset",
        metavar="N",
        type=_positive,
        default=None,
        help="the first N tasks of the deterministic ranking (default 20: the weekly subset)",
    )
    choice.add_argument(
        "--tasks",
        dest="task_names",
        metavar="TASK[,TASK]",
        type=_names,
        action="extend",
        default=[],
        help="exactly these tasks (short names like fix-git, or full names)",
    )
    tbench.add_argument(
        "--repeat", metavar="N", type=_positive, default=1, help="attempts per task"
    )
    tbench.add_argument(
        "--parallel",
        metavar="N",
        type=_positive,
        default=1,
        help="trials at the same time (default 1; keep 1 for a single-slot model server)",
    )
    tbench.add_argument(
        "--out",
        metavar="DIR",
        type=Path,
        default=None,
        help="Harbor's job directory (default: <atrox home>/evals/tbench-<time>); the "
        "same directory again resumes the job",
    )
    tbench.add_argument(
        "--eval-home",
        metavar="DIR",
        type=Path,
        default=None,
        help="the ATROX home of the trials: its config.toml is used, sessions and "
        "traces go there (default: <out>/home, empty)",
    )
    tbench.add_argument(
        "--timeout-multiplier",
        metavar="X",
        type=_positive_float,
        default=1.0,
        help="multiply every task timeout (a local model is slower than a hosted one)",
    )
    tbench.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="print the chosen tasks and the equivalent harbor command; run nothing",
    )
    _add_config_options(tbench)


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def config_overrides(namespace: argparse.Namespace) -> dict[str, Any]:
    """Turn the configuration options of a parsed command line into ``overrides``.

    Only options that were given appear, so everything else keeps the value of the
    configuration files and the environment.
    """
    values = vars(namespace)
    overrides: dict[str, dict[str, Any]] = {}

    def put(section: str, key: str, value: object) -> None:
        overrides.setdefault(section, {})[key] = value

    if "model" in values:
        put("provider", "model", values["model"])
    if "provider" in values:
        put("provider", "kind", PROVIDER_KINDS[values["provider"]])
    if "base_url" in values:
        put("provider", "base_url", values["base_url"])
    if "sandbox" in values:
        put("sandbox", "backend", values["sandbox"])
    if "workspace" in values:
        put("sandbox", "workspace", str(values["workspace"]))
    if "max_steps" in values:
        put("engine", "max_steps", values["max_steps"])
    if values.get("no_guardrails"):
        put("guardrails", "mode", "off")
    if "permission_mode" in values:
        put("permissions", "mode", values["permission_mode"])
    return dict(overrides)


def parse(argv: Sequence[str] | None = None) -> Invocation:
    """Parse ``argv`` (default ``sys.argv[1:]``) into an :class:`Invocation`.

    ``--help``, ``--version`` and usage errors leave through the ``SystemExit``
    argparse raises (exit code 0, 0 and 2).
    """
    parser = build_parser()
    namespace = parser.parse_args(argv)
    values = vars(namespace)
    group, action = values.get("group"), values.get("action")
    prompt: str | None = values.get("prompt")
    resume: str | None = values.get("resume")
    continue_last = bool(values.get("continue_last"))
    if group is None:
        if resume is not None and continue_last:
            parser.error("--resume and --continue cannot be combined")
        running = prompt is not None or resume is not None or continue_last
        command = "run" if running else "interactive"
    else:
        ops = ops_command(group, action, values.get("sub_action"))
        if ops is not None:
            command = ops
        elif group == "doctor":
            command = "doctor"
        elif group == "trust":
            listing, revoke = bool(values.get("trust_list")), bool(values.get("revoke"))
            command = "trust.list" if listing else "trust.revoke" if revoke else "trust.add"
            if listing and values.get("path") is not None:
                parser.error("--list takes no directory")
        else:
            command = f"{group}.{action}"
        if command == "sessions.resume":
            resume = values["session"]
        elif prompt is not None or resume is not None or continue_last:
            name = command.replace(".", " ")
            parser.error(f"-p, --resume and --continue cannot be used with `{name}`")
    if prompt is not None and not prompt.strip():
        parser.error("-p needs a task (the text is empty)")
    return Invocation(
        command=command,
        prompt=prompt,
        output_format=values.get("output_format"),
        resume=resume,
        continue_last=continue_last,
        workspace=values.get("workspace"),
        trust_project=bool(values.get("trust_project")),
        show_reasoning=True if values.get("show_reasoning") else None,
        overrides=config_overrides(namespace),
        session=values.get("session"),
        at=values.get("at"),
        all_workspaces=bool(values.get("all_workspaces")),
        sources=bool(values.get("sources")),
        as_json=bool(values.get("as_json")),
        build=bool(values.get("build")),
        replace=bool(values.get("replace")),
        volumes=bool(values.get("volumes")),
        path=values.get("path"),
        suites=tuple(values.get("suites") or ()),
        task_names=tuple(values.get("task_names") or ()),
        repeat=values.get("repeat", 1),
        parallel=values.get("parallel", 1),
        out=values.get("out"),
        tasks_dir=values.get("tasks_dir"),
        work_dir=values.get("work_dir"),
        eval_home=values.get("eval_home"),
        replay=bool(values.get("replay")),
        eval_resume=bool(values.get("eval_resume")),
        no_fail=bool(values.get("no_fail")),
        results=tuple(values.get("results") or ()),
        dataset=values.get("dataset"),
        subset=values.get("subset"),
        timeout_multiplier=values.get("timeout_multiplier", 1.0),
        list_only=bool(values.get("list_only")),
        **ops_values(values),
        goal=goal_options(values),
    )
