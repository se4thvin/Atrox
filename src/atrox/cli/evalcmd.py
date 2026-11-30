"""``atrox eval run|report|compare``: the front end of ``atrox.evals``.

``eval run`` loads the tasks, runs them through
:class:`~atrox.evals.runner.EvalRunner` and keeps everything of the run in one
directory (``--out``)::

    <out>/results.json        one record per run; rewritten after every run
    <out>/summary.md          the summary table
    <out>/home/sessions/      the session files of the runs
    <out>/home/traces/        their event traces and metrics

Progress goes to standard error, the summary table to standard output.

Isolation. Results must not depend on the machine they were made on, so the runs
use an ATROX home of their own, ``<out>/home``, which starts empty: the user's
``~/.atrox/config.toml`` is not read, and no user skill, MCP server, trust
decision or memory reaches a run (the workspaces are fresh temporary
directories; ``atrox.evals.environments.isolated_env`` gives the sessions an empty
home directory, ``<home>/user``). Settings come from the command line and
``ATROX_*`` environment variables only (``--model``, ``--base-url`` ...).

To evaluate with a prepared setup, pass ``--eval-home DIR``: ``DIR/config.toml``
is the user configuration, ``DIR/mcp.json`` the MCP servers, ``DIR/skills`` and
``DIR/user/.agents/skills`` the user's skills, and the sessions and traces of the
runs are written under ``DIR`` instead of ``<out>/home``.

``--resume`` continues the evaluation in ``--out``: runs that were judged (passed
or failed) are kept, runs that are missing or ended in an infrastructure error are
made. Without it, an ``--out`` that already holds results is refused, so two
evaluations are never mixed by accident.

Exit codes of ``eval run``: ``0`` every run passed; ``1`` a run failed, ended in an
infrastructure error or was not made; ``2`` usage or configuration error. With
``--no-fail`` failed runs do not count: the code is ``0`` as long as every run was
judged.
"""

import dataclasses
import json
import tempfile
from pathlib import Path
from typing import Final

from atrox import __version__
from atrox.app import LONG_PATHS_HINT, AppPaths, home_path_problem
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.headless import headless_config
from atrox.cli.runtime import Runtime, Settings, load_settings
from atrox.core import AtroxConfig, AtroxError, Clock, ConfigError, SystemClock
from atrox.core.fsutil import atomic_write_text
from atrox.evals import (
    RESULTS_FILE,
    EvalEnvironment,
    EvalError,
    EvalResults,
    EvalRunner,
    EvalTask,
    ReplayEnvironment,
    RunRecord,
    RunStart,
    SandboxEnvironment,
    format_comparison,
    format_summary,
    load_results,
    load_tasks,
    save_results,
    summarize,
)
from atrox.events import format_ts

__all__ = ["DEFAULT_TASKS_DIR", "SUMMARY_FILE", "eval_compare", "eval_report", "eval_run"]

DEFAULT_TASKS_DIR: Final[Path] = Path("evals") / "tasks"
"""Where ``eval run`` looks for suites, relative to the current directory."""
SUMMARY_FILE: Final[str] = "summary.md"

_OK: Final[int] = 0
_NOT_ALL_PASSED: Final[int] = 1
_USAGE: Final[int] = 2
_REPLAY_MODEL: Final[str] = "scripted-replay"
_CONFIG_FILE: Final[str] = "config.toml"


@dataclasses.dataclass(slots=True)
class _Progress:
    """Keeps the results file current and reports each run on standard error."""

    results: EvalResults
    file: Path
    console: Console

    def started(self, start: RunStart) -> None:
        """Announce a run."""
        self.console.err(f"[{start.index}/{start.total}] {start.task.key} #{start.repeat} ...")

    def finished(self, record: RunRecord) -> None:
        """Record a run and say how it went."""
        self.results = self.results.with_run(record)
        save_results(self.file, self.results)
        self.console.err(f"    {_describe(record)}")
        if record.leftover_workspace is not None:
            self.console.err(f"    could not remove the workspace {record.leftover_workspace}")


async def eval_run(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox eval run``: run the chosen tasks and write the results."""
    cwd = runtime.cwd
    wiring = runtime.wiring
    clock: Clock = (
        wiring.clock if wiring is not None and wiring.clock is not None else SystemClock()
    )
    try:
        # Nobody can be asked during an evaluation: the same permission mode as
        # `atrox -p` (accept-edits unless the user chose one).
        config = headless_config(_eval_settings(invocation, runtime).loaded)
        tasks = load_tasks(
            cwd / (invocation.tasks_dir or DEFAULT_TASKS_DIR),
            suites=invocation.suites,
            names=invocation.task_names,
        )
        environment: EvalEnvironment
        if invocation.replay:
            environment = ReplayEnvironment()
            config = config.model_copy(
                update={"provider": config.provider.model_copy(update={"model": _REPLAY_MODEL})}
            )
        else:
            if config.sandbox.backend == "host" and (wiring is None or wiring.backend is None):
                raise EvalError(
                    "eval run needs the docker sandbox: on the host backend the agent and "
                    "the verifiers would run on this machine, and nothing would be cleaned up"
                )
            environment = SandboxEnvironment(env=runtime.env, wiring=wiring)
        stamp = clock.now().strftime("%Y%m%dT%H%M%SZ")
        out = cwd / (invocation.out or AppPaths.from_config(config).home / "evals" / stamp)
        results = _open_results(out / RESULTS_FILE, invocation, config, environment, console)
    except (ConfigError, EvalError) as exc:
        console.error(str(exc))
        return _USAGE
    # Sessions and traces of the runs stay with the results, not in the user's home,
    # and nothing of the user's home (skills, MCP servers, trust) reaches a run.
    home = invocation.eval_home.resolve() if invocation.eval_home is not None else out / "home"
    problem = home_path_problem(home)
    if problem is not None:
        option = "--eval-home" if invocation.eval_home is not None else "--out"
        console.error(
            f"the evaluation home is too deep: {problem}. Choose a shorter {option}, or "
            + LONG_PATHS_HINT
        )
        return _USAGE
    config = config.model_copy(update={"paths": config.paths.model_copy(update={"home": home})})
    if results is None:
        results = EvalResults(
            atrox_version=__version__,
            mode=environment.name,
            model=config.provider.model,
            base_url=None if invocation.replay else config.provider.base_url,
            sandbox="fake" if invocation.replay else config.sandbox.backend,
            started_at=format_ts(clock.now()),
        )
    results = results.model_copy(update={"repeat": invocation.repeat, "finished_at": None})
    console.err(
        f"atrox: {len(tasks)} tasks x {invocation.repeat} ({environment.name}); results in {out}"
    )
    try:
        final = await _run(invocation, config, environment, tasks, clock, results, out, console)
        summary = format_summary(final)
        atomic_write_text(out / SUMMARY_FILE, summary)
    except (AtroxError, OSError) as exc:
        console.error(f"the evaluation stopped: {type(exc).__name__}: {exc}")
        return _NOT_ALL_PASSED
    console.out(summary)
    return _exit_code(invocation, tasks, final, console)


def _eval_settings(invocation: Invocation, runtime: Runtime) -> Settings:
    """Load the configuration of an evaluation: without the user's own file.

    With ``--eval-home DIR`` the user configuration is ``DIR/config.toml``.
    """
    if invocation.eval_home is not None:
        isolated = dataclasses.replace(runtime, user_config=invocation.eval_home / _CONFIG_FILE)
        return load_settings(invocation, isolated, trust_store=False)
    with tempfile.TemporaryDirectory(prefix="atrox-eval-") as empty:
        # A file that does not exist: the defaults, then the environment and flags.
        isolated = dataclasses.replace(runtime, user_config=Path(empty) / _CONFIG_FILE)
        return load_settings(invocation, isolated, trust_store=False)


def _exit_code(
    invocation: Invocation, tasks: tuple[EvalTask, ...], final: EvalResults, console: Console
) -> int:
    """Return the exit code for the finished results (see the module docstring)."""
    wanted = {(task.key, number) for task in tasks for number in range(1, invocation.repeat + 1)}
    by_run = {(run.task, run.repeat): run for run in final.runs}
    missing = len(wanted - by_run.keys())
    infra = sum(1 for key in wanted & by_run.keys() if not by_run[key].judged)
    failed = sum(1 for key in wanted & by_run.keys() if by_run[key].status == "failed")
    if missing:
        console.err(
            f"atrox: {missing} runs were not made: the evaluation stopped after repeated "
            "infrastructure errors (check the model server and Docker, then use --resume)"
        )
    if infra:
        console.err(
            f"atrox: {infra} runs ended in an infrastructure error and are not counted; "
            "--resume makes them again"
        )
    if missing or infra:
        return _NOT_ALL_PASSED
    return _OK if invocation.no_fail or not failed else _NOT_ALL_PASSED


async def _run(  # noqa: PLR0913, PLR0917 - private; everything eval_run prepared
    invocation: Invocation,
    config: AtroxConfig,
    environment: EvalEnvironment,
    tasks: tuple[EvalTask, ...],
    clock: Clock,
    results: EvalResults,
    out: Path,
    console: Console,
) -> EvalResults:
    """Make the runs that are missing from ``results`` and return the finished results."""
    progress = _Progress(results=results, file=out / RESULTS_FILE, console=console)
    save_results(progress.file, results)
    runner = EvalRunner(
        config,
        environment,
        clock=clock,
        work_dir=invocation.work_dir,
        on_leftover=lambda path: console.err(f"    could not remove the workspace {path}"),
    )
    await runner.run(
        tasks,
        repeat=invocation.repeat,
        parallel=invocation.parallel,
        # Infrastructure errors are not in here: they are made again.
        skip={(run.task, run.repeat) for run in results.runs if run.judged},
        on_start=progress.started,
        on_record=progress.finished,
    )
    final = progress.results.model_copy(update={"finished_at": format_ts(clock.now())})
    save_results(progress.file, final)
    return final


def _open_results(
    results_file: Path,
    invocation: Invocation,
    config: AtroxConfig,
    environment: EvalEnvironment,
    console: Console,
) -> EvalResults | None:
    """Return the results to continue, or ``None`` for a new evaluation.

    Raises:
        EvalError: If ``--resume`` has nothing to resume, the directory holds
            results but ``--resume`` was not given, or the stored evaluation was
            made in another mode or with another model.
    """
    if not results_file.is_file():
        if invocation.eval_resume:
            raise EvalError(f"nothing to resume: no results file at {results_file}")
        return None
    if not invocation.eval_resume:
        raise EvalError(
            f"{results_file} already holds results; continue that evaluation with --resume "
            "or choose another --out"
        )
    results = load_results(results_file)
    if results.mode != environment.name:
        raise EvalError(
            f"{results_file} was made in {results.mode} mode; it cannot be resumed in "
            f"{environment.name} mode"
        )
    model = config.provider.model
    if model is not None and results.model is not None and model != results.model:
        raise EvalError(
            f"{results_file} was made with the model {results.model}; it cannot be resumed "
            f"with {model}"
        )
    again = sum(1 for run in results.runs if not run.judged)
    console.err(
        f"atrox: resuming {results_file}: {len(results.runs) - again} runs kept, "
        f"{again} infrastructure errors to be made again"
    )
    return results


def _describe(record: RunRecord) -> str:
    """Return the one-line outcome of a run for the progress output."""
    if not record.judged:
        return f"INFRA ERROR (not counted; turn {record.end_reason}): {record.error}"
    facts = [
        f"turn {record.end_reason}",
        f"{record.duration_s:.0f}s",
        f"{record.steps} steps",
        f"{record.tool_calls} tool calls",
        f"{record.input_tokens:,} tok in",
        f"{record.output_tokens:,} tok out",
    ]
    return f"{record.status.upper()} ({', '.join(facts)})"


def eval_report(invocation: Invocation, console: Console) -> int:
    """``atrox eval report RESULTS``: print the summary table of a results file."""
    try:
        results = load_results(invocation.results[0])
    except EvalError as exc:
        console.error(str(exc))
        return _USAGE
    if invocation.as_json:
        console.line(json.dumps(dataclasses.asdict(summarize(results)), indent=2))
    else:
        console.out(format_summary(results))
    return _OK


def eval_compare(invocation: Invocation, console: Console) -> int:
    """``atrox eval compare A B``: compare two results files task by task."""
    first, second = invocation.results
    try:
        text = format_comparison(
            load_results(first), load_results(second), label_a=str(first), label_b=str(second)
        )
    except EvalError as exc:
        console.error(str(exc))
        return _USAGE
    console.out(text)
    return _OK
