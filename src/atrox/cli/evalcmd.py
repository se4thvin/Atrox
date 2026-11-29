"""``atrox eval run|report|compare``: the front end of ``atrox.evals``.

``eval run`` loads the tasks, runs them through
:class:`~atrox.evals.runner.EvalRunner` and keeps everything of the run in one
directory (``--out``)::

    <out>/results.json        one record per run; rewritten after every run
    <out>/summary.md          the summary table
    <out>/home/sessions/      the session files of the runs
    <out>/home/traces/        their event traces and metrics

Progress goes to standard error, the summary table to standard output. Giving an
``--out`` that already holds results continues that evaluation: runs that were
judged are not made again.

Exit codes: ``0`` every run passed, ``1`` a run failed or could not be judged,
``2`` usage or configuration error.
"""

import dataclasses
import json
from pathlib import Path
from typing import Final

from atrox import __version__
from atrox.app import AppPaths
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.runtime import Runtime, load_settings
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


async def eval_run(invocation: Invocation, runtime: Runtime, console: Console) -> int:
    """``atrox eval run``: run the chosen tasks and write the results."""
    cwd = runtime.cwd
    wiring = runtime.wiring
    clock: Clock = (
        wiring.clock if wiring is not None and wiring.clock is not None else SystemClock()
    )
    try:
        config = load_settings(invocation, runtime).loaded.config
        tasks = load_tasks(
            cwd / (invocation.tasks_dir or DEFAULT_TASKS_DIR),
            suites=invocation.suites,
            names=invocation.task_names,
        )
        stamp = clock.now().strftime("%Y%m%dT%H%M%SZ")
        out = cwd / (invocation.out or AppPaths.from_config(config).home / "evals" / stamp)
        results = _open_results(out / RESULTS_FILE, console)
    except (ConfigError, EvalError) as exc:
        console.error(str(exc))
        return _USAGE
    environment: EvalEnvironment
    if invocation.replay:
        environment = ReplayEnvironment()
        config = config.model_copy(
            update={"provider": config.provider.model_copy(update={"model": _REPLAY_MODEL})}
        )
    else:
        environment = SandboxEnvironment(env=runtime.env, wiring=wiring)
    # Sessions and traces of the runs stay with the results, not in the user's home.
    config = config.model_copy(
        update={"paths": config.paths.model_copy(update={"home": out / "home"})}
    )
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
        console.error(str(exc))
        return _NOT_ALL_PASSED
    console.out(summary)
    wanted = {(task.key, number) for task in tasks for number in range(1, invocation.repeat + 1)}
    passed = {(run.task, run.repeat) for run in final.runs if run.passed}
    return _OK if wanted <= passed else _NOT_ALL_PASSED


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
    runner = EvalRunner(config, environment, clock=clock, work_dir=invocation.work_dir)
    await runner.run(
        tasks,
        repeat=invocation.repeat,
        parallel=invocation.parallel,
        skip={(run.task, run.repeat) for run in results.runs if run.judged},
        on_start=progress.started,
        on_record=progress.finished,
    )
    final = progress.results.model_copy(update={"finished_at": format_ts(clock.now())})
    save_results(progress.file, final)
    return final


def _open_results(results_file: Path, console: Console) -> EvalResults | None:
    """Return the results already in the output directory, if there are any."""
    if not results_file.is_file():
        return None
    results = load_results(results_file)
    console.err(f"atrox: continuing {results_file} ({len(results.runs)} runs recorded)")
    return results


def _describe(record: RunRecord) -> str:
    """Return the one-line outcome of a run for the progress output."""
    if not record.judged:
        return f"ERROR: {record.error}"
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
