"""``atrox eval tbench``: ATROX on Terminal-Bench, through Harbor.

Chooses the tasks, runs one Harbor job with the ATROX agent
(:mod:`atrox.evals.tbench`) and prints the summary::

    atrox eval tbench                          the weekly 20-task subset
    atrox eval tbench --subset 5               its first five tasks
    atrox eval tbench --tasks fix-git,regex-log
    atrox eval tbench --dataset terminal-bench/terminal-bench@4.1.0 --subset 10
    atrox eval tbench --list                   only print the tasks and the harbor command

The job directory (``--out``, default ``<atrox home>/evals/tbench-<time>``) is
Harbor's: one directory per trial with the agent's logs, the verifier's output
and ``result.json``. ATROX adds ``summary.md`` there, and the ATROX home of the
trials is ``<out>/home`` (or ``--eval-home``): its ``config.toml`` is the
configuration, and the sessions and traces of the trials are written under it.
Starting the command again with the same ``--out`` lets Harbor resume the job.

Isolation is the same as ``eval run``: the user's own configuration is not read;
settings come from ``--model``, ``--base-url`` ..., ``ATROX_*`` variables and the
eval home's ``config.toml``.

Exit codes: ``0`` every trial was judged (passed or failed: on a benchmark,
failures are results), ``1`` a trial ended in an infrastructure error or the job
stopped, ``2`` usage or configuration error (also: Harbor is not installed).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Final, Protocol

from atrox.app import AppPaths
from atrox.cli.args import Invocation
from atrox.cli.console import Console
from atrox.cli.runtime import Runtime
from atrox.core import AtroxConfig, AtroxError, Clock, ConfigError, SystemClock
from atrox.core.fsutil import atomic_write_text
from atrox.evals import EvalError
from atrox.evals.tbench import (
    WEEKLY_DATASET,
    WEEKLY_SIZE,
    TbenchJobSpec,
    choose_tasks,
    format_tbench_summary,
    harbor_command,
    load_trials,
    resolve_task_names,
    run_tbench_job,
    tbench_config,
    weekly_drift,
)

__all__ = ["SUMMARY_FILE", "HarborRunner", "eval_tbench"]

SUMMARY_FILE: Final[str] = "summary.md"
_HOME_DIR: Final[str] = "home"
_OK: Final[int] = 0
_NOT_ALL_JUDGED: Final[int] = 1
_USAGE: Final[int] = 2


class HarborRunner(Protocol):
    """What the command needs from Harbor; tests pass a fake."""

    async def task_names(self, dataset: str) -> tuple[str, ...]:
        """Return the full names of the dataset's tasks."""
        ...

    async def run(self, spec: TbenchJobSpec, task_names: Sequence[str]) -> Path:
        """Run the job and return its directory."""
        ...


class _Harbor:
    """The real Harbor, imported when first used."""

    async def task_names(self, dataset: str) -> tuple[str, ...]:
        return await resolve_task_names(dataset)

    async def run(self, spec: TbenchJobSpec, task_names: Sequence[str]) -> Path:
        return await run_tbench_job(spec, task_names)


async def eval_tbench(
    invocation: Invocation,
    runtime: Runtime,
    console: Console,
    *,
    harbor: HarborRunner | None = None,
    clock: Clock | None = None,
) -> int:
    """``atrox eval tbench``: run Terminal-Bench tasks and print the summary."""
    harbor = harbor if harbor is not None else _Harbor()
    clock = clock if clock is not None else SystemClock()
    stamp = clock.now().strftime("%Y%m%dT%H%M%SZ")
    dataset = invocation.dataset or WEEKLY_DATASET
    out = runtime.cwd / (
        invocation.out or AppPaths.from_config(AtroxConfig()).home / "evals" / f"tbench-{stamp}"
    )
    home = (invocation.eval_home or out / _HOME_DIR).resolve()
    try:
        # Fail on a bad setting now, not in every trial.
        config = tbench_config(home, overrides=invocation.overrides, env=runtime.env)
        spec = TbenchJobSpec(
            dataset=dataset,
            out=out.parent.resolve(),
            job_name=out.name,
            atrox_home=home,
            overrides=invocation.overrides,
            model=config.provider.model,
            subset=invocation.subset if invocation.subset is not None else WEEKLY_SIZE,
            tasks=invocation.task_names,
            repeat=invocation.repeat,
            parallel=invocation.parallel,
            timeout_multiplier=invocation.timeout_multiplier,
        )
        available = await harbor.task_names(dataset)
        chosen = choose_tasks(spec, available)
    except (ConfigError, EvalError) as exc:
        console.error(str(exc))
        return _USAGE
    if dataset == WEEKLY_DATASET and (drift := weekly_drift(available)):
        console.err(
            "atrox: the dataset no longer ranks these weekly tasks first: "
            f"{', '.join(drift)} (was the registry revision changed?)"
        )
    console.err(f"atrox: {len(chosen)} tasks of {dataset} x {spec.repeat}: {', '.join(chosen)}")
    console.err(f"atrox: equivalent: {harbor_command(spec, chosen)}")
    if invocation.list_only:
        for name in chosen:
            console.line(name)
        return _OK
    console.err(f"atrox: job directory {out}; model {config.provider.model or '(server default)'}")
    try:
        job_dir = await harbor.run(spec, chosen)
        rows = load_trials(job_dir)
        summary = format_tbench_summary(rows, title=f"Terminal-Bench: {dataset}, ATROX")
        atomic_write_text(job_dir / SUMMARY_FILE, summary)
    except EvalError as exc:
        console.error(str(exc))
        return _USAGE
    except (AtroxError, OSError) as exc:
        console.error(f"the job stopped: {type(exc).__name__}: {exc}")
        return _NOT_ALL_JUDGED
    console.out(summary)
    infra = sum(1 for row in rows if row.status == "infra_error")
    if infra or len(rows) < len(chosen) * spec.repeat:
        console.err(
            f"atrox: {infra} trials ended in an infrastructure error and "
            f"{max(0, len(chosen) * spec.repeat - len(rows))} were not made; "
            "run the command again with the same --out to resume"
        )
        return _NOT_ALL_JUDGED
    return _OK
