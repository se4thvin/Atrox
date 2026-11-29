"""Running a Terminal-Bench job through Harbor's Python API, for ``atrox eval tbench``.

The job is what ``harbor run`` would start (:func:`harbor_command` prints the
equivalent command line): the chosen tasks of a registry dataset, each in its own
trial with the task's container, the :class:`~atrox.evals.tbench.agent.AtroxAgent`
and the task's verifier. Harbor writes ``<out>/<job name>/``; the summary
(:mod:`atrox.evals.tbench.results`) is read from there.

Harbor is imported inside the functions that need it, so this module (and the
command line) loads without the ``tbench`` extra; they raise :class:`EvalError`
with the install hint instead.
"""

import importlib
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Final

from atrox.evals.errors import EvalError
from atrox.evals.tbench.subset import WEEKLY_SUBSET, select_subset, short_name

__all__ = [
    "AGENT_IMPORT_PATH",
    "INSTALL_HINT",
    "TbenchJobSpec",
    "choose_tasks",
    "harbor_command",
    "job_config_data",
    "resolve_task_names",
    "run_tbench_job",
    "split_dataset",
    "weekly_drift",
]

AGENT_IMPORT_PATH: Final[str] = "atrox.evals.tbench.agent:AtroxAgent"
"""The agent as Harbor imports it (``--agent``)."""

INSTALL_HINT: Final[str] = (
    "Terminal-Bench runs need Harbor (Python 3.12+): pip install 'atrox[tbench]', "
    "or in a checkout: uv sync --extra tbench"
)


@dataclass(frozen=True, slots=True)
class TbenchJobSpec:
    """One ``atrox eval tbench`` job.

    Attributes:
        dataset: ``name@version`` of a Harbor registry dataset.
        out: Harbor's jobs directory; the job is ``out/<job_name>``.
        job_name: The job's directory name.
        atrox_home: The ATROX home of the trials (``config.toml``, sessions, traces).
        overrides: Configuration overrides for the agent (``--model`` ...).
        model: The model id, or ``None`` for the server's loaded model.
        subset: Run the first ``subset`` tasks of the ranking (see
            :mod:`~atrox.evals.tbench.subset`); ignored when ``tasks`` is given.
        tasks: Run these tasks (short or full names).
        repeat: Attempts per task (Harbor's ``n_attempts``).
        parallel: Trials at the same time. Keep 1 for a single-slot model server.
        timeout_multiplier: Harbor's multiplier for every task timeout.
    """

    dataset: str
    out: Path
    job_name: str
    atrox_home: Path
    overrides: Mapping[str, Any] = field(default_factory=dict)
    model: str | None = None
    subset: int | None = None
    tasks: tuple[str, ...] = ()
    repeat: int = 1
    parallel: int = 1
    timeout_multiplier: float = 1.0


def split_dataset(dataset: str) -> tuple[str, str | None]:
    """Split ``name@version`` into its parts (no ``@``: no version).

    Raises:
        EvalError: If the name is empty.
    """
    name, _, version = dataset.partition("@")
    if not name.strip():
        raise EvalError(f"not a dataset (name@version): {dataset!r}")
    return name.strip(), version.strip() or None


def choose_tasks(spec: TbenchJobSpec, available: Sequence[str]) -> tuple[str, ...]:
    """Return the full names of the tasks the job runs.

    Raises:
        EvalError: If a named task is not in the dataset, or nothing is chosen.
    """
    by_short = {short_name(name): name for name in available}
    if spec.tasks:
        missing = [task for task in spec.tasks if short_name(task) not in by_short]
        if missing:
            raise EvalError(f"not in {spec.dataset}: {', '.join(missing)}")
        return tuple(by_short[short_name(task)] for task in spec.tasks)
    if spec.subset is None:
        raise EvalError("choose the tasks: --subset N or --tasks NAME[,NAME]")
    return select_subset(available, spec.subset)


def weekly_drift(available: Sequence[str]) -> tuple[str, ...]:
    """Return the tasks of the weekly subset that the ranking of ``available`` no longer gives.

    Empty when ``available`` is the weekly dataset: then the rule reproduces
    :data:`~atrox.evals.tbench.subset.WEEKLY_SUBSET` exactly.
    """
    ranked = [short_name(name) for name in select_subset(available, len(WEEKLY_SUBSET))]
    return tuple(task for task in WEEKLY_SUBSET if task not in ranked)


def job_config_data(spec: TbenchJobSpec, task_names: Sequence[str]) -> dict[str, Any]:
    """Return Harbor's ``JobConfig`` for ``spec`` as plain data (validated by Harbor)."""
    name, version = split_dataset(spec.dataset)
    return {
        "job_name": spec.job_name,
        "jobs_dir": str(spec.out),
        "n_attempts": spec.repeat,
        "n_concurrent_trials": spec.parallel,
        "timeout_multiplier": spec.timeout_multiplier,
        "agents": [
            {
                "import_path": AGENT_IMPORT_PATH,
                "model_name": spec.model,
                "kwargs": {
                    "atrox_home": str(spec.atrox_home),
                    "atrox_overrides": {
                        key: dict(value) if isinstance(value, Mapping) else value
                        for key, value in spec.overrides.items()
                    },
                },
            }
        ],
        "datasets": [{"name": name, "version": version, "task_names": list(task_names)}],
    }


def harbor_command(spec: TbenchJobSpec, task_names: Sequence[str]) -> str:
    """Return the ``harbor run`` command line that starts the same job."""
    parts = [
        "harbor", "run", "-d", spec.dataset, "-a", AGENT_IMPORT_PATH,
        "-n", str(spec.parallel), "-k", str(spec.repeat), "-o", str(spec.out),
        "--job-name", spec.job_name,
    ]  # fmt: skip
    if spec.model:
        parts += ["-m", spec.model]
    if spec.timeout_multiplier != 1.0:
        parts += ["--timeout-multiplier", f"{spec.timeout_multiplier:g}"]
    parts += ["--ak", f"atrox_home={spec.atrox_home}"]
    for task in task_names:
        parts += ["-i", task]
    return shlex.join(parts)


def _harbor(module: str) -> ModuleType:
    """Import a Harbor module, or raise :class:`EvalError` with the install hint."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise EvalError(f"{INSTALL_HINT} ({exc})") from exc


async def resolve_task_names(dataset: str) -> tuple[str, ...]:
    """Return the full names of every task of a registry dataset (asks the registry).

    Raises:
        EvalError: If Harbor is missing or the dataset cannot be resolved.
    """
    config_module = _harbor("harbor.models.job.config")
    name, version = split_dataset(dataset)
    try:
        configs = await config_module.DatasetConfig(name=name, version=version).get_task_configs()
    except Exception as exc:
        raise EvalError(f"cannot resolve {dataset}: {type(exc).__name__}: {exc}") from exc
    names = [
        str(task.name) if task.name is not None else Path(str(task.path)).name for task in configs
    ]
    if not names:
        raise EvalError(f"{dataset} has no tasks")
    return tuple(names)


async def run_tbench_job(spec: TbenchJobSpec, task_names: Sequence[str]) -> Path:
    """Run the job in this process and return its directory.

    Raises:
        EvalError: If Harbor is missing or refuses the job configuration.
    """
    config_module = _harbor("harbor.models.job.config")
    job_module = _harbor("harbor.job")
    try:
        config = config_module.JobConfig.model_validate(job_config_data(spec, task_names))
        job = await job_module.Job.create(config)
    except Exception as exc:
        raise EvalError(f"Harbor refused the job: {type(exc).__name__}: {exc}") from exc
    await job.run()
    return spec.out / spec.job_name
