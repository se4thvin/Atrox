"""``atrox.evals.tbench``: running ATROX on Terminal-Bench through Harbor.

Terminal-Bench (https://www.tbench.ai) is a set of terminal tasks, each with its
own container image and verifier; Harbor is the runner that builds the container,
runs an agent in it and grades the result. This package makes ATROX a Harbor
agent (``docs/DESIGN.md`` section 11):

* ``backend``: :class:`TaskContainerBackend`, an ``ExecBackend`` on the task's own
  container through Harbor's environment interface (:class:`TaskShell`).
* ``adapter``: the configuration of a run and one headless ATROX turn on a task.
* ``agent``: :class:`~atrox.evals.tbench.agent.AtroxAgent`, Harbor's custom
  agent (``-a atrox.evals.tbench.agent:AtroxAgent``). The only module that
  imports Harbor at import time; it is not imported here.
* ``job``: ``atrox eval tbench``: choose the tasks, run the job in process.
* ``subset``: the deterministic task ranking and the weekly 20-task subset.
* ``results``: one row per trial of a Harbor job directory, and the summary.

Harbor is an optional dependency (``pip install 'atrox[tbench]'``, Python 3.12+);
nothing here needs it except ``agent`` and the two job functions that run Harbor.
"""

from atrox.evals.tbench.adapter import (
    TbenchOutcome,
    TbenchResponder,
    agent_overrides,
    fill_context,
    run_instruction,
    system_prompt_for,
    tbench_config,
)
from atrox.evals.tbench.backend import (
    ContainerFacts,
    SpillMirror,
    TaskContainerBackend,
    TaskShell,
    probe_container,
)
from atrox.evals.tbench.job import (
    AGENT_IMPORT_PATH,
    INSTALL_HINT,
    TbenchJobSpec,
    choose_tasks,
    harbor_command,
    job_config_data,
    resolve_task_names,
    run_tbench_job,
    split_dataset,
    weekly_drift,
)
from atrox.evals.tbench.results import TrialRow, format_tbench_summary, load_trials, trial_row
from atrox.evals.tbench.subset import (
    WEEKLY_DATASET,
    WEEKLY_SIZE,
    WEEKLY_SUBSET,
    rank_tasks,
    select_subset,
    short_name,
)

__all__ = [
    "AGENT_IMPORT_PATH",
    "INSTALL_HINT",
    "WEEKLY_DATASET",
    "WEEKLY_SIZE",
    "WEEKLY_SUBSET",
    "ContainerFacts",
    "SpillMirror",
    "TaskContainerBackend",
    "TaskShell",
    "TbenchJobSpec",
    "TbenchOutcome",
    "TbenchResponder",
    "TrialRow",
    "agent_overrides",
    "choose_tasks",
    "fill_context",
    "format_tbench_summary",
    "harbor_command",
    "job_config_data",
    "load_trials",
    "probe_container",
    "rank_tasks",
    "resolve_task_names",
    "run_instruction",
    "run_tbench_job",
    "select_subset",
    "short_name",
    "split_dataset",
    "system_prompt_for",
    "tbench_config",
    "trial_row",
    "weekly_drift",
]
