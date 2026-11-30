"""Layer L6b: ``atrox.evals``.

The evaluation runner behind ``atrox eval`` (``docs/DESIGN.md`` section 11). Sits
one step above ``atrox.app``, which it uses to build one session per task run, and
below the front ends.

* ``tasks``: the task format (``task.md``, ``fixture/``, ``verify.sh``,
  ``meta.toml``) and loading suites from a directory.
* ``environments``: where a task runs: the real sandbox with a model, or a scripted
  replay over fakes (for CI).
* ``runner``: :class:`EvalRunner`: fresh workspace, session, verifier, metrics,
  clean-up, for every task and repeat.
* ``results``: the results file, one record per run.
* ``report``: the summary table (pass rate with Wilson interval, medians) and the
  comparison of two runs.
* ``horizon``: the long-horizon figures of a run (compactions, cache breaks,
  spill reads, re-reads, facts kept) from its trace and its verifier.
* ``stats``: Wilson score interval and median.
"""

from atrox.evals.environments import (
    EvalEnvironment,
    ReplayEnvironment,
    SandboxEnvironment,
    install_command,
    is_verify_command,
    verify_command,
)
from atrox.evals.errors import EvalError
from atrox.evals.horizon import (
    FactReport,
    HorizonTally,
    bash_read_paths,
    bash_spill_reads,
    bash_written_paths,
    parse_facts,
)
from atrox.evals.report import (
    HorizonRow,
    Summary,
    SummaryRow,
    format_comparison,
    format_summary,
    summarize,
    summarize_horizon,
)
from atrox.evals.results import (
    RESULTS_FILE,
    SCHEMA_VERSION,
    EvalResults,
    RunRecord,
    load_results,
    results_path,
    save_results,
)
from atrox.evals.runner import EvalRunner, RunStart, exit_status_for
from atrox.evals.stats import fisher_exact, median, sign_test, wilson_interval
from atrox.evals.tasks import (
    EVAL_DIR_PREFIX,
    EvalTask,
    Expectation,
    Replay,
    ReplayCall,
    ReplayStep,
    TaskMeta,
    load_task,
    load_tasks,
)

__all__ = [
    "EVAL_DIR_PREFIX",
    "RESULTS_FILE",
    "SCHEMA_VERSION",
    "EvalEnvironment",
    "EvalError",
    "EvalResults",
    "EvalRunner",
    "EvalTask",
    "Expectation",
    "FactReport",
    "HorizonRow",
    "HorizonTally",
    "Replay",
    "ReplayCall",
    "ReplayEnvironment",
    "ReplayStep",
    "RunRecord",
    "RunStart",
    "SandboxEnvironment",
    "Summary",
    "SummaryRow",
    "TaskMeta",
    "bash_read_paths",
    "bash_spill_reads",
    "bash_written_paths",
    "exit_status_for",
    "fisher_exact",
    "format_comparison",
    "format_summary",
    "install_command",
    "is_verify_command",
    "load_results",
    "load_task",
    "load_tasks",
    "median",
    "parse_facts",
    "results_path",
    "save_results",
    "sign_test",
    "summarize",
    "summarize_horizon",
    "verify_command",
    "wilson_interval",
]
