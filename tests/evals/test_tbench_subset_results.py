"""The Terminal-Bench subset rule, the job configuration and the summary of a Harbor job."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from atrox.evals import EvalError
from atrox.evals.tbench import (
    AGENT_IMPORT_PATH,
    WEEKLY_DATASET,
    WEEKLY_SIZE,
    WEEKLY_SUBSET,
    TbenchJobSpec,
    choose_tasks,
    format_tbench_summary,
    harbor_command,
    job_config_data,
    load_trials,
    rank_tasks,
    select_subset,
    short_name,
    split_dataset,
    trial_row,
    weekly_drift,
)
from atrox.evals.tbench.subset import RANKING_SALT

OTHERS = ("fix-git", "regex-log", "hello-world", "sqlite-db-truncate-2")


def test_the_ranking_is_the_documented_hash_order() -> None:
    names = ["b-task", "a-task", "c-task", "a-task"]
    expected = sorted(
        {"a-task", "b-task", "c-task"},
        key=lambda n: hashlib.sha256((RANKING_SALT + n).encode()).hexdigest(),
    )
    assert rank_tasks(names) == tuple(expected)
    assert rank_tasks(reversed(names)) == tuple(expected)


def test_the_ranking_ignores_the_organisation_and_keeps_full_names() -> None:
    full = [f"terminal-bench/{name}" for name in WEEKLY_SUBSET]
    assert tuple(short_name(n) for n in rank_tasks(full)) == rank_tasks(WEEKLY_SUBSET)


def test_the_weekly_subset_is_the_rule_applied_to_its_dataset() -> None:
    # In ranking order, and the first WEEKLY_SIZE: adding tasks that rank lower
    # cannot change it, and a smaller subset is a prefix of it.
    assert len(WEEKLY_SUBSET) == WEEKLY_SIZE == len(set(WEEKLY_SUBSET))
    assert rank_tasks(WEEKLY_SUBSET) == WEEKLY_SUBSET
    assert select_subset(WEEKLY_SUBSET, 5) == WEEKLY_SUBSET[:5]
    assert WEEKLY_DATASET == "terminal-bench/terminal-bench-2-1@6"


def test_drift_names_weekly_tasks_the_dataset_no_longer_ranks_first() -> None:
    available = [f"terminal-bench/{name}" for name in WEEKLY_SUBSET]
    assert weekly_drift(available) == ()
    assert weekly_drift(available[1:]) == (WEEKLY_SUBSET[0],)


def test_a_subset_needs_a_task() -> None:
    with pytest.raises(ValueError, match="at least one"):
        select_subset(OTHERS, 0)


def spec(tmp_path: Path, **fields: Any) -> TbenchJobSpec:
    values: dict[str, Any] = {
        "dataset": "org/data@3",
        "out": tmp_path,
        "job_name": "job",
        "atrox_home": tmp_path / "home",
        "subset": 2,
    }
    return TbenchJobSpec(**(values | fields))


def test_tasks_are_chosen_by_subset_or_by_name(tmp_path: Path) -> None:
    available = [f"org/{name}" for name in OTHERS]
    assert choose_tasks(spec(tmp_path), available) == select_subset(available, 2)
    named = spec(tmp_path, tasks=("regex-log", "org/fix-git"))
    assert choose_tasks(named, available) == ("org/regex-log", "org/fix-git")
    with pytest.raises(EvalError, match="not in org/data@3: nope"):
        choose_tasks(spec(tmp_path, tasks=("nope",)), available)
    with pytest.raises(EvalError, match="choose the tasks"):
        choose_tasks(spec(tmp_path, subset=None), available)


def test_dataset_names_split_at_the_version() -> None:
    assert split_dataset("terminal-bench/terminal-bench@4.1.0") == (
        "terminal-bench/terminal-bench",
        "4.1.0",
    )
    assert split_dataset("local-set") == ("local-set", None)
    with pytest.raises(EvalError):
        split_dataset("@1.0")


def test_the_job_configuration_names_the_agent_tasks_and_settings(tmp_path: Path) -> None:
    job = spec(
        tmp_path,
        model="qwen",
        repeat=3,
        timeout_multiplier=2.5,
        overrides={"provider": {"model": "qwen"}, "engine": {"max_steps": 9}},
    )
    data = job_config_data(job, ["org/fix-git"])
    assert data["job_name"] == "job"
    assert (data["n_attempts"], data["n_concurrent_trials"], data["timeout_multiplier"]) == (
        3,
        1,
        2.5,
    )
    assert data["agents"] == [
        {
            "import_path": AGENT_IMPORT_PATH,
            "model_name": "qwen",
            "kwargs": {
                "atrox_home": str(tmp_path / "home"),
                "atrox_overrides": {"provider": {"model": "qwen"}, "engine": {"max_steps": 9}},
            },
        }
    ]
    assert data["datasets"] == [{"name": "org/data", "version": "3", "task_names": ["org/fix-git"]}]
    command = harbor_command(job, ["org/fix-git"])
    assert command.startswith("harbor run -d org/data@3 -a atrox.evals.tbench.agent:AtroxAgent")
    assert "-m qwen" in command
    assert "--timeout-multiplier 2.5" in command
    assert command.endswith("-i org/fix-git")


def result(task: str, **fields: Any) -> dict[str, Any]:
    return {
        "task_name": f"terminal-bench/{task}",
        "trial_name": f"{task}__abc",
        "started_at": "2026-11-29T10:00:00Z",
        "finished_at": "2026-11-29T10:10:00Z",
        "agent_execution": {
            "started_at": "2026-11-29T10:01:00Z",
            "finished_at": "2026-11-29T10:06:00Z",
        },
        "agent_result": {
            "n_input_tokens": 1000,
            "n_cache_tokens": 400,
            "n_output_tokens": 50,
            "metadata": {"end_reason": "completed", "steps": 7},
        },
        "verifier_result": {"rewards": {"reward": 1.0}},
        "exception_info": None,
    } | fields


def test_trial_verdicts() -> None:
    passed = trial_row(result("a"))
    assert (passed.task, passed.status, passed.reward, passed.steps) == ("a", "passed", 1.0, 7)
    assert (passed.input_tokens, passed.cached_tokens, passed.output_tokens) == (1000, 400, 50)
    assert (passed.agent_s, passed.total_s) == (300.0, 600.0)
    failed = trial_row(result("b", verifier_result={"rewards": {"reward": 0.0}}))
    assert failed.status == "failed"
    timeout = {"exception_type": "AgentTimeoutError"}
    timed_out = trial_row(result("c", verifier_result=None, exception_info=timeout))
    assert (timed_out.status, timed_out.exception) == ("failed", "AgentTimeoutError")
    broken = {"exception_type": "EnvironmentStartTimeoutError"}
    infra = trial_row(result("d", verifier_result=None, exception_info=broken))
    assert infra.status == "infra_error"
    assert trial_row({}).status == "infra_error"


def test_a_model_server_outage_is_an_infrastructure_error() -> None:
    def ended(reason: str, steps: int, reward: float) -> str:
        agent = {"metadata": {"end_reason": reason, "steps": steps}}
        verifier = {"rewards": {"reward": reward}}
        return trial_row(result("t", agent_result=agent, verifier_result=verifier)).status

    assert ended("provider_unavailable", 4, 0.0) == "infra_error"
    assert ended("error", 0, 0.0) == "infra_error"  # never reached the model
    assert ended("error", 3, 0.0) == "failed"  # the agent had its chance
    assert ended("provider_unavailable", 4, 1.0) == "passed"  # the verifier decides a pass


def test_a_job_directory_becomes_the_summary(tmp_path: Path) -> None:
    for name, data in (
        ("b", result("b", verifier_result={"rewards": {"reward": 0.0}})),
        ("a", result("a")),
        ("c", result("c", verifier_result=None, exception_info={"exception_type": "X"})),
    ):
        (tmp_path / f"{name}__abc").mkdir()
        (tmp_path / f"{name}__abc" / "result.json").write_text(json.dumps(data))
    (tmp_path / "result.json").write_text("{}")  # the job's own result is not a trial
    rows = load_trials(tmp_path)
    assert [(row.task, row.status) for row in rows] == [
        ("a", "passed"),
        ("b", "failed"),
        ("c", "infra_error"),
    ]
    summary = format_tbench_summary(rows, title="T")
    assert "- pass rate: 1/2 = 50% (95% CI 9%-91%)" in summary
    assert "- infrastructure errors (not counted): 1" in summary
    assert "- tokens: 3,000 in (1,200 cached), 150 out" in summary
    assert "| a | passed | 1 | completed | 7 | 1,000 | 50 | 300 |" in summary
    assert "| c | infra_error (X) |" in summary
    assert "pass rate: 0/0\n" in format_tbench_summary((), title="T")


def test_unreadable_job_directories_are_eval_errors(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="no Harbor job directory"):
        load_trials(tmp_path / "missing")
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "result.json").write_text("{not json")
    with pytest.raises(EvalError, match="cannot read"):
        load_trials(tmp_path)
