"""``atrox eval tbench`` with a fake Harbor: parsing, task choice, the summary, exit codes."""

import importlib.util
import io
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from atrox.cli.args import parse
from atrox.cli.console import Console
from atrox.cli.main import run
from atrox.cli.runtime import Runtime
from atrox.cli.tbenchcmd import SUMMARY_FILE, eval_tbench
from atrox.evals.tbench import WEEKLY_SUBSET, TbenchJobSpec

DATASET = [f"terminal-bench/{name}" for name in (*WEEKLY_SUBSET, "fix-git", "regex-log")]


class FakeHarbor:
    """Answers the registry with ``DATASET`` and 'runs' a job by writing trial results."""

    def __init__(self, reward: float | None = 1.0) -> None:
        self.reward = reward
        self.jobs: list[tuple[TbenchJobSpec, tuple[str, ...]]] = []

    async def task_names(self, dataset: str) -> tuple[str, ...]:
        return tuple(DATASET)

    async def run(self, spec: TbenchJobSpec, task_names: Sequence[str]) -> Path:
        self.jobs.append((spec, tuple(task_names)))
        job_dir = spec.out / spec.job_name
        for name in task_names:
            trial = job_dir / f"{name.rsplit('/', 1)[-1]}__x"
            trial.mkdir(parents=True)
            verifier = None if self.reward is None else {"rewards": {"reward": self.reward}}
            data = {"task_name": name, "trial_name": trial.name, "verifier_result": verifier}
            (trial / "result.json").write_text(json.dumps(data))
        return job_dir


def invoke(tmp_path: Path, harbor: FakeHarbor, *argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    runtime = Runtime(env={}, cwd=tmp_path)
    invocation = parse(["eval", "tbench", *argv])
    import asyncio  # noqa: PLC0415

    code = asyncio.run(eval_tbench(invocation, runtime, Console(out, err), harbor=harbor))
    return code, out.getvalue(), err.getvalue()


def test_parse_eval_tbench() -> None:
    invocation = parse(
        ["eval", "tbench", "--dataset", "x/y@2", "--subset", "5", "--repeat", "2",
         "--out", "jobs/a", "--timeout-multiplier", "1.5", "--list", "--model", "qwen"]
    )  # fmt: skip
    assert invocation.command == "eval.tbench"
    assert (invocation.dataset, invocation.subset, invocation.repeat) == ("x/y@2", 5, 2)
    assert (invocation.out, invocation.timeout_multiplier, invocation.list_only) == (
        Path("jobs/a"),
        1.5,
        True,
    )
    assert invocation.overrides == {"provider": {"model": "qwen"}}
    defaults = parse(["eval", "tbench"])
    assert (defaults.dataset, defaults.subset, defaults.parallel) == (None, None, 1)
    for bad in (
        ["--subset", "0"],
        ["--subset", "2", "--tasks", "a"],
        ["--timeout-multiplier", "0"],
    ):
        with pytest.raises(SystemExit):
            parse(["eval", "tbench", *bad])


def test_the_default_is_the_weekly_subset(tmp_path: Path) -> None:
    harbor = FakeHarbor()
    code, out, err = invoke(tmp_path, harbor, "--out", "job")
    assert code == 0
    spec, names = harbor.jobs[0]
    assert tuple(name.rsplit("/", 1)[-1] for name in names) == WEEKLY_SUBSET
    assert (spec.out, spec.job_name, spec.atrox_home) == (
        tmp_path.resolve(),
        "job",
        (tmp_path / "job" / "home").resolve(),
    )
    assert spec.dataset == "terminal-bench/terminal-bench-2-1@6"
    assert "- pass rate: 20/20 = 100%" in out
    assert (tmp_path / "job" / SUMMARY_FILE).read_text() == out
    assert "harbor run -d terminal-bench/terminal-bench-2-1@6" in err
    assert "no longer ranks" not in err


def test_a_subset_or_named_tasks(tmp_path: Path) -> None:
    harbor = FakeHarbor(reward=0.0)
    code, out, _ = invoke(tmp_path, harbor, "--subset", "3", "--out", "a", "--model", "m")
    assert code == 0  # failures are results
    spec, names = harbor.jobs[0]
    assert names == tuple(f"terminal-bench/{name}" for name in WEEKLY_SUBSET[:3])
    assert spec.model == "m"
    assert spec.overrides == {"provider": {"model": "m"}}
    assert "- pass rate: 0/3 = 0%" in out
    invoke(tmp_path, harbor, "--tasks", "fix-git", "--out", "b")
    assert harbor.jobs[1][1] == ("terminal-bench/fix-git",)


def test_list_runs_nothing(tmp_path: Path) -> None:
    harbor = FakeHarbor()
    code, out, _ = invoke(tmp_path, harbor, "--subset", "2", "--list", "--out", "x")
    assert code == 0
    assert out.splitlines() == [f"terminal-bench/{name}" for name in WEEKLY_SUBSET[:2]]
    assert harbor.jobs == []


def test_infrastructure_errors_and_bad_input(tmp_path: Path) -> None:
    code, _, err = invoke(tmp_path, FakeHarbor(reward=None), "--subset", "1", "--out", "i")
    assert code == 1
    assert "1 trials ended in an infrastructure error" in err
    code, _, err = invoke(tmp_path, FakeHarbor(), "--tasks", "nope", "--out", "n")
    assert code == 2
    assert "not in terminal-bench/terminal-bench-2-1@6: nope" in err
    home = tmp_path / "bad-home"
    home.mkdir()
    (home / "config.toml").write_text("[engine]\nmax_steps = 0\n")
    code, _, err = invoke(tmp_path, FakeHarbor(), "--eval-home", str(home), "--out", "c")
    assert code == 2
    assert "max_steps" in err


@pytest.mark.skipif(importlib.util.find_spec("harbor") is not None, reason="Harbor is installed")
def test_without_harbor_the_command_says_how_to_install_it(tmp_path: Path) -> None:
    out, err = io.StringIO(), io.StringIO()
    code = run(
        parse(["eval", "tbench", "--list"]), Runtime(env={}, cwd=tmp_path), Console(out, err)
    )
    assert code == 2
    assert "pip install 'atrox[tbench]'" in err.getvalue()
