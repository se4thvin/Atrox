"""The task format and the suites that ship with the repository."""

from pathlib import Path

import pytest
from evals_fixtures import TASKS_DIR, hello_replay, write_task

from atrox.evals import EvalError, load_task, load_tasks


def test_shipped_suites_have_the_agreed_sizes() -> None:
    tasks = load_tasks(TASKS_DIR)
    by_suite: dict[str, list[str]] = {}
    for task in tasks:
        by_suite.setdefault(task.suite, []).append(task.task_id)
    assert {suite: len(ids) for suite, ids in by_suite.items()} == {
        "coding-small": 5,
        "long-horizon": 5,
        "protocol": 10,
        "reasoning": 1,
    }
    assert [task.key for task in tasks] == sorted(task.key for task in tasks)
    assert by_suite["coding-small"] == [
        "add-cli-flag",
        "fix-failing-test",
        "fix-from-stack-trace",
        "implement-stockroom",  # replaced a task that restated a public problem
        "refactor-shared-helper",
    ]
    assert by_suite["long-horizon"] == [
        "ledger-migration",
        "release-chain",
        "service-audit",
        "triage-scenarios",
        "weather-pipeline",
    ]


def test_long_horizon_tasks_have_room_and_report_facts_or_checks() -> None:
    for task in load_tasks(TASKS_DIR):
        if task.suite != "long-horizon":
            continue
        assert task.meta.timeout_s >= 2400, task.key
        assert task.meta.max_steps >= 100, task.key
        assert "long-horizon" in task.meta.tags, task.key
        verifier = task.verify_script
        if task.verify_files is not None:
            verifier += "".join(
                p.read_text(encoding="utf-8") for p in task.verify_files.rglob("*.py")
            )
        assert "CHECK " in verifier or "FACT " in verifier, task.key
        if "retention" in task.meta.tags:
            assert "FACT " in verifier, task.key
            assert "n/a" in verifier, task.key  # a fact can be never attempted


@pytest.mark.parametrize("task", load_tasks(TASKS_DIR), ids=lambda task: task.key)
def test_shipped_task_is_complete(task: object) -> None:
    from atrox.evals import EvalTask  # noqa: PLC0415

    assert isinstance(task, EvalTask)
    assert task.prompt
    assert task.verify_script.startswith("#!/usr/bin/env bash\n")
    assert "\r" not in task.verify_script
    assert "exit 1" in task.verify_script  # it can fail
    assert task.meta.tags
    assert (task.directory / "meta.toml").is_file()
    # The verifier must not need the network.
    for word in ("pip install", "npm install", "apt-get", "https://"):
        assert word not in task.verify_script


def test_shipped_replays_cover_two_protocol_tasks() -> None:
    with_replay = [task.key for task in load_tasks(TASKS_DIR) if task.replay is not None]
    assert with_replay == ["protocol/create-and-edit", "protocol/edit-near-miss"]


def test_load_task_reads_every_part(tmp_path: Path) -> None:
    directory = write_task(
        tmp_path,
        "suite-a/task-1",
        prompt="  Do it.\n",
        verify="#!/bin/sh\r\nexit 0\r\n",
        meta='tags = ["x"]\ntimeout_s = 30\nmax_steps = 7\ndifficulty = "hard"\n',
        replay=hello_replay(),
        fixture={"a.txt": "a"},
        verify_files={"expected/a.txt": "a"},
    )
    task = load_task(directory)
    assert task.key == "suite-a/task-1"
    assert task.prompt == "Do it."
    assert task.verify_script == "#!/bin/sh\nexit 0\n"
    assert (task.meta.tags, task.meta.timeout_s, task.meta.max_steps) == (("x",), 30.0, 7)
    assert task.meta.difficulty == "hard"
    assert task.fixture == directory / "fixture"
    assert task.verify_files == directory / "verify"
    assert task.replay is not None
    assert len(task.replay.steps) == 3


def test_defaults_without_optional_parts(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path))
    assert task.fixture is None
    assert task.verify_files is None
    assert task.replay is None
    assert task.meta.max_steps == 40


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"prompt": "  \n"}, "task.md is empty"),
        ({"verify": "\n"}, "verify.sh is empty"),
        ({"meta": "max_steps = 0\n"}, "invalid meta.toml"),
        ({"meta": "max_steps = \n"}, "invalid meta.toml"),
        ({"meta": 'colour = "red"\n'}, "invalid meta.toml"),
        ({"replay": {"steps": [], "expect": []}}, "invalid meta.toml or replay.json"),
        (
            {"replay": {"steps": [{"text": "x"}], "expect": [{"path": "a"}]}},
            "exactly one of equals, contains and absent",
        ),
    ],
)
def test_invalid_tasks_are_refused(tmp_path: Path, change: dict[str, object], message: str) -> None:
    directory = write_task(tmp_path, **change)  # type: ignore[arg-type]
    with pytest.raises(EvalError, match=message):
        load_task(directory)


def test_missing_files_and_bad_names(tmp_path: Path) -> None:
    directory = write_task(tmp_path)
    (directory / "verify.sh").unlink()
    with pytest.raises(EvalError, match=r"missing verify\.sh"):
        load_task(directory)
    with pytest.raises(EvalError, match="not a valid name"):
        load_task(write_task(tmp_path, "demo/Bad_Name"))


def test_selection_by_suite_and_name(tmp_path: Path) -> None:
    for name in ("alpha/one", "alpha/two", "beta/one", "beta/three"):
        write_task(tmp_path, name)
    (tmp_path / ".hidden").mkdir()

    def keys(**kwargs: object) -> list[str]:
        return [task.key for task in load_tasks(tmp_path, **kwargs)]  # type: ignore[arg-type]

    assert keys() == ["alpha/one", "alpha/two", "beta/one", "beta/three"]
    assert keys(suites=["beta"]) == ["beta/one", "beta/three"]
    assert keys(names=["three", "alpha/one"]) == ["alpha/one", "beta/three"]
    assert keys(suites=["alpha"], names=["one"]) == ["alpha/one"]
    with pytest.raises(EvalError, match="ambiguous"):
        keys(names=["one"])
    with pytest.raises(EvalError, match="unknown task: nine"):
        keys(names=["nine"])
    with pytest.raises(EvalError, match="unknown suite: gamma"):
        keys(suites=["gamma"])
    with pytest.raises(EvalError, match="no task directory"):
        load_tasks(tmp_path / "nowhere")
    (tmp_path / "empty-root").mkdir()
    with pytest.raises(EvalError, match="no tasks to run"):
        load_tasks(tmp_path / "empty-root")
