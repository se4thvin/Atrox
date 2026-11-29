"""``atrox eval run|report|compare`` over fakes."""

import json
from pathlib import Path

import pytest
from cli_fixtures import Cli

from atrox.app.testing import fake_wiring
from atrox.cli.args import parse
from atrox.evals import load_results
from atrox.providers.fake import response
from atrox.sandbox.fake import fake_result

TASKS_DIR = Path(__file__).resolve().parents[2] / "evals" / "tasks"
REPLAYED = "create-and-edit,edit-near-miss"


def run_replay(cli: Cli, out: Path, *extra: str) -> int:
    return cli(
        "eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", REPLAYED,
        "--out", str(out), *extra,
    )  # fmt: skip


def test_parse_eval_run() -> None:
    invocation = parse(
        ["eval", "run", "--suite", "protocol,coding-small", "--suite", "x", "--tasks", "a, b",
         "--repeat", "3", "--parallel", "2", "--out", "results/r1", "--replay",
         "--model", "qwen", "--tasks-dir", "t", "--work-dir", "w"]
    )  # fmt: skip
    assert invocation.command == "eval.run"
    assert invocation.suites == ("protocol", "coding-small", "x")
    assert invocation.task_names == ("a", "b")
    assert (invocation.repeat, invocation.parallel, invocation.replay) == (3, 2, True)
    assert (invocation.out, invocation.tasks_dir, invocation.work_dir) == (
        Path("results/r1"),
        Path("t"),
        Path("w"),
    )
    assert invocation.overrides == {"provider": {"model": "qwen"}}


def test_parse_eval_defaults_and_other_actions() -> None:
    run = parse(["eval", "run"])
    assert (run.suites, run.task_names, run.repeat, run.parallel, run.out) == ((), (), 1, 1, None)
    assert parse(["eval", "report", "r.json", "--json"]).results == (Path("r.json"),)
    assert parse(["eval", "compare", "a", "b"]).results == (Path("a"), Path("b"))
    assert parse(["doctor"]).repeat == 1
    for bad in (["eval"], ["eval", "run", "--repeat", "0"], ["eval", "compare", "a"]):
        with pytest.raises(SystemExit):
            parse(bad)


def test_replay_run_report_and_compare(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    assert run_replay(cli, out, "--repeat", "2") == 0
    assert "[1/4] protocol/create-and-edit #1 ..." in cli.err
    assert "PASSED (turn completed" in cli.err
    assert "| overall                  |  4/4 | 100% | 51-100% |" in cli.out
    results = load_results(out)
    assert (results.mode, results.model, results.sandbox) == ("replay", "scripted-replay", "fake")
    assert (results.repeat, len(results.runs), results.base_url) == (2, 4, None)
    assert results.finished_at is not None
    assert (out / "summary.md").read_text(encoding="utf-8") == cli.out
    # Sessions and traces stay with the results, not in the user's home.
    assert len(list((out / "home" / "traces").glob("*.metrics.jsonl"))) == 4
    assert not (cli.home / "traces").exists()

    assert cli("eval", "report", str(out)) == 0
    assert cli.out == (out / "summary.md").read_text(encoding="utf-8")
    assert cli("eval", "report", str(out / "results.json"), "--json") == 0
    summary = json.loads(cli.out)
    assert summary["overall"]["passes"] == 4
    assert [row["name"] for row in summary["tasks"]] == [
        "protocol/create-and-edit",
        "protocol/edit-near-miss",
    ]
    assert cli("eval", "compare", str(out), str(out)) == 0
    assert "within noise" in cli.out
    assert cli.out.startswith(f"A: {out} (")


def test_existing_results_are_continued(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    assert run_replay(cli, out) == 0
    first = {run.session_id for run in load_results(out).runs}
    assert run_replay(cli, out, "--repeat", "2") == 0
    assert "continuing" in cli.err
    assert "[1/2] protocol/create-and-edit #2 ..." in cli.err  # repeat 1 is not run again
    results = load_results(out)
    assert len(results.runs) == 4
    assert first < {run.session_id for run in results.runs}


def test_default_output_directory_is_under_the_home(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    assert cli("eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", REPLAYED) == 0
    (out,) = (cli.home / "evals").iterdir()
    assert (out / "results.json").is_file()


def test_a_failing_run_gives_exit_code_1(tmp_path: Path) -> None:
    # Without --replay the session comes from the runtime's wiring: a scripted model
    # that does nothing useful, and a verifier that says no.
    fakes = fake_wiring(response("I would rather not."), response("Still no."))
    fakes.sandbox.backend.on(
        "bash .atrox-eval/verify.sh", fake_result(stdout="FAIL: nothing was done\n", exit_code=1)
    )
    cli = Cli(tmp_path, wiring=fakes.wiring)
    out = tmp_path / "out"
    code = cli(
        "eval", "run", "--tasks-dir", str(TASKS_DIR), "--tasks", "create-and-edit",
        "--out", str(out),
    )  # fmt: skip
    assert code == 1
    assert "FAILED (turn completed" in cli.err
    assert "Runs that did not pass:" in cli.out
    results = load_results(out)
    assert (results.mode, results.sandbox) == ("sandbox", "docker")
    assert results.runs[0].verify_output == "FAIL: nothing was done\n"


def test_task_that_cannot_run_gives_exit_code_1(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    code = cli(
        "eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", "grep-glob",
        "--out", str(tmp_path / "out"),
    )  # fmt: skip
    assert code == 1
    assert "ERROR: EvalError: protocol/grep-glob has no replay.json" in cli.err
    assert "| protocol/grep-glob |  0/0 |    - |" in cli.out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["eval", "run", "--suite", "nope"], "unknown suite: nope"),
        (["eval", "run", "--tasks", "nope"], "unknown task: nope"),
        (["eval", "run", "--tasks-dir", "missing"], "no task directory"),
    ],
)
def test_usage_errors(tmp_path: Path, argv: list[str], message: str) -> None:
    cli = Cli(tmp_path)
    if "--tasks-dir" not in argv:
        argv = [*argv, "--tasks-dir", str(TASKS_DIR)]
    assert cli(*argv) == 2
    assert message in cli.err


def test_report_and_compare_of_missing_results(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    assert cli("eval", "report", str(tmp_path / "none")) == 2
    assert "no results file" in cli.err
    assert cli("eval", "compare", str(tmp_path / "a"), str(tmp_path / "b")) == 2
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "results.json").write_text("[]", encoding="utf-8")
    assert run_replay(cli, tmp_path / "broken") == 2
    assert "schema version" in cli.err
