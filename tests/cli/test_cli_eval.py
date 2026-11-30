"""``atrox eval run|report|compare`` over fakes."""

import json
from functools import partial
from pathlib import Path

import pytest
from cli_fixtures import Cli

from atrox.app import home_path_problem
from atrox.app.paths import HOME_DEPTH, WINDOWS_MAX_PATH
from atrox.app.testing import FakeWiring, fake_wiring
from atrox.cli import evalcmd
from atrox.cli.args import parse
from atrox.evals import EvalResults, is_verify_command, load_results, save_results
from atrox.providers.fake import response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall, fake_result

TASKS_DIR = Path(__file__).resolve().parents[2] / "evals" / "tasks"
REPLAYED = "create-and-edit,edit-near-miss"


def run_replay(cli: Cli, out: Path, *extra: str) -> int:
    return cli(
        "eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", REPLAYED,
        "--out", str(out), *extra,
    )  # fmt: skip


def refusing_wiring() -> FakeWiring:
    """A model that does nothing useful and a verifier that says no."""

    def shell(call: FakeCall) -> ExecResult:
        if is_verify_command(call.cmd):
            return fake_result(stdout="FAIL: nothing was done\n", exit_code=1)
        return fake_result()

    return fake_wiring(response("I would rather not."), response("Still no."), shell=shell)


def test_parse_eval_run() -> None:
    invocation = parse(
        ["eval", "run", "--suite", "protocol,coding-small", "--suite", "x", "--tasks", "a, b",
         "--repeat", "3", "--parallel", "2", "--out", "results/r1", "--replay",
         "--model", "qwen", "--tasks-dir", "t", "--work-dir", "w", "--resume", "--no-fail"]
    )  # fmt: skip
    assert invocation.command == "eval.run"
    assert invocation.suites == ("protocol", "coding-small", "x")
    assert invocation.task_names == ("a", "b")
    assert (invocation.repeat, invocation.parallel, invocation.replay) == (3, 2, True)
    assert (invocation.eval_resume, invocation.no_fail) == (True, True)
    assert invocation.resume is None  # `--resume` of `eval run` is not a session to resume
    assert (invocation.out, invocation.tasks_dir, invocation.work_dir) == (
        Path("results/r1"),
        Path("t"),
        Path("w"),
    )
    assert invocation.overrides == {"provider": {"model": "qwen"}}


def test_parse_eval_defaults_and_other_actions() -> None:
    run = parse(["eval", "run"])
    assert (run.suites, run.task_names, run.repeat, run.parallel, run.out) == ((), (), 1, 1, None)
    assert (run.eval_resume, run.no_fail) == (False, False)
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
    assert summary["overall"]["infra_errors"] == 0
    assert [row["name"] for row in summary["tasks"]] == [
        "protocol/create-and-edit",
        "protocol/edit-near-miss",
    ]
    assert cli("eval", "compare", str(out), str(out)) == 0
    assert "insufficient samples" in cli.out  # two runs a side can show nothing
    assert "overall (2 common tasks)" in cli.out
    assert cli.out.startswith(f"A: {out} (")


def test_existing_results_need_resume(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    assert run_replay(cli, out) == 0
    first = {run.session_id for run in load_results(out).runs}
    # Without --resume two evaluations are never mixed.
    assert run_replay(cli, out, "--repeat", "2") == 2
    assert "already holds results" in cli.err
    assert "--resume" in cli.err
    assert {run.session_id for run in load_results(out).runs} == first
    # With it, the judged runs are kept and the missing ones made.
    assert run_replay(cli, out, "--repeat", "2", "--resume") == 0
    assert "resuming" in cli.err
    assert "2 runs kept, 0 infrastructure errors to be made again" in cli.err
    assert "[1/2] protocol/create-and-edit #2 ..." in cli.err  # repeat 1 is not run again
    results = load_results(out)
    assert len(results.runs) == 4
    assert first < {run.session_id for run in results.runs}


def test_resume_makes_infrastructure_errors_again(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    assert run_replay(cli, out) == 0
    # As if the model server had gone away during the first of the two runs.
    stored = load_results(out)
    broken = stored.runs[0].model_copy(
        update={"status": "infra_error", "end_reason": "provider_unavailable"}
    )
    save_results(out / "results.json", stored.model_copy(update={"runs": (broken, stored.runs[1])}))
    assert cli("eval", "report", str(out)) == 0
    assert "Infrastructure errors" in cli.out
    assert f"| {broken.task} |  0/0 |" in cli.out

    assert run_replay(cli, out, "--resume") == 0
    assert "1 runs kept, 1 infrastructure errors to be made again" in cli.err
    assert f"[1/1] {broken.task} #1 ..." in cli.err
    results = load_results(out)
    assert sorted((run.task, run.status) for run in results.runs) == [
        ("protocol/create-and-edit", "passed"),
        ("protocol/edit-near-miss", "passed"),
    ]
    assert broken.session_id not in {run.session_id for run in results.runs}
    assert "Infrastructure errors" not in cli.out


def test_resume_refuses_what_it_cannot_continue(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    assert run_replay(cli, out, "--resume") == 2
    assert "nothing to resume" in cli.err
    assert not out.exists()
    save_results(out / "results.json", EvalResults(mode="sandbox", model="qwen"))
    assert run_replay(cli, out, "--resume") == 2
    assert "was made in sandbox mode" in cli.err
    save_results(out / "results.json", EvalResults(mode="replay", model="another-model"))
    assert run_replay(cli, out, "--resume") == 2
    assert "was made with the model another-model" in cli.err


def test_default_output_directory_is_under_the_home(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    assert cli("eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", REPLAYED) == 0
    (out,) = (cli.home / "evals").iterdir()
    assert (out / "results.json").is_file()


def test_a_failing_run_gives_exit_code_1_unless_no_fail(tmp_path: Path) -> None:
    # Without --replay the session comes from the runtime's wiring.
    argv = ["eval", "run", "--tasks-dir", str(TASKS_DIR), "--tasks", "create-and-edit"]
    cli = Cli(tmp_path, wiring=refusing_wiring().wiring)
    out = tmp_path / "out"
    assert cli(*argv, "--out", str(out)) == 1
    assert "FAILED (turn completed" in cli.err
    assert "Failed runs:" in cli.out
    results = load_results(out)
    assert (results.mode, results.sandbox) == ("sandbox", "docker")
    assert results.runs[0].verify_output == "FAIL: nothing was done\n"

    cli = Cli(tmp_path, wiring=refusing_wiring().wiring)
    assert cli(*argv, "--out", str(tmp_path / "out2"), "--no-fail") == 0
    assert "FAILED (turn completed" in cli.err
    assert "| overall                  |  0/1 |   0% |" in cli.out


def test_infrastructure_error_gives_exit_code_1_even_with_no_fail(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    code = cli(
        "eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--tasks", "grep-glob",
        "--out", str(tmp_path / "out"), "--no-fail",
    )  # fmt: skip
    assert code == 1
    assert "INFRA ERROR (not counted; turn error): EvalError: protocol/grep-glob has no" in cli.err
    assert "1 runs ended in an infrastructure error and are not counted" in cli.err
    assert "| protocol/grep-glob |  0/0 |    - |" in cli.out
    assert "Infrastructure errors (not attempts" in cli.out
    assert "Failed runs" not in cli.out


def test_evaluation_stops_after_repeated_infrastructure_errors(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    out = tmp_path / "out"
    code = cli(
        "eval", "run", "--replay", "--tasks-dir", str(TASKS_DIR), "--out", str(out),
        "--tasks", "grep-glob,read-paging,spilled-log,todo-plan,noisy-install",
    )  # fmt: skip
    assert code == 1
    assert len(load_results(out).runs) == 3
    assert "[4/5]" not in cli.err
    assert "2 runs were not made" in cli.err
    assert (out / "summary.md").is_file()


def test_results_that_cannot_be_saved_stop_the_evaluation_with_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: this surfaced as "internal error: ExceptionGroup".
    calls = {"n": 0}

    def flaky(path: Path, results: EvalResults) -> None:
        calls["n"] += 1
        if calls["n"] > 1:
            raise OSError(28, "No space left on device")
        save_results(path, results)

    monkeypatch.setattr("atrox.cli.evalcmd.save_results", flaky)
    cli = Cli(tmp_path)
    assert run_replay(cli, tmp_path / "out") == 1
    assert "the evaluation stopped: OSError: [Errno 28] No space left on device" in cli.err
    assert "ExceptionGroup" not in cli.err
    assert "internal error" not in cli.err


def test_host_backend_is_refused(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    code = cli(
        "eval", "run", "--tasks-dir", str(TASKS_DIR), "--tasks", "create-and-edit",
        "--sandbox", "host", "--out", str(tmp_path / "out"),
    )  # fmt: skip
    assert code == 2
    assert "eval run needs the docker sandbox" in cli.err
    assert not (tmp_path / "out").exists()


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
    assert run_replay(cli, tmp_path / "broken", "--resume") == 2
    assert "schema version" in cli.err


def test_the_users_own_configuration_does_not_reach_the_runs(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    # Plan mode would deny the replays' file writes; an evaluation ignores it.
    cli.write_user_config('[permissions]\nmode = "plan"\n')
    assert run_replay(cli, tmp_path / "out") == 0, cli.err
    assert (tmp_path / "out" / "home" / "user").is_dir()


def test_an_eval_home_is_used_when_asked_for(tmp_path: Path) -> None:
    cli = Cli(tmp_path)
    home = tmp_path / "eval-home"
    home.mkdir()
    (home / "config.toml").write_text('[permissions]\nmode = "plan"\n', encoding="utf-8")
    assert run_replay(cli, tmp_path / "out", "--eval-home", str(home), "--no-fail") == 0
    results = load_results(tmp_path / "out")
    assert {run.status for run in results.runs} == {"failed"}  # plan mode applied
    assert list((home / "traces").glob("*.metrics.jsonl"))
    assert not (tmp_path / "out" / "home").exists()


def deep_out(base: Path, length: int) -> Path:
    """An output directory whose ``home`` below it is ``length`` characters long."""
    pad = length - len(str(base / "home")) - 1
    assert pad > 0
    return base / ("o" * pad) if pad < 200 else base / ("o" * 100) / ("o" * (pad - 101))


def test_runs_pass_with_an_eval_home_as_deep_as_windows_allows(tmp_path: Path) -> None:
    # Issue #121: under a deep home every run failed on a 270-character integrity
    # blob path. The deepest home the up-front check lets through must work.
    out = deep_out(tmp_path, WINDOWS_MAX_PATH - HOME_DEPTH)
    cli = Cli(tmp_path)
    assert run_replay(cli, out) == 0, cli.err
    results = load_results(out)
    assert {run.status for run in results.runs} == {"passed"}
    assert all(run.judged for run in results.runs)


def test_an_eval_home_too_deep_for_windows_is_refused_up_front(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        evalcmd,
        "home_path_problem",
        partial(home_path_problem, windows=True, long_paths=lambda: False),
    )
    out = deep_out(tmp_path, WINDOWS_MAX_PATH - HOME_DEPTH + 1)
    cli = Cli(tmp_path)
    assert run_replay(cli, out) == 2
    assert "the evaluation home is too deep" in cli.err
    assert "--out" in cli.err
    assert "LongPathsEnabled" in cli.err
    assert not out.exists()
