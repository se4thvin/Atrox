"""The runner, end to end over fakes: no model, no Docker, no network."""

import asyncio
import json
from pathlib import Path

import pytest
from evals_fixtures import TASKS_DIR, hello_replay, make_config, write_task

from atrox.app import Session, Wiring, build_session, sandbox_up
from atrox.app.testing import FakeDocker, FakeWiring, fake_wiring
from atrox.core import AtroxConfig, SandboxError
from atrox.evals import (
    EVAL_DIR_NAME,
    VERIFY_COMMAND,
    EvalRunner,
    EvalTask,
    ReplayEnvironment,
    RunRecord,
    RunStart,
    SandboxEnvironment,
    exit_status_for,
    load_task,
    load_tasks,
)
from atrox.evals.runner import RUN_REPORT_FILE
from atrox.providers.fake import Delay, RawToolCall, ScriptStep, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall, ScriptedProcessRunner, fake_result


def runner_for(tmp_path: Path, environment: object = None) -> EvalRunner:
    return EvalRunner(
        make_config(tmp_path),
        environment if environment is not None else ReplayEnvironment(),  # type: ignore[arg-type]
        work_dir=tmp_path / "work",
    )


def leftovers(tmp_path: Path) -> list[Path]:
    work = tmp_path / "work"
    return list(work.iterdir()) if work.is_dir() else []


class ScriptedEnvironment:
    """Runs every task with the same scripts over fakes, and records what happened."""

    def __init__(
        self, *scripts: tuple[ScriptStep, ...], verify: ExecResult | Exception | None = None
    ) -> None:
        self._scripts = scripts
        self._verify = verify if verify is not None else fake_result(stdout="fine\n")
        self.fakes: list[FakeWiring] = []
        self.workspaces: list[Path] = []
        self.disposed: list[Path] = []
        self.configs: list[AtroxConfig] = []

    @property
    def name(self) -> str:
        return "scripted"

    def _shell(self, call: FakeCall) -> ExecResult:
        if call.cmd != VERIFY_COMMAND:
            return fake_result()
        if isinstance(self._verify, Exception):
            raise self._verify
        return self._verify

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        fakes = fake_wiring(*self._scripts, shell=self._shell)
        self.fakes.append(fakes)
        self.workspaces.append(workspace)
        self.configs.append(config)
        return build_session(config, workspace=workspace, env={}, wiring=fakes.wiring)

    async def dispose(self, workspace: Path, config: AtroxConfig) -> None:
        self.disposed.append(workspace)


# --- replays of the shipped tasks -----------------------------------------------------


async def test_replays_of_shipped_tasks_pass(tmp_path: Path) -> None:
    tasks = [task for task in load_tasks(TASKS_DIR) if task.replay is not None]
    starts: list[RunStart] = []
    seen: list[RunRecord] = []
    records = await runner_for(tmp_path).run(
        tasks, repeat=2, on_start=starts.append, on_record=seen.append
    )
    assert list(records) == seen
    assert [(r.task, r.repeat) for r in records] == [
        ("protocol/create-and-edit", 1),
        ("protocol/edit-near-miss", 1),
        ("protocol/create-and-edit", 2),
        ("protocol/edit-near-miss", 2),
    ]
    assert [(s.index, s.total) for s in starts] == [(1, 4), (2, 4), (3, 4), (4, 4)]
    for run in records:
        assert (run.status, run.end_reason, run.exit_status) == ("passed", "completed", 0)
        assert run.verify_exit_code == 0
        assert run.model == "scripted"
        assert run.context_window == 49_152
        assert run.session_id
        assert run.started_at.endswith("Z")
    first, near_miss = records[0], records[1]
    assert (first.steps, first.requests, first.tool_calls) == (5, 5, 5)
    assert first.tools == {"bash": 1, "edit": 2, "read": 1, "write": 1}
    assert first.tool_errors == 0
    # The scripted near-miss edit fails once and is retried: the failure path is counted.
    assert near_miss.tool_errors == 1
    assert near_miss.tools == {"bash": 1, "edit": 2, "read": 1}
    # Sessions and traces are kept under the configured home; workspaces are not kept.
    home = tmp_path / "home"
    assert len(list((home / "traces").glob("*.metrics.jsonl"))) == 4
    assert len(list((home / "sessions").glob("*.jsonl"))) == 4
    assert leftovers(tmp_path) == []


async def test_failed_expectation_is_a_failed_run(tmp_path: Path) -> None:
    task = load_task(
        write_task(tmp_path / "tasks", replay=hello_replay(content="hello\n", expect="hi\n"))
    )
    run = await runner_for(tmp_path).run_one(task)
    assert (run.status, run.verify_exit_code, run.end_reason) == ("failed", 1, "completed")
    assert "hello.txt: content differs" in run.verify_output
    assert not run.passed
    assert run.judged


async def test_replay_expectations(tmp_path: Path) -> None:
    replay = hello_replay()
    replay["expect"] = [
        {"path": "hello.txt", "contains": "bye"},
        {"path": "missing.txt", "contains": "x"},
        {"path": "hello.txt", "absent": True},
        {"path": "kept.txt", "absent": True},
        {"path": "kept.txt", "equals": "k"},
    ]
    task = load_task(write_task(tmp_path / "tasks", replay=replay, fixture={"kept.txt": "k"}))
    run = await runner_for(tmp_path).run_one(task)
    assert run.verify_output.splitlines() == [
        "hello.txt: does not contain 'bye'",
        "missing.txt: missing",
        "hello.txt: exists but must not",
        "kept.txt: exists but must not",
    ]


async def test_task_without_replay_is_an_error_record(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    run = await runner_for(tmp_path).run_one(task, 3)
    assert (run.status, run.repeat, run.end_reason) == ("error", 3, "error")
    assert run.error is not None
    assert "has no replay.json" in run.error
    assert not run.judged
    assert leftovers(tmp_path) == []


# --- what the runner hands to the session and the verifier ----------------------------


def finishing_scripts() -> tuple[tuple[ScriptStep, ...], ...]:
    return (
        response(tool_calls=[RawToolCall("bash", json.dumps({"command": "true"}))]),
        response("Done."),
    )


async def test_fixture_budget_and_verifier_files(tmp_path: Path) -> None:
    task = load_task(
        write_task(
            tmp_path / "tasks",
            meta="timeout_s = 77\nmax_steps = 9\nverify_timeout_s = 5\n",
            fixture={"src/a.txt": "a", "__pycache__/x.pyc": "junk"},
            verify_files={"expected/a.txt": "wanted"},
        )
    )
    environment = ScriptedEnvironment(*finishing_scripts())
    seen: dict[str, object] = {}

    original = environment.session

    def session(task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        seen["files"] = sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*"))
        return original(task, workspace, config)

    environment.session = session  # type: ignore[method-assign]
    run = await runner_for(tmp_path, environment).run_one(task)
    assert run.status == "passed"
    assert run.verify_output == "fine\n"
    # The fixture was copied into a fresh workspace (without caches), which is gone now.
    assert seen["files"] == ["src", "src/a.txt"]
    assert environment.disposed == environment.workspaces
    assert not environment.workspaces[0].exists()
    # The task's budget replaced the engine's limits; tracing is on.
    config = environment.configs[0]
    assert (config.engine.max_steps, config.engine.max_turn_seconds) == (9, 77.0)
    assert config.tracing.enabled
    # The verifier, its files and the run report were put into the sandbox, then it ran.
    backend = environment.fakes[0].sandbox.backend
    eval_dir = f"/workspace/{EVAL_DIR_NAME}"
    assert backend.files[f"{eval_dir}/verify.sh"] == b"test -f hello.txt\n"
    assert backend.files[f"{eval_dir}/expected/a.txt"] == b"wanted"
    report = json.loads(backend.files[f"{eval_dir}/{RUN_REPORT_FILE}"])
    assert report == {
        "task": "demo/hello",
        "end_reason": "completed",
        "tool_calls": [{"name": "bash", "arguments": {"command": "true"}}],
    }
    call = backend.calls[-1]
    assert (call.cmd, call.timeout_s) == (VERIFY_COMMAND, 5.0)
    assert call.env == {"EVAL_DIR": eval_dir}


async def test_tracing_is_forced_on(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts())
    config = make_config(tmp_path, tracing={"enabled": False})
    run = await EvalRunner(config, environment, work_dir=tmp_path / "work").run_one(task)
    assert (run.requests, run.tool_calls) == (2, 1)


async def test_verifier_that_cannot_run_is_an_error(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts(), verify=SandboxError("container gone"))
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.verify_exit_code, run.end_reason) == ("error", None, "completed")
    assert run.error == "the verifier could not run: SandboxError: container gone"
    assert run.steps == 2  # the turn's metrics are still recorded


async def test_verifier_exit_status_decides(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(
        *finishing_scripts(), verify=fake_result(stdout="FAIL: no\n", stderr="x\n", exit_code=3)
    )
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.verify_exit_code, run.verify_output) == ("failed", 3, "FAIL: no\nx\n")


async def test_turn_that_hits_the_step_limit_is_still_verified(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks", meta="max_steps = 1\n"))
    environment = ScriptedEnvironment(*finishing_scripts())
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.end_reason, run.exit_status) == ("passed", "step_limit", 3)
    assert run.error  # the engine's explanation of the limit


async def test_turn_error_is_recorded(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment()  # the model has nothing to say: the turn fails
    run = await runner_for(tmp_path, environment).run_one(task)
    assert run.status == "passed"  # the fake verifier is content
    assert run.end_reason != "completed"
    assert run.exit_status == 1
    assert run.error


def test_exit_status_for_no_result() -> None:
    assert exit_status_for(None) == 130


# --- scheduling -----------------------------------------------------------------------


async def test_skip_and_parallel(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    tasks = [load_task(write_task(root, f"demo/t{n}", replay=hello_replay())) for n in range(1, 4)]
    records = await runner_for(tmp_path).run(
        tasks, repeat=2, parallel=3, skip={("demo/t1", 1), ("demo/t3", 2)}
    )
    assert sorted((r.task, r.repeat) for r in records) == [
        ("demo/t1", 2),
        ("demo/t2", 1),
        ("demo/t2", 2),
        ("demo/t3", 1),
    ]
    assert all(r.passed for r in records)
    assert leftovers(tmp_path) == []


async def test_bad_counts_are_refused(tmp_path: Path) -> None:
    runner = runner_for(tmp_path)
    with pytest.raises(ValueError, match="at least 1"):
        await runner.run([], repeat=0)
    with pytest.raises(ValueError, match="at least 1"):
        await runner.run([], parallel=0)


async def test_cancellation_cleans_up(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment((Delay(3600),))
    runner = runner_for(tmp_path, environment)
    running = asyncio.create_task(runner.run([task]))
    for _ in range(2000):
        if environment.fakes and environment.fakes[0].provider.calls:
            break
        await asyncio.sleep(0.005)
    assert environment.fakes[0].provider.calls, "the turn never reached the model"
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert environment.disposed == environment.workspaces
    assert leftovers(tmp_path) == []


# --- the sandbox environment ----------------------------------------------------------


async def test_sandbox_environment_uses_the_given_wiring(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    fakes = fake_wiring(*finishing_scripts())
    environment = SandboxEnvironment(env={}, wiring=fakes.wiring)
    assert environment.name == "sandbox"
    run = await runner_for(tmp_path, environment).run_one(task)
    assert run.status == "passed"  # the fake shell answers the verifier with exit 0
    assert fakes.runner.calls == []  # no docker command: the backend was given


async def test_sandbox_environment_removes_the_container(tmp_path: Path) -> None:
    docker = FakeDocker()
    process_runner = ScriptedProcessRunner(docker)
    environment = SandboxEnvironment(wiring=Wiring(runner=process_runner))
    workspace = tmp_path / "ws"
    workspace.mkdir()
    config = make_config(tmp_path)
    await sandbox_up(config.sandbox.model_copy(update={"workspace": workspace}), process_runner)
    assert any("up" in argv for argv in docker.commands)
    await environment.dispose(workspace, config)
    down = [argv for argv in docker.commands if "down" in argv]
    assert len(down) == 1
    assert "--volumes" in down[0]
    assert docker.container is None
    # The host backend has no container, and a missing Docker is not an error here.
    before = len(docker.commands)
    await environment.dispose(workspace, make_config(tmp_path, sandbox={"backend": "host"}))
    assert len(docker.commands) == before
    gone = SandboxEnvironment(wiring=Wiring(runner=ScriptedProcessRunner(FakeDocker(daemon=False))))
    await gone.dispose(workspace, make_config(tmp_path))


async def test_turn_that_overruns_its_time_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atrox.evals.runner.TIMEOUT_GRACE_S", 0.0)
    task = load_task(write_task(tmp_path / "tasks", meta="timeout_s = 0.2\n"))
    environment = ScriptedEnvironment((Delay(3600),))
    run = await runner_for(tmp_path, environment).run_one(task)
    # The engine's own time limit and the runner's backstop are both at 0.2 s here;
    # whichever fires, the turn is over, the verifier still ran and nothing is left.
    assert run.end_reason in {"time_limit", "eval_timeout", "interrupted"}
    assert run.exit_status in {3, 130}
    assert run.status == "passed"
    assert run.error
    assert leftovers(tmp_path) == []


async def test_workspace_that_cannot_be_created_is_an_error(tmp_path: Path) -> None:
    blocker = tmp_path / "work"
    blocker.write_text("a file where the work directory should be", encoding="utf-8")
    task = load_task(write_task(tmp_path / "tasks", replay=hello_replay()))
    run = await EvalRunner(make_config(tmp_path), ReplayEnvironment(), work_dir=blocker).run_one(
        task
    )
    assert (run.status, run.end_reason) == ("error", "error")
    assert run.error is not None
