"""The runner, end to end over fakes: no model, no Docker, no network."""

import asyncio
import io
import json
import os
import stat
import tarfile
import threading
from collections.abc import Callable
from pathlib import Path

import pytest
from evals_fixtures import TASKS_DIR, hello_replay, make_config, write_task

from atrox.app import Session, Wiring, build_session, sandbox_up
from atrox.app.testing import FakeDocker, FakeWiring, fake_wiring
from atrox.core import AtroxConfig, ProviderUnavailable, SandboxError
from atrox.evals import (
    EVAL_DIR_PREFIX,
    EvalRunner,
    EvalTask,
    ReplayEnvironment,
    RunRecord,
    RunStart,
    SandboxEnvironment,
    exit_status_for,
    is_verify_command,
    load_task,
    load_tasks,
)
from atrox.evals import runner as runner_module
from atrox.evals.runner import RUN_REPORT_FILE
from atrox.providers.fake import Delay, Fail, RawToolCall, ScriptStep, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall, ScriptedProcessRunner, fake_result

Answer = ExecResult | Exception | None


def runner_for(tmp_path: Path, environment: object = None) -> EvalRunner:
    return EvalRunner(
        make_config(tmp_path),
        environment if environment is not None else ReplayEnvironment(),  # type: ignore[arg-type]
        work_dir=tmp_path / "work",
    )


def leftovers(tmp_path: Path) -> list[Path]:
    work = tmp_path / "work"
    return list(work.iterdir()) if work.is_dir() else []


def is_install(call: FakeCall) -> bool:
    return isinstance(call.cmd, str) and call.cmd.startswith(f"mkdir -m 700 {EVAL_DIR_PREFIX}")


def unpack(archive: bytes | None) -> dict[str, bytes]:
    assert archive is not None
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        return {
            member.name: handle.read()
            for member in tar.getmembers()
            if (handle := tar.extractfile(member)) is not None
        }


class ScriptedEnvironment:
    """Runs every task with the same scripts over fakes, and records what happened.

    ``verify``, ``install`` and ``probe`` are the sandbox's answers to the
    verifier, to its installation and to the ``true`` the runner sends after a
    failed installation; an exception stands for a sandbox that broke.
    """

    def __init__(
        self,
        *scripts: tuple[ScriptStep, ...],
        verify: Answer = None,
        install: Answer = None,
        probe: Answer = None,
    ) -> None:
        self._scripts = scripts
        self._verify = verify if verify is not None else fake_result(stdout="fine\n")
        self._install = install
        self._probe = probe
        self.fakes: list[FakeWiring] = []
        self.workspaces: list[Path] = []
        self.disposed: list[Path] = []
        self.configs: list[AtroxConfig] = []
        self.before_session: Callable[[Path], None] | None = None

    @property
    def name(self) -> str:
        return "scripted"

    def _shell(self, call: FakeCall) -> ExecResult:
        answer: Answer = None
        if is_verify_command(call.cmd):
            answer = self._verify
        elif is_install(call):
            answer = self._install
        elif call.cmd == "true":
            answer = self._probe
        if isinstance(answer, Exception):
            raise answer
        return answer if answer is not None else fake_result()

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        if self.before_session is not None:
            self.before_session(workspace)
        fakes = fake_wiring(*self._scripts, shell=self._shell)
        self.fakes.append(fakes)
        self.workspaces.append(workspace)
        self.configs.append(config)
        return build_session(config, workspace=workspace, env={}, wiring=fakes.wiring)

    async def dispose(self, workspace: Path, config: AtroxConfig) -> None:
        self.disposed.append(workspace)


def finishing_scripts() -> tuple[tuple[ScriptStep, ...], ...]:
    return (
        response(tool_calls=[RawToolCall("bash", json.dumps({"command": "true"}))]),
        response("Done."),
    )


FAILING = fake_result(stdout="FAIL: no\n", stderr="x\n", exit_code=3)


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
        assert run.leftover_workspace is None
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


async def test_task_without_replay_is_an_infra_error(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    run = await runner_for(tmp_path).run_one(task, 3)
    assert (run.status, run.repeat, run.end_reason) == ("infra_error", 3, "error")
    assert run.error is not None
    assert "has no replay.json" in run.error
    assert not run.judged
    assert leftovers(tmp_path) == []


# --- what the runner hands to the session and the verifier ----------------------------


async def test_fixture_budget_and_verifier_files(tmp_path: Path) -> None:
    task = load_task(
        write_task(
            tmp_path / "tasks",
            meta="timeout_s = 77\nmax_steps = 9\nverify_timeout_s = 5\n",
            fixture={"src/a.txt": "a", "__pycache__/x.pyc": "junk"},
            verify_files={"expected/a.txt": "wanted", "verify.sh": "exit 0  # not this one\n"},
        )
    )
    environment = ScriptedEnvironment(*finishing_scripts())
    seen: dict[str, object] = {}

    def look(workspace: Path) -> None:
        seen["files"] = sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*"))

    environment.before_session = look
    config = make_config(tmp_path, sandbox={"container_name": "shared-by-mistake"})
    run = await EvalRunner(config, environment, work_dir=tmp_path / "work").run_one(task)
    assert run.status == "passed"
    assert run.verify_output == "fine\n"
    # The fixture was copied into a fresh workspace (without caches), which is gone now.
    assert seen["files"] == ["src", "src/a.txt"]
    assert environment.disposed == environment.workspaces
    assert not environment.workspaces[0].exists()
    # The task's budget replaced the engine's limits; tracing is on; every run gets
    # a container of its own.
    used = environment.configs[0]
    assert (used.engine.max_steps, used.engine.max_turn_seconds) == (9, 77.0)
    assert used.tracing.enabled
    assert used.sandbox.container_name is None
    # The verifier was installed outside the workspace, under a name nobody could
    # know before, from one archive, and then run from there.
    backend = environment.fakes[0].sandbox.backend
    install, verify = backend.calls[-2], backend.calls[-1]
    assert is_install(install)
    assert isinstance(install.cmd, str)
    eval_dir = install.cmd.split()[3]
    assert eval_dir.startswith(EVAL_DIR_PREFIX)
    assert len(eval_dir) == len(EVAL_DIR_PREFIX) + 16
    assert install.cmd == f"mkdir -m 700 {eval_dir} && tar -xf - -C {eval_dir}"
    assert (verify.cmd, verify.timeout_s) == (f"bash {eval_dir}/verify.sh", 5.0)
    assert verify.env == {"EVAL_DIR": eval_dir}
    files = unpack(install.stdin)
    # The task's own verify.sh wins over a file of that name in verify/.
    assert files["verify.sh"] == b"test -f hello.txt\n"
    assert files["expected/a.txt"] == b"wanted"
    assert json.loads(files[RUN_REPORT_FILE]) == {
        "task": "demo/hello",
        "end_reason": "completed",
        "tool_calls": [{"name": "bash", "arguments": {"command": "true"}}],
    }
    # Nothing of the verifier was written into the workspace.
    assert not any("atrox-eval" in path or "verify" in path for path in backend.files)


async def test_each_run_gets_another_verifier_directory(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts())
    runner = runner_for(tmp_path, environment)
    await runner.run_one(task)
    await runner.run_one(task)
    commands = [fakes.sandbox.backend.calls[-1].cmd for fakes in environment.fakes]
    assert all(is_verify_command(command) for command in commands)
    assert commands[0] != commands[1]
    assert not is_verify_command("bash .atrox-eval/verify.sh")
    assert not is_verify_command(["bash", f"{EVAL_DIR_PREFIX}00/verify.sh"])


async def test_verifier_is_read_from_the_task_source_after_the_turn(tmp_path: Path) -> None:
    directory = write_task(tmp_path / "tasks")
    task = load_task(directory)
    environment = ScriptedEnvironment(*finishing_scripts(), *finishing_scripts())

    def change_source(_: Path) -> None:
        (directory / "verify.sh").write_bytes(b"echo from the source now\r\n")

    environment.before_session = change_source
    runner = runner_for(tmp_path, environment)
    await runner.run_one(task)
    files = unpack(environment.fakes[0].sandbox.backend.calls[-2].stdin)
    assert files["verify.sh"] == b"echo from the source now\n"
    # A task source without its verifier cannot judge: not the agent's fault.
    environment.before_session = lambda _: (directory / "verify.sh").unlink()
    run = await runner.run_one(task)
    assert run.status == "infra_error"
    assert run.error is not None
    assert "verify.sh" in run.error


async def test_tracing_is_forced_on(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts())
    config = make_config(tmp_path, tracing={"enabled": False})
    run = await EvalRunner(config, environment, work_dir=tmp_path / "work").run_one(task)
    assert (run.requests, run.tool_calls) == (2, 1)


# --- who is to blame ------------------------------------------------------------------


async def test_verifier_exit_status_decides(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts(), verify=FAILING)
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.verify_exit_code, run.verify_output) == ("failed", 3, "FAIL: no\nx\n")
    assert not run.verify_timed_out


async def test_facts_and_long_horizon_figures_are_recorded(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    head = "FACT kept tag\nFACT lost early-id\n"
    verify = fake_result(stdout=head + "x" * 5000 + "\nFAIL: lost one\n", exit_code=1)
    environment = ScriptedEnvironment(*finishing_scripts(), verify=verify)
    run = await runner_for(tmp_path, environment).run_one(task)
    # Facts are read from the whole output, not only from the tail that is kept.
    assert "FACT" not in run.verify_output
    assert (run.facts_kept, run.facts_lost) == (["tag"], ["early-id"])
    assert (run.compactions, run.compaction_failures, run.cache_breaks, run.rereads) == (0, 0, 0, 0)


async def test_verifier_timeout_is_a_marked_failure(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks", meta="verify_timeout_s = 4\n"))
    environment = ScriptedEnvironment(
        *finishing_scripts(), verify=fake_result(exit_code=124, timed_out=True)
    )
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.verify_timed_out) == ("failed", True)
    assert run.error == "the verifier did not finish within 4s"


async def test_sandbox_failure_while_verifying_is_an_infra_error(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts(), verify=SandboxError("container gone"))
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.verify_exit_code, run.end_reason) == (
        "infra_error",
        None,
        "completed",
    )
    assert run.error == "the verifier could not run: SandboxError: container gone"
    assert run.steps == 2  # the turn's metrics are still recorded


async def test_install_blocked_by_the_agent_is_a_failed_run(tmp_path: Path) -> None:
    # The verifier cannot be unpacked, but the sandbox still runs commands: this is
    # the state the agent left (a full /tmp, say), so the run counts, as a failure.
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(
        *finishing_scripts(),
        install=fake_result(stderr="tar: write error: No space left on device\n", exit_code=2),
    )
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.judged, run.verify_exit_code) == ("failed", True, None)
    assert run.error is not None
    assert "counts as a failed run" in run.error
    assert "No space left on device" in run.error
    backend = environment.fakes[0].sandbox.backend
    assert backend.calls[-1].cmd == "true"  # the verifier itself was never started


@pytest.mark.parametrize(
    "probe", [fake_result(exit_code=126), SandboxError("docker exec failed")], ids=["exit", "raise"]
)
async def test_install_failure_in_a_broken_sandbox_is_an_infra_error(
    tmp_path: Path, probe: ExecResult | Exception
) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(
        *finishing_scripts(), install=fake_result(stderr="cannot fork\n", exit_code=1), probe=probe
    )
    run = await runner_for(tmp_path, environment).run_one(task)
    assert (run.status, run.judged) == ("infra_error", False)


async def test_turn_that_hits_the_step_limit_is_still_verified(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks", meta="max_steps = 1\n"))
    for verify, status in ((None, "passed"), (FAILING, "failed")):
        environment = ScriptedEnvironment(*finishing_scripts(), verify=verify)
        run = await runner_for(tmp_path, environment).run_one(task)
        assert (run.status, run.end_reason, run.exit_status) == (status, "step_limit", 3)
        assert run.error  # the engine's explanation of the limit


async def test_provider_going_away_is_an_infra_error_not_a_failure(tmp_path: Path) -> None:
    # Regression: the model server dies after the first step. The verifier says no
    # (the work is half done), but that is not the agent's failure.
    task = load_task(write_task(tmp_path / "tasks"))
    scripts = (finishing_scripts()[0], (Fail(ProviderUnavailable("connection refused")),))
    environment = ScriptedEnvironment(*scripts, verify=FAILING)
    config = make_config(tmp_path, provider={"max_retries": 0})
    run = await EvalRunner(config, environment, work_dir=tmp_path / "work").run_one(task)
    assert run.end_reason == "provider_unavailable"
    assert (run.status, run.judged, run.passed) == ("infra_error", False, False)
    assert run.verify_exit_code == 3  # the verifier did run and is on record
    assert run.tool_calls == 1


async def test_engine_error_is_an_infra_error_unless_the_verifier_passes(tmp_path: Path) -> None:
    task = load_task(write_task(tmp_path / "tasks"))
    # The scripted model has nothing to say: the engine ends the turn with `error`.
    broken = await runner_for(tmp_path, ScriptedEnvironment(verify=FAILING)).run_one(task)
    assert (broken.status, broken.end_reason, broken.exit_status) == ("infra_error", "error", 1)
    assert broken.error
    # If the work is verifiably done all the same, it is a pass.
    done = await runner_for(tmp_path, ScriptedEnvironment()).run_one(task)
    assert (done.status, done.end_reason) == ("passed", "error")


def test_exit_status_for_no_result() -> None:
    assert exit_status_for(None) == 130


# --- one broken run does not end the evaluation ---------------------------------------


class BrokenOnce(ScriptedEnvironment):
    """Raises something unexpected for the tasks named in ``broken``."""

    def __init__(self, broken: set[str], error: Exception) -> None:
        super().__init__(*finishing_scripts())
        self._broken = broken
        self._error = error

    def session(self, task: EvalTask, workspace: Path, config: AtroxConfig) -> Session:
        if task.key in self._broken:
            self.workspaces.append(workspace)
            raise self._error
        return super().session(task, workspace, config)


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("a bug in the harness"),
        ExceptionGroup("several things", [ValueError("one"), KeyError("two")]),
    ],
    ids=["exception", "exception-group"],
)
async def test_unexpected_exception_in_one_run_is_recorded_and_the_rest_runs(
    tmp_path: Path, error: Exception
) -> None:
    root = tmp_path / "tasks"
    tasks = [load_task(write_task(root, f"demo/t{n}")) for n in range(1, 5)]
    environment = BrokenOnce({"demo/t2"}, error)
    seen: list[RunRecord] = []
    records = await runner_for(tmp_path, environment).run(tasks, on_record=seen.append)
    assert [(r.task, r.status) for r in records] == [
        ("demo/t1", "passed"),
        ("demo/t2", "infra_error"),
        ("demo/t3", "passed"),
        ("demo/t4", "passed"),
    ]
    assert list(records) == seen
    broken = records[1]
    assert broken.error is not None
    assert type(error).__name__ in broken.error
    assert not broken.judged
    assert leftovers(tmp_path) == []  # the broken run's workspace was removed too
    assert len(environment.disposed) == 4


async def test_failing_callback_is_raised_as_itself_not_as_a_group(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    tasks = [load_task(write_task(root, f"demo/t{n}")) for n in range(1, 4)]
    environment = ScriptedEnvironment(*finishing_scripts())
    seen: list[str] = []

    def disk_full(record: RunRecord) -> None:
        seen.append(record.task)
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError, match="No space left on device") as caught:
        await runner_for(tmp_path, environment).run(tasks, on_record=disk_full)
    assert type(caught.value) is OSError  # not wrapped in an exception group
    assert seen == ["demo/t1"]
    assert leftovers(tmp_path) == []


async def test_cancelling_a_run_while_its_workspace_is_made_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Issue #67: the workspace is made in a worker thread. Cancelling the run there
    # (a sibling run's callback failed) used to return at once while the thread
    # went on and created the directory, which nobody removed.
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    prepare = EvalRunner._prepare

    def slow_prepare(runner: EvalRunner, task: EvalTask) -> Path:
        entered.set()
        release.wait(10)
        try:
            return prepare(runner, task)
        finally:
            finished.set()

    monkeypatch.setattr(EvalRunner, "_prepare", slow_prepare)
    task = load_task(write_task(tmp_path / "tasks", "demo/t1"))
    run = asyncio.create_task(runner_for(tmp_path, ScriptedEnvironment()).run_one(task))
    assert await asyncio.to_thread(entered.wait, 10)
    run.cancel()
    await asyncio.sleep(0)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await run
    assert await asyncio.to_thread(finished.wait, 10)
    assert leftovers(tmp_path) == []


async def test_a_second_cancellation_stops_waiting_and_reports_the_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first Ctrl+C waits for the workspace removal; a second one must not.
    entered, release = threading.Event(), threading.Event()
    remove = runner_module._remove_tree

    def stuck_remove(path: Path) -> bool:
        entered.set()
        release.wait(10)
        return remove(path)

    monkeypatch.setattr(runner_module, "_remove_tree", stuck_remove)
    left: list[Path] = []
    runner = EvalRunner(
        make_config(tmp_path),
        ScriptedEnvironment(*finishing_scripts()),
        work_dir=tmp_path / "work",
        on_leftover=left.append,
    )
    task = load_task(write_task(tmp_path / "tasks", "demo/t1"))
    run = asyncio.create_task(runner.run_one(task))
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        run.cancel()
        for _ in range(20):
            await asyncio.sleep(0)
        assert not run.done()  # the first cancellation waits for the thread
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(asyncio.shield(run), 5)
        assert left == leftovers(tmp_path)
        assert len(left) == 1
    finally:
        release.set()


async def test_evaluation_stops_after_consecutive_infra_errors(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    tasks = [load_task(write_task(root, f"demo/t{n}")) for n in range(1, 8)]
    # t1 works, t2 breaks, t3 works (the count starts again), t4..t7 break.
    environment = BrokenOnce({f"demo/t{n}" for n in (2, 4, 5, 6, 7)}, SandboxError("docker gone"))
    starts: list[RunStart] = []
    records = await runner_for(tmp_path, environment).run(tasks, on_start=starts.append)
    assert [r.status for r in records] == [
        "passed",
        "infra_error",
        "passed",
        "infra_error",
        "infra_error",
        "infra_error",
    ]
    assert [start.task.key for start in starts][-1] == "demo/t6"  # t7 was never started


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


async def test_turn_that_overruns_its_time_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atrox.evals.runner.TIMEOUT_GRACE_S", 0.0)
    task = load_task(write_task(tmp_path / "tasks", meta="timeout_s = 0.2\n"))
    environment = ScriptedEnvironment((Delay(3600),), verify=FAILING)
    run = await runner_for(tmp_path, environment).run_one(task)
    # The engine's own time limit and the runner's backstop are both at 0.2 s here;
    # whichever fires, the turn is over, the verifier still ran and nothing is left.
    assert run.end_reason in {"time_limit", "eval_timeout", "interrupted"}
    assert run.exit_status in {3, 130}
    assert run.status == "failed"  # running out of time is the agent's failure
    assert run.error
    assert leftovers(tmp_path) == []


# --- workspaces -----------------------------------------------------------------------


async def test_workspace_that_cannot_be_created_is_an_infra_error(tmp_path: Path) -> None:
    blocker = tmp_path / "work"
    blocker.write_text("a file where the work directory should be", encoding="utf-8")
    task = load_task(write_task(tmp_path / "tasks", replay=hello_replay()))
    run = await EvalRunner(make_config(tmp_path), ReplayEnvironment(), work_dir=blocker).run_one(
        task
    )
    assert (run.status, run.end_reason) == ("infra_error", "error")
    assert run.error is not None


async def test_read_only_files_left_by_the_agent_are_removed(tmp_path: Path) -> None:
    # Regression: `chmod -R a-w` in the workspace left the directory behind on Windows.
    task = load_task(write_task(tmp_path / "tasks", fixture={"keep/data.txt": "x"}))
    environment = ScriptedEnvironment(*finishing_scripts())

    def lock(workspace: Path) -> None:
        locked = workspace / "locked"
        locked.mkdir()
        for path in (locked / "a.txt", workspace / "keep" / "data.txt"):
            path.write_text("read-only", encoding="utf-8")
            path.chmod(stat.S_IREAD)
        if os.name != "nt":
            locked.chmod(stat.S_IREAD | stat.S_IEXEC)

    environment.before_session = lock
    run = await runner_for(tmp_path, environment).run_one(task)
    assert run.status == "passed"
    assert run.leftover_workspace is None
    assert leftovers(tmp_path) == []


async def test_workspace_that_cannot_be_removed_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("atrox.evals.runner._remove_tree", lambda path: False)
    monkeypatch.setattr("atrox.evals.runner._REMOVE_RETRY_S", 0.0)
    task = load_task(write_task(tmp_path / "tasks"))
    environment = ScriptedEnvironment(*finishing_scripts())
    run = await runner_for(tmp_path, environment).run_one(task)
    assert run.status == "passed"  # the verdict stands
    assert run.leftover_workspace == str(environment.workspaces[0])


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


def test_sessions_see_an_empty_home_directory_inside_the_eval_home(tmp_path: Path) -> None:
    from atrox.evals.environments import isolated_env  # noqa: PLC0415

    config = make_config(tmp_path)
    env = isolated_env({"PATH": "/bin", "USERPROFILE": "C:/me", "HOME": "/home/me"}, config)
    user = config.paths.home / "user"
    assert env == {"PATH": "/bin", "USERPROFILE": str(user), "HOME": str(user)}
    assert user.is_dir()
    assert list(user.iterdir()) == []
