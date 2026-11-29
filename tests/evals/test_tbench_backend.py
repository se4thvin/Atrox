"""``TaskContainerBackend``: the ExecBackend on a Terminal-Bench task container, over a fake."""

import base64
from pathlib import Path, PurePosixPath
from typing import Any

import pytest
from tbench_fakes import Call, FakeContainer, Out

from atrox.core import SandboxError
from atrox.core.clock import FakeClock
from atrox.evals.tbench import ContainerFacts, SpillMirror, TaskContainerBackend, probe_container
from atrox.evals.tbench.backend import EXEC_MARKER, JOB_MARKER
from atrox.sandbox import (
    TIMEOUT_EXIT_CODE,
    ExecBackend,
    ExecResult,
    JobId,
    JobNotFound,
    JobState,
    SandboxFileNotFound,
)

FACTS = ContainerFacts(workdir=PurePosixPath("/app"), has_timeout=True, has_setsid=True)


def backend(container: FakeContainer, **options: Any) -> TaskContainerBackend:
    return TaskContainerBackend(container, FACTS, **options)


async def test_probe_finds_the_workdir_and_the_tools() -> None:
    facts = await probe_container(FakeContainer(probe="atrox-probe:/srv/task/\nhas-timeout\n"))
    assert facts == ContainerFacts(PurePosixPath("/srv/task"), has_timeout=True, has_setsid=False)


@pytest.mark.parametrize(
    "container",
    [
        FakeContainer(probe="no marker\n"),
        FakeContainer(probe="atrox-probe:relative\n"),
        FakeContainer(fail_with=RuntimeError("container is gone")),
    ],
)
async def test_a_failed_probe_is_a_sandbox_error(container: FakeContainer) -> None:
    with pytest.raises(SandboxError):
        await probe_container(container)


async def test_the_backend_is_an_exec_backend_rooted_at_the_workdir() -> None:
    sandbox: ExecBackend = backend(FakeContainer())
    assert sandbox.workspace_root == PurePosixPath("/app")
    assert (await sandbox.health()).ok


async def test_run_wraps_the_command_in_timeout_inside_the_container() -> None:
    def answer(call: Call) -> Out | None:
        return Out(stdout="hi\n") if "echo hi" in call.command else None

    container = FakeContainer(handler=answer)
    result = await backend(container).run("echo hi", cwd="src", env={"A": "1"}, timeout_s=10)
    assert result == ExecResult(0, b"hi\n", b"", duration_s=result.duration_s)
    call = container.calls[-1]
    assert call.command == "timeout -k 5 10 bash -c 'echo hi'"
    assert (call.cwd, call.timeout_sec) == ("/app/src", 40)
    assert call.env is not None
    assert call.env["A"] == "1"
    assert len(call.env[EXEC_MARKER]) == 16  # finds the command again after a timeout


async def test_run_without_gnu_timeout_relies_on_harbors_timeout() -> None:
    container = FakeContainer()
    facts = ContainerFacts(PurePosixPath("/app"), has_timeout=False, has_setsid=False)
    await TaskContainerBackend(container, facts).run(["ls", "-l", "a b"], timeout_s=5)
    assert container.calls[-1].command == "ls -l 'a b'"


async def test_stdin_goes_through_a_temporary_file_that_is_removed() -> None:
    container = FakeContainer()
    await backend(container).run("cat", stdin=b"data")
    stdin_file = container.uploads[0]
    assert stdin_file.startswith("/tmp/atrox-stdin-")
    assert f"< {stdin_file}" in container.calls[-2].command
    assert container.calls[-1].command == f"rm -f {stdin_file}"
    assert stdin_file not in container.files


async def test_a_timeout_is_a_value() -> None:
    clock = FakeClock()

    def slow(call: Call) -> Out | None:
        clock.advance(11)
        return Out(return_code=TIMEOUT_EXIT_CODE)

    result = await backend(FakeContainer(handler=slow), clock=clock).run("sleep 60", timeout_s=10)
    assert (result.exit_code, result.timed_out) == (TIMEOUT_EXIT_CODE, True)


async def test_harbors_own_timeout_is_told_by_the_elapsed_time_and_kills_by_marker() -> None:
    clock = FakeClock()

    class Stuck(FakeContainer):
        async def exec(
            self,
            command: str,
            cwd: str | None = None,
            env: dict[str, str] | None = None,
            timeout_sec: int | None = None,
        ) -> Out:
            if command == "sleep 60":
                self.calls.append(Call(command, cwd, env, timeout_sec))
                clock.advance(40)
                raise RuntimeError("anything at all")  # no text is matched
            return await super().exec(command, cwd, env, timeout_sec)

    container = Stuck()
    facts = ContainerFacts(PurePosixPath("/app"), has_timeout=False, has_setsid=False)
    result = await TaskContainerBackend(container, facts, clock=clock).run("sleep 60", timeout_s=10)
    assert (result.exit_code, result.timed_out) == (TIMEOUT_EXIT_CODE, True)
    marker = container.calls[0].env
    assert marker is not None
    kill = container.calls[-1].command
    assert f"grep -qx -- {EXEC_MARKER}={marker[EXEC_MARKER]}" in kill
    assert "/proc/[0-9]*" in kill


async def test_an_early_failure_is_not_a_timeout() -> None:
    container = FakeContainer(fail_with=RuntimeError("Command timed out after 40 seconds"))
    with pytest.raises(SandboxError, match="did not run the command"):
        await backend(container).run("sleep 60", timeout_s=10)


async def test_a_container_that_fails_is_a_sandbox_error() -> None:
    with pytest.raises(SandboxError, match="did not run the command"):
        await backend(FakeContainer(fail_with=RuntimeError("no such container"))).run("true")


async def test_output_is_capped() -> None:
    container = FakeContainer(handler=lambda call: Out(stdout="x" * 100))
    result = await backend(container, max_output_bytes=10).run("yes")
    assert (result.stdout, result.truncated) == (b"x" * 10, True)


@pytest.mark.parametrize("path", ["../etc/passwd", "/etc/passwd", "a\x00b"])
async def test_paths_must_stay_in_the_workspace(path: str) -> None:
    with pytest.raises(SandboxError):
        await backend(FakeContainer()).get_file(path)


@pytest.mark.parametrize(
    ("bad", "match"),
    [({"cmd": ""}, "empty"), ({"cmd": "x", "env": {"1A": "x"}}, "variable"),
     ({"cmd": "x", "env": {"ATROX_JOB_ID": "x"}}, "reserved"),
     ({"cmd": "x", "timeout_s": 0}, "timeout")],
)  # fmt: skip
async def test_bad_arguments_are_refused(bad: dict[str, Any], match: str) -> None:
    with pytest.raises(SandboxError, match=match):
        await backend(FakeContainer()).run(**bad)


async def test_files_go_in_atomically_and_come_back_out() -> None:
    container = FakeContainer()
    sandbox = backend(container)
    await sandbox.put_file("sub/a.bin", b"\x00\xffdata")
    assert container.files == {"/app/sub/a.bin": b"\x00\xffdata"}
    assert container.uploads[0].startswith("/app/sub/a.bin.atrox-")
    assert "mkdir -p /app/sub" in container.commands()
    assert await sandbox.get_file("/app/sub/a.bin") == b"\x00\xffdata"
    with pytest.raises(SandboxFileNotFound):
        await sandbox.get_file("missing.txt")


async def test_files_larger_than_the_limit_are_refused() -> None:
    container = FakeContainer(files={"/app/big": b"x" * 20})
    with pytest.raises(SandboxError, match="larger"):
        await backend(container, max_file_bytes=10).get_file("big")


async def test_stream_yields_the_output_then_the_result() -> None:
    container = FakeContainer(handler=lambda call: Out(stdout="out", stderr="err"))
    events = [event async for event in backend(container).stream("x")]
    assert [type(event).__name__ for event in events] == [
        "OutputChunk",
        "OutputChunk",
        "ExecResult",
    ]


async def test_jobs_start_detached_and_report_their_state() -> None:
    def answer(call: Call) -> Out | None:
        if call.command.startswith("cd /tmp/atrox-jobs"):
            return Out(stdout="job-1 exited 3 41 12\njob-2 running - 42 0\nnoise\n")
        if "tail -c +3" in call.command:
            return Out(stdout=base64.b64encode(b"llo").decode() + "\n")
        return None

    container = FakeContainer(handler=answer)
    sandbox = backend(container)
    job = await sandbox.start_job("python server.py", cwd="srv")
    launch = container.calls[-1]
    assert launch.cwd == "/app/srv"
    assert f"mkdir -p /tmp/atrox-jobs/{job}" in launch.command
    assert "setsid nohup bash -c" in launch.command
    assert launch.env == {JOB_MARKER: job}
    assert f"echo $! > /tmp/atrox-jobs/{job}/pid" in launch.command
    jobs = await sandbox.list_jobs()
    assert [(s.job_id, s.state, s.exit_code, s.pid) for s in jobs] == [
        ("job-1", JobState.EXITED, 3, 41),
        ("job-2", JobState.RUNNING, None, 42),
    ]
    output = await sandbox.job_output(JobId("job-1"), 2, max_bytes=3)
    assert (output.data, output.next_offset) == (b"llo", 5)
    assert (await sandbox.wait_job(JobId("job-1"), 5)).done


async def test_unknown_jobs_are_not_found() -> None:
    container = FakeContainer(
        handler=lambda call: Out(return_code=44) if "exit 44" in call.command else None
    )
    sandbox = backend(container)
    with pytest.raises(JobNotFound):
        await sandbox.job_status(JobId("job-x"))
    with pytest.raises(JobNotFound):
        await sandbox.job_output(JobId("job-x"))
    with pytest.raises(JobNotFound):
        await sandbox.kill_job(JobId("job-x"))
    with pytest.raises(SandboxError, match="invalid job id"):
        await sandbox.job_status(JobId("../x"))


async def test_kill_marks_the_job_and_kills_its_group() -> None:
    def answer(call: Call) -> Out | None:
        if call.command.startswith("cd /tmp/atrox-jobs"):
            return Out(stdout="job-1 killed - 41 0\n")
        return None

    container = FakeContainer(handler=answer)
    status = await backend(container).kill_job(JobId("job-1"))
    assert status.state is JobState.KILLED
    kill = container.calls[-2].command
    assert 'kill -TERM -- "-$pid"' in kill
    # Without setsid there is no group of its own: the marker finds the processes.
    assert f"grep -qx -- {JOB_MARKER}=job-1 && kill -TERM" in kill
    assert f"grep -qx -- {JOB_MARKER}=job-1 && kill -KILL" in kill


async def test_spilled_output_is_copied_in_only_when_named_and_removed_again(
    tmp_path: Path,
) -> None:
    container = FakeContainer()
    mirror = SpillMirror(tmp_path, PurePosixPath("/app"))
    sandbox = backend(container, spill=mirror)
    shown = mirror.write("out-1", b"long output")
    other = mirror.write("out-2", b"other output")
    assert shown == "/app/.agent/logs/out/out-1.log"
    assert (tmp_path / ".agent" / "logs" / "out" / "out-1.log").read_bytes() == b"long output"
    await sandbox.run("git status")
    assert container.files == {}  # nothing of the harness in the task's files
    assert await sandbox.get_file(shown) == b"long output"
    assert container.files == {shown: b"long output"}
    await sandbox.run("ls .agent/logs/out")  # the directory: every file
    assert other in container.files
    await mirror.remove(container)
    assert container.files == {}
    assert "rmdir /app/.agent/logs/out /app/.agent/logs /app/.agent" in container.calls[-1].command
