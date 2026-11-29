"""HostBackend, exercised with the Python interpreter as the command.

No Docker, network or model involved: these start short-lived local processes only.
Commands are argument vectors so the tests do not depend on the host's shell.
"""

import asyncio
import os
import shutil
import sys
from pathlib import Path

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import (
    ExecBackend,
    ExecResult,
    HostBackend,
    HostOptions,
    JobId,
    JobNotFound,
    JobState,
    OutputChunk,
    SandboxFileNotFound,
)
from atrox.sandbox.fake import ScriptedProcessRunner
from atrox.sandbox.process import ProcessResult

_SLOW_JOB = """
import sys, time
for index in range(40):
    print("line", index, flush=True)
    time.sleep(0.05)
sys.exit(3)
"""

# A child that starts a grandchild and then idles. The grandchild appends to a
# "heartbeat" file until it is killed, so a test can tell whether the tree is dead.
_TREE = """
import os, subprocess, sys, time
beat = sys.argv[1]
grandchild = (
    "import sys, time\\n"
    "while True:\\n"
    "    open(sys.argv[1], 'a').write('x')\\n"
    "    time.sleep(0.05)\\n"
)
subprocess.Popen([sys.executable, "-c", grandchild, beat])
while not os.path.exists(beat):
    time.sleep(0.02)
print("started", flush=True)
time.sleep(120)
"""


def _size(path: Path) -> int:
    return path.stat().st_size


async def _assert_tree_is_dead(beat: Path) -> None:
    before = _size(beat)
    await asyncio.sleep(0.6)
    assert _size(beat) == before, "the grandchild is still running"


def _py(code: str, *args: str) -> list[str]:
    return [sys.executable, "-c", code, *args]


def _same(left: str, right: Path) -> bool:
    return os.path.samefile(left, right)


@pytest.fixture
def backend(tmp_path: Path) -> HostBackend:
    return HostBackend(tmp_path)


# --- opt-in ------------------------------------------------------------------------------


def test_host_backend_must_be_selected_explicitly(tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match="without isolation"):
        HostBackend.from_config(SandboxConfig(workspace=tmp_path))

    backend = HostBackend.from_config(SandboxConfig(backend="host", workspace=tmp_path))
    typed: ExecBackend = backend
    assert str(typed.workspace_root) == "/workspace"
    assert backend.host_workspace == tmp_path.resolve()


async def test_from_config_takes_timeout_and_output_cap_from_config(tmp_path: Path) -> None:
    runner = ScriptedProcessRunner()
    config = SandboxConfig(
        backend="host", workspace=tmp_path, default_timeout_s=7, max_output_bytes=99
    )
    backend = HostBackend.from_config(config, runner=runner)

    await backend.run(["x"])

    assert runner.calls[0].timeout_s == 7


def test_host_backend_defaults_to_the_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    backend = HostBackend.from_config(SandboxConfig(backend="host"))
    assert backend.host_workspace == tmp_path.resolve()


def test_workspace_must_exist(tmp_path: Path) -> None:
    with pytest.raises(SandboxError, match="does not exist"):
        HostBackend(tmp_path / "missing")


async def test_health(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    workspace.mkdir()
    backend = HostBackend(workspace)
    report = await backend.health()
    assert (report.ok, report.backend) == (True, "host")
    assert "no isolation" in report.detail
    workspace.rmdir()
    assert not (await backend.health()).ok


# --- commands ----------------------------------------------------------------------------


async def test_run_maps_workspace_paths_and_passes_env_and_stdin(
    backend: HostBackend, tmp_path: Path
) -> None:
    (tmp_path / "sub").mkdir()
    code = "import os, sys; print(os.getcwd()); print(os.environ['MARK'], sys.stdin.read())"

    for cwd in ("sub", "/workspace/sub", "./sub/"):
        result = await backend.run(_py(code), cwd=cwd, env={"MARK": "m"}, stdin=b"in")
        lines = result.stdout_text.splitlines()
        assert _same(lines[0], tmp_path / "sub"), cwd
        assert lines[1] == "m in"
        assert result.ok

    root = await backend.run(_py("import os; print(os.getcwd())"))
    assert _same(root.stdout_text.strip(), tmp_path)


async def test_run_reports_exit_code_and_stderr(backend: HostBackend) -> None:
    result = await backend.run(_py("import sys; print('bad', file=sys.stderr); sys.exit(5)"))
    assert (result.exit_code, result.stderr_text.strip(), result.timed_out) == (5, "bad", False)


async def test_run_with_a_command_string_uses_the_configured_shell(tmp_path: Path) -> None:
    runner = ScriptedProcessRunner()
    backend = HostBackend(tmp_path, runner=runner, options=HostOptions(shell=("myshell", "-c")))

    await backend.run("echo hi | wc", timeout_s=9)

    call = runner.calls[0]
    assert call.argv == ("myshell", "-c", "echo hi | wc")
    assert call.timeout_s == 9
    assert call.cwd is not None
    assert _same(call.cwd, tmp_path)
    assert call.env is not None
    assert call.env.get("PATH") == os.environ.get("PATH")


def test_default_shell_is_bash_with_pipefail_where_there_is_a_bash() -> None:
    shell = HostOptions().shell
    if sys.platform == "win32":
        assert shell[0] == "powershell.exe"
    elif shutil.which("bash") is None:
        assert shell == ("/bin/sh", "-c")
    else:
        assert Path(shell[0]).name == "bash"
        assert shell[1:] == ("-o", "pipefail", "-c")


async def test_timeout_kills_the_process_tree(backend: HostBackend, tmp_path: Path) -> None:
    beat = tmp_path / "beat"

    result = await backend.run(_py(_TREE, str(beat)), timeout_s=4.0)

    assert (result.timed_out, result.exit_code) == (True, 124)
    assert result.stdout_text.strip() == "started"
    await _assert_tree_is_dead(beat)


async def test_stream_and_early_close(backend: HostBackend, tmp_path: Path) -> None:
    events = [event async for event in backend.stream(_py("print('a'); print('b')"))]
    assert isinstance(events[-1], ExecResult)
    assert events[-1].stdout_text.split() == ["a", "b"]
    assert all(isinstance(event, OutputChunk) for event in events[:-1])

    beat = tmp_path / "beat"
    stream = backend.stream(_py(_TREE, str(beat)), timeout_s=60)
    first = await anext(stream)
    assert isinstance(first, OutputChunk)
    await stream.aclose()
    await _assert_tree_is_dead(beat)


async def test_bad_arguments(backend: HostBackend) -> None:
    bad_calls = [
        backend.run(""),
        backend.run("x", cwd="../.."),
        backend.run("x", cwd="/etc"),
        backend.run("x", cwd="missing-dir"),
        backend.run("x", env={"A B": "c"}),
        backend.run("x", timeout_s=-1),
        backend.start_job("x", cwd="missing-dir"),
        backend.job_output(JobId("job-1"), -1),
        backend.put_file("../escape.txt", b""),
        backend.put_file("/workspace", b""),
        backend.get_file("/etc/hosts"),
    ]
    for call in bad_calls:
        with pytest.raises(SandboxError):
            await call


# --- files -------------------------------------------------------------------------------


async def test_files_round_trip(backend: HostBackend, tmp_path: Path) -> None:
    payload = bytes(range(256)) * 10
    await backend.put_file("deep/dir/blob.bin", payload)
    await backend.put_file("deep/dir/blob.bin", payload + b"!")

    assert (tmp_path / "deep" / "dir" / "blob.bin").read_bytes() == payload + b"!"
    assert await backend.get_file("/workspace/deep/dir/blob.bin") == payload + b"!"
    assert sorted(path.name for path in (tmp_path / "deep" / "dir").iterdir()) == ["blob.bin"]
    with pytest.raises(SandboxFileNotFound):
        await backend.get_file("deep/dir/none.bin")
    with pytest.raises(SandboxFileNotFound):
        await backend.get_file("deep/dir")


async def test_get_file_respects_the_transfer_limit(tmp_path: Path) -> None:
    backend = HostBackend(tmp_path, options=HostOptions(max_file_bytes=4))
    (tmp_path / "small").write_bytes(b"1234")
    (tmp_path / "big").write_bytes(b"12345")

    assert await backend.get_file("small") == b"1234"
    with pytest.raises(SandboxError, match="larger than"):
        await backend.get_file("big")


@pytest.mark.skipif(sys.platform == "win32", reason="creating symlinks needs privileges")
async def test_symlink_out_of_the_workspace_is_refused(tmp_path: Path) -> None:
    workspace, outside = tmp_path / "ws", tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    (outside / "secret").write_text("s", encoding="utf-8")
    (workspace / "link").symlink_to(outside, target_is_directory=True)
    backend = HostBackend(workspace)

    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.get_file("link/secret")
    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.put_file("link/new", b"x")
    with pytest.raises(SandboxError, match="outside the workspace"):
        await backend.run(_py("pass"), cwd="link")


# --- jobs --------------------------------------------------------------------------------


async def test_job_runs_detached_and_is_found_by_a_new_backend(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    first = HostBackend(tmp_path)
    code = "import os; print(os.environ['TAG'], os.path.basename(os.getcwd()))\n" + _SLOW_JOB
    job = await first.start_job(_py(code), cwd="sub", env={"TAG": "t"})

    started = await first.job_status(job)
    assert started.state is JobState.RUNNING
    assert started.pid is not None
    job_dir = tmp_path / ".agent" / "jobs" / job
    assert "line" in (job_dir / "command").read_text(encoding="utf-8")
    del first

    second = HostBackend(tmp_path)
    assert [status.job_id for status in await second.list_jobs()] == [job]
    assert (await second.wait_job(job, 0.1)).state is JobState.RUNNING
    final = await second.wait_job(job, 60)

    assert (final.state, final.exit_code) == (JobState.EXITED, 3)
    output = await second.job_output(job)
    lines = output.text.splitlines()
    assert lines[0] == "t sub"
    assert lines[-1] == "line 39"
    assert output.next_offset == final.output_bytes
    page = await second.job_output(job, 2, max_bytes=3)
    assert (page.data, page.offset, page.next_offset) == (b"sub", 2, 5)
    assert (await second.job_output(job, output.next_offset)).data == b""
    assert (await second.kill_job(job)).state is JobState.EXITED  # already ended: unchanged


async def test_kill_job_kills_the_process_tree(backend: HostBackend, tmp_path: Path) -> None:
    beat = tmp_path / "beat"
    job = await backend.start_job(_py(_TREE, str(beat)))
    for _ in range(600):
        if (await backend.job_output(job)).data:
            break
        await asyncio.sleep(0.05)
    else:
        pytest.fail("the job never started")

    killed = await backend.kill_job(job)

    assert (killed.state, killed.exit_code) == (JobState.KILLED, 137)
    assert (await backend.kill_job(job)).state is JobState.KILLED
    await _assert_tree_is_dead(beat)


async def test_job_whose_program_cannot_start_exits_with_127(backend: HostBackend) -> None:
    job = await backend.start_job(["atrox-no-such-program-xyz"])
    final = await backend.wait_job(job, 30)
    assert (final.state, final.exit_code) == (JobState.EXITED, 127)
    assert "cannot start job" in (await backend.job_output(job)).text


async def test_job_without_a_live_supervisor_is_lost(backend: HostBackend, tmp_path: Path) -> None:
    job_dir = tmp_path / ".agent" / "jobs" / "job-stale"
    job_dir.mkdir(parents=True)
    (job_dir / "output").write_bytes(b"partial")
    (job_dir / "pid").write_text(str(os.getpid()), encoding="ascii")  # a live, unrelated pid
    (job_dir / "lock").touch()
    (tmp_path / ".agent" / "jobs" / "not-a-job").mkdir()

    status = await backend.job_status(JobId("job-stale"))
    assert (status.state, status.exit_code, status.output_bytes) == (JobState.LOST, None, 7)
    assert [entry.job_id for entry in await backend.list_jobs()] == ["job-stale"]

    # Killing a lost job must not signal the recycled pid (this process); it only
    # records the outcome.
    killed = await backend.kill_job(JobId("job-stale"))
    assert (killed.state, killed.exit_code) == (JobState.KILLED, 137)


async def test_unknown_jobs(backend: HostBackend) -> None:
    assert await backend.list_jobs() == ()
    for call in (
        backend.job_status(JobId("job-none")),
        backend.job_output(JobId("job-none")),
        backend.kill_job(JobId("job-none")),
        backend.wait_job(JobId("job-none"), 1),
    ):
        with pytest.raises(JobNotFound):
            await call
    with pytest.raises(SandboxError, match="invalid job id"):
        await backend.job_status(JobId("../x"))


async def test_start_job_reports_a_supervisor_that_does_not_start(tmp_path: Path) -> None:
    runner = ScriptedProcessRunner()
    backend = HostBackend(tmp_path, runner=runner, new_id=lambda: "ID1")
    runner.queue(ProcessResult(exit_code=1, stderr=b"boom"))
    with pytest.raises(SandboxError, match="boom"):
        await backend.start_job("x")
    with pytest.raises(SandboxError, match="cannot create job directory"):
        await backend.start_job("x")  # same id again: the directory exists
    assert runner.calls[0].argv[:3] == (sys.executable, "-I", "-c")
