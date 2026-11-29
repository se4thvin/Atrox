import asyncio
import math

import pytest

from atrox.core import FakeClock, SandboxError
from atrox.core.testing import assert_transition_table
from atrox.sandbox import (
    CONTAINER_TRANSITIONS,
    ContainerState,
    ExecBackend,
    ExecResult,
    JobId,
    JobNotFound,
    JobOutput,
    JobState,
    JobStatus,
    OutputChunk,
    SandboxFileNotFound,
    new_container_machine,
)
from atrox.sandbox._common import (
    ChunkSink,
    check_command,
    check_env,
    check_job_id,
    check_timeout,
    stream_events,
    wait_for_job,
    workspace_path,
)
from atrox.sandbox.fake import FakeBackend, FakeCall, fake_result

# --- value types ---------------------------------------------------------------------


def test_exec_result_decodes_text_and_reports_ok() -> None:
    result = ExecResult(exit_code=0, stdout="héllo".encode(), stderr=b"\xff bad")
    assert result.stdout_text == "héllo"
    assert result.stderr_text == "� bad"
    assert result.ok
    assert not ExecResult(exit_code=1).ok
    assert not ExecResult(exit_code=0, timed_out=True).ok


def test_job_status_done_and_output_text() -> None:
    job = JobId("job-1")
    assert not JobStatus(job, JobState.RUNNING).done
    for state in (JobState.EXITED, JobState.KILLED, JobState.LOST):
        assert JobStatus(job, state).done
    assert JobOutput(b"a\xffb", 0, 3).text == "a�b"


def test_errors_are_sandbox_errors() -> None:
    assert issubclass(JobNotFound, SandboxError)
    assert issubclass(SandboxFileNotFound, SandboxError)


# --- container state machine -----------------------------------------------------------


def test_container_transitions() -> None:
    assert_transition_table(new_container_machine, CONTAINER_TRANSITIONS)


def test_container_machine_starts_absent() -> None:
    assert new_container_machine().state is ContainerState.ABSENT


# --- argument checks -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (None, "/workspace"),
        ("", "/workspace"),
        (".", "/workspace"),
        ("src/app.py", "/workspace/src/app.py"),
        ("/workspace/a/../b", "/workspace/b"),
        ("a//b/./c/", "/workspace/a/b/c"),
        ("/workspace", "/workspace"),
    ],
)
def test_workspace_path_normalises(given: str | None, expected: str) -> None:
    assert str(workspace_path(given)) == expected


@pytest.mark.parametrize(
    "given",
    ["..", "../x", "a/../../x", "/etc/passwd", "/workspace/../etc", "/workspace2/x", "a\x00b"],
)
def test_workspace_path_refuses_escapes(given: str) -> None:
    with pytest.raises(SandboxError):
        workspace_path(given)


@pytest.mark.parametrize("job_id", ["job-01ABC", "a", "A_b-9", "x" * 64])
def test_valid_job_ids(job_id: str) -> None:
    assert check_job_id(job_id) == job_id


@pytest.mark.parametrize("job_id", ["", "../x", "a/b", "a b", "-rf", "x" * 65, "a;b", "a\n"])
def test_invalid_job_ids(job_id: str) -> None:
    with pytest.raises(SandboxError, match="invalid job id"):
        check_job_id(job_id)


def test_check_env() -> None:
    assert check_env(None) == {}
    assert check_env({"A_1": "x=y; $(z)"}) == {"A_1": "x=y; $(z)"}
    for bad in ({"A=B": "x"}, {"1A": "x"}, {"": "x"}, {"A B": "x"}, {"A": "x\x00"}):
        with pytest.raises(SandboxError):
            check_env(bad)


def test_check_timeout() -> None:
    assert check_timeout(None, 120.0) == 120.0
    assert check_timeout(5, 120.0) == 5.0
    for bad in (0, -1, math.inf, math.nan, 86_401):
        with pytest.raises(SandboxError, match="timeout"):
            check_timeout(bad, 120.0)


def test_check_command() -> None:
    check_command("echo hi")
    check_command(["echo", ""])
    for bad in ("", [], [""], "a\x00b", ["a", "b\x00"]):
        with pytest.raises(SandboxError):
            check_command(bad)


# --- wait_for_job ----------------------------------------------------------------------


async def test_wait_for_job_polls_with_backoff_until_done() -> None:
    clock = FakeClock()
    job = JobId("job-1")
    polls: list[float] = []

    async def status(job_id: JobId) -> JobStatus:
        polls.append(clock.monotonic())
        state = JobState.EXITED if clock.monotonic() >= 3 else JobState.RUNNING
        return JobStatus(job_id, state, exit_code=0 if state is JobState.EXITED else None)

    waiter = asyncio.ensure_future(wait_for_job(status, job, 60, clock))
    await clock.run_for(10)

    assert (await waiter).state is JobState.EXITED
    assert polls == [0.0, 0.2, 0.6, 1.4, 3.0]


async def test_wait_for_job_returns_running_status_at_the_timeout() -> None:
    clock = FakeClock()

    async def status(job_id: JobId) -> JobStatus:
        return JobStatus(job_id, JobState.RUNNING)

    waiter = asyncio.ensure_future(wait_for_job(status, JobId("job-1"), 1.0, clock))
    await clock.run_for(5)

    assert (await waiter).state is JobState.RUNNING
    assert clock.monotonic() == 5.0
    assert clock.pending_sleepers == 0


async def test_wait_for_job_with_zero_timeout_polls_once() -> None:
    calls = 0

    async def status(job_id: JobId) -> JobStatus:
        nonlocal calls
        calls += 1
        return JobStatus(job_id, JobState.RUNNING)

    assert not (await wait_for_job(status, JobId("j"), 0, FakeClock())).done
    assert calls == 1
    with pytest.raises(SandboxError):
        await wait_for_job(status, JobId("j"), -1, FakeClock())


# --- stream_events ---------------------------------------------------------------------


async def test_stream_events_yields_chunks_then_result() -> None:
    async def execute(sink: ChunkSink) -> ExecResult:
        await sink(OutputChunk("stdout", b"a"))
        await asyncio.sleep(0)
        await sink(OutputChunk("stderr", b"b"))
        return ExecResult(exit_code=2, stdout=b"a", stderr=b"b")

    events = [event async for event in stream_events(execute)]

    assert events == [
        OutputChunk("stdout", b"a"),
        OutputChunk("stderr", b"b"),
        ExecResult(exit_code=2, stdout=b"a", stderr=b"b"),
    ]


async def test_stream_events_applies_backpressure_and_loses_nothing() -> None:
    async def execute(sink: ChunkSink) -> ExecResult:
        for index in range(500):
            await sink(OutputChunk("stdout", bytes([index % 256])))
        return ExecResult(exit_code=0)

    events = [event async for event in stream_events(execute)]

    assert len(events) == 501
    assert [e.data[0] for e in events[:-1] if isinstance(e, OutputChunk)] == [
        index % 256 for index in range(500)
    ]


async def test_stream_events_propagates_backend_failure() -> None:
    async def execute(sink: ChunkSink) -> ExecResult:
        await sink(OutputChunk("stdout", b"a"))
        raise SandboxError("container gone")

    stream = stream_events(execute)
    assert await anext(stream) == OutputChunk("stdout", b"a")
    with pytest.raises(SandboxError, match="container gone"):
        await anext(stream)


async def test_closing_stream_events_early_cancels_the_execution() -> None:
    cancelled = asyncio.Event()

    async def execute(sink: ChunkSink) -> ExecResult:
        await sink(OutputChunk("stdout", b"a"))
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return ExecResult(exit_code=0)

    stream = stream_events(execute)
    assert await anext(stream) == OutputChunk("stdout", b"a")
    await stream.aclose()

    assert cancelled.is_set()


async def test_cancelling_the_consumer_cancels_the_execution() -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def execute(sink: ChunkSink) -> ExecResult:
        started.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return ExecResult(exit_code=0)

    async def consume() -> None:
        async for _ in stream_events(execute):
            pass

    consumer = asyncio.ensure_future(consume())
    await started.wait()
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    assert cancelled.is_set()


# --- FakeBackend -----------------------------------------------------------------------


def test_fake_backend_satisfies_the_protocol() -> None:
    backend: ExecBackend = FakeBackend()
    assert str(backend.workspace_root) == "/workspace"


async def test_fake_backend_scripted_results_in_lookup_order() -> None:
    backend = FakeBackend(handler=lambda call: fake_result(stdout=f"handled {call.cmd}"))
    backend.on("git status", fake_result(stdout="clean"))
    backend.on("ls -l", fake_result(stdout="files"))
    backend.queue(fake_result(exit_code=1, stderr="boom"), SandboxError("down"))

    assert (await backend.run("git status")).stdout_text == "clean"
    assert (await backend.run(["ls", "-l"])).stdout_text == "files"
    failed = await backend.run("make", cwd="sub", env={"A": "1"}, timeout_s=5, stdin=b"in")
    assert (failed.exit_code, failed.stderr_text) == (1, "boom")
    with pytest.raises(SandboxError, match="down"):
        await backend.run("anything")
    assert (await backend.run("other")).stdout_text == "handled other"
    assert (await FakeBackend().run("x")) == ExecResult(exit_code=0)

    assert backend.calls[2] == FakeCall("make", "/workspace/sub", {"A": "1"}, 5, b"in")
    assert backend.calls[1].cmd == ("ls", "-l")
    assert [call.cmd for call in backend.calls][-2:] == ["anything", "other"]


async def test_fake_backend_validates_like_a_real_one() -> None:
    backend = FakeBackend()
    with pytest.raises(SandboxError):
        await backend.run("")
    with pytest.raises(SandboxError):
        await backend.run("ls", cwd="../..")
    with pytest.raises(SandboxError):
        await backend.run("ls", env={"bad name": "x"})
    assert backend.calls == []


async def test_fake_backend_stream() -> None:
    backend = FakeBackend()
    backend.queue(fake_result(stdout="out", stderr="err", exit_code=3))

    events = [event async for event in backend.stream("cmd")]

    assert events[:2] == [OutputChunk("stdout", b"out"), OutputChunk("stderr", b"err")]
    assert isinstance(events[2], ExecResult)
    assert events[2].exit_code == 3


async def test_fake_backend_files() -> None:
    backend = FakeBackend()
    await backend.put_file("a/../b.txt", b"data")

    assert backend.files == {"/workspace/b.txt": b"data"}
    assert await backend.get_file("/workspace/b.txt") == b"data"
    with pytest.raises(SandboxFileNotFound):
        await backend.get_file("missing")
    with pytest.raises(SandboxError):
        await backend.put_file("/etc/passwd", b"x")


async def test_fake_backend_jobs() -> None:
    clock = FakeClock()
    backend = FakeBackend(clock=clock)
    first = await backend.start_job("make test", cwd="src")
    second = await backend.start_job(["sleep", "100"])
    third = await backend.start_job("gone")

    assert (first, second) == ("job-1", "job-2")
    assert backend.calls[0].background
    assert (await backend.job_status(first)).state is JobState.RUNNING

    backend.append_job_output(first, b"compiling\n")
    backend.append_job_output(first, b"done\n")
    waiter = asyncio.ensure_future(backend.wait_job(first, 60))
    await clock.run_for(1)
    assert not waiter.done()
    backend.finish_job(first, exit_code=2)
    await clock.run_for(5)
    finished = await waiter

    assert (finished.state, finished.exit_code, finished.output_bytes) == (JobState.EXITED, 2, 15)
    assert (await backend.job_output(first, 10)).text == "done\n"
    page = await backend.job_output(first, 0, max_bytes=4)
    assert (page.data, page.next_offset) == (b"comp", 4)

    killed = await backend.kill_job(second)
    assert (killed.state, killed.exit_code) == (JobState.KILLED, 137)
    backend.finish_job(second, exit_code=0)  # already ended: no effect
    assert (await backend.job_status(second)).state is JobState.KILLED
    backend.lose_job(third)
    assert [status.state for status in await backend.list_jobs()] == [
        JobState.EXITED,
        JobState.KILLED,
        JobState.LOST,
    ]
    with pytest.raises(JobNotFound):
        await backend.job_status(JobId("job-9"))


async def test_fake_backend_health() -> None:
    assert (await FakeBackend().health()).ok
    report = await FakeBackend(healthy=False).health()
    assert (report.ok, report.backend) == (False, "fake")
