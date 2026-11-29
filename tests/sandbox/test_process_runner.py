"""The real process runner, exercised with the Python interpreter as the child.

No Docker, network or model involved: these start short-lived local processes only.
"""

import asyncio
import os
import sys
import time
from pathlib import Path

import pytest

from atrox.core import SandboxError
from atrox.sandbox import AsyncioProcessRunner, OutputChunk, ProcessRunner
from atrox.sandbox.fake import ProcessCall, ScriptedProcessRunner
from atrox.sandbox.process import ProcessResult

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
def runner() -> AsyncioProcessRunner:
    return AsyncioProcessRunner()


async def test_captures_output_and_exit_code(runner: AsyncioProcessRunner) -> None:
    code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"
    result = await runner.run(_py(code), timeout_s=30)

    assert result.stdout.split() == [b"out"]
    assert result.stderr.split() == [b"err"]
    assert (result.exit_code, result.timed_out, result.truncated) == (3, False, False)
    assert result.duration_s > 0


async def test_feeds_stdin_and_passes_env_and_cwd(
    runner: AsyncioProcessRunner, tmp_path: Path
) -> None:
    code = "import os, sys; print(sys.stdin.read().upper(), os.environ['MARK'], os.getcwd())"
    result = await runner.run(
        _py(code),
        timeout_s=30,
        stdin=b"hello",
        env={**os.environ, "MARK": "m1"},
        cwd=str(tmp_path),
    )

    words = result.stdout.decode().split()
    assert words[:2] == ["HELLO", "m1"]
    assert _same(words[2], tmp_path)


async def test_without_stdin_the_child_reads_end_of_file(runner: AsyncioProcessRunner) -> None:
    result = await runner.run(_py("import sys; print(repr(sys.stdin.read()))"), timeout_s=30)
    assert result.stdout.strip() == b"''"


async def test_child_that_does_not_read_stdin_is_not_an_error(
    runner: AsyncioProcessRunner,
) -> None:
    result = await runner.run(_py("print('ok')"), timeout_s=30, stdin=b"x" * 1_000_000)
    assert result.stdout.strip() == b"ok"


async def test_output_beyond_the_limit_is_dropped_and_flagged(
    runner: AsyncioProcessRunner,
) -> None:
    code = "import sys; sys.stdout.write('a' * 200_000); sys.stderr.write('b' * 10)"
    result = await runner.run(_py(code), timeout_s=30, max_output_bytes=1000)

    assert result.stdout == b"a" * 1000
    assert result.stderr == b"b" * 10
    assert result.truncated
    assert result.exit_code == 0


async def test_chunks_are_forwarded_as_they_arrive(runner: AsyncioProcessRunner) -> None:
    code = "import time\nfor i in range(3):\n    print(i, flush=True)\n    time.sleep(0.2)"
    chunks: list[OutputChunk] = []

    async def sink(chunk: OutputChunk) -> None:
        chunks.append(chunk)

    result = await runner.run(_py(code), timeout_s=30, on_chunk=sink)

    assert len(chunks) >= 2
    assert {chunk.stream for chunk in chunks} == {"stdout"}
    assert b"".join(chunk.data for chunk in chunks) == result.stdout


async def test_timeout_kills_the_whole_process_tree(
    runner: AsyncioProcessRunner, tmp_path: Path
) -> None:
    beat = tmp_path / "beat"
    started = time.monotonic()

    result = await runner.run(_py(_TREE, str(beat)), timeout_s=4.0)

    assert result.timed_out
    assert result.exit_code == -1
    assert result.stdout.strip() == b"started"
    assert time.monotonic() - started < 30
    await _assert_tree_is_dead(beat)


async def test_cancellation_kills_the_whole_process_tree(
    runner: AsyncioProcessRunner, tmp_path: Path
) -> None:
    beat = tmp_path / "beat"
    seen = asyncio.Event()

    async def sink(chunk: OutputChunk) -> None:
        seen.set()

    task = asyncio.ensure_future(runner.run(_py(_TREE, str(beat)), timeout_s=60, on_chunk=sink))
    await asyncio.wait_for(seen.wait(), 30)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    await _assert_tree_is_dead(beat)


async def test_returns_when_the_process_exits_even_if_a_child_keeps_the_pipes_open(
    runner: AsyncioProcessRunner,
) -> None:
    # Like `server &` in a shell: the command is done, its background child is not.
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'])\n"
        "print('launched', flush=True)\n"
    )
    started = time.monotonic()

    result = await runner.run(_py(code), timeout_s=60)

    assert (result.exit_code, result.timed_out) == (0, False)
    assert result.stdout.strip() == b"launched"
    assert time.monotonic() - started < 4.5


async def test_failing_chunk_sink_fails_the_run(runner: AsyncioProcessRunner) -> None:
    async def sink(chunk: OutputChunk) -> None:
        raise RuntimeError("sink broke")

    with pytest.raises(RuntimeError, match="sink broke"):
        await runner.run(_py("print('x')"), timeout_s=30, on_chunk=sink)


async def test_missing_program_is_a_sandbox_error(runner: AsyncioProcessRunner) -> None:
    with pytest.raises(SandboxError, match="cannot start"):
        await runner.run(["atrox-no-such-program-xyz"], timeout_s=5)


# --- ScriptedProcessRunner -------------------------------------------------------------


async def test_scripted_runner_records_calls_and_answers_from_the_script() -> None:
    async def slow(call: ProcessCall) -> ProcessResult:
        await asyncio.sleep(0)
        return ProcessResult(exit_code=len(call.argv))

    runner = ScriptedProcessRunner(slow)
    typed: ProcessRunner = runner
    runner.queue(ProcessResult(exit_code=7, stdout=b"q"), SandboxError("no docker"))

    assert (await typed.run(["a"], timeout_s=1, stdin=b"s", env={"K": "v"}, cwd="d")).exit_code == 7
    with pytest.raises(SandboxError, match="no docker"):
        await typed.run(["b"], timeout_s=2)
    assert (await typed.run(["c", "d"], timeout_s=3)).exit_code == 2
    assert (await ScriptedProcessRunner().run(["x"], timeout_s=1)) == ProcessResult(exit_code=0)
    sync = ScriptedProcessRunner(lambda call: ProcessResult(exit_code=5))
    assert (await sync.run(["x"], timeout_s=1)).exit_code == 5

    assert runner.calls[0] == ProcessCall(("a",), 1, b"s", {"K": "v"}, "d")
    assert [call.argv for call in runner.calls] == [("a",), ("b",), ("c", "d")]
