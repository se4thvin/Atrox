"""The bash tool."""

import asyncio
from collections.abc import Mapping

import pytest

from atrox.core import FakeClock
from atrox.sandbox import Command, ExecResult
from atrox.sandbox.fake import FakeBackend, FakeCall, fake_result
from atrox.tools import (
    ERROR_COMMAND_FAILED,
    ERROR_INVALID_ARGUMENTS,
    BashTool,
    ToolContext,
    ToolLimits,
)
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)


async def test_returns_stdout_and_metadata(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.on("echo hi", ExecResult(exit_code=0, stdout=b"hi\n", duration_s=0.0126))
    result = await BashTool().run({"command": "echo hi"}, ctx)
    assert not result.is_error
    assert result.content == "hi"
    assert result.metadata == {
        "exit_code": 0,
        "timed_out": False,
        "truncated": False,
        "timeout_s": 120.0,
        "duration_ms": 13,
    }
    call = sandbox.backend.calls[0]
    assert (call.cmd, call.cwd, call.timeout_s, call.background) == (
        "echo hi",
        "/workspace",
        120.0,
        False,
    )


async def test_output_is_not_shortened(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    big = "".join(f"line {n}\n" for n in range(50_000))
    sandbox.backend.on("seq", fake_result(stdout=big))
    result = await BashTool().run({"command": "seq"}, ctx)
    assert result.content == big.removesuffix("\n")


async def test_non_zero_exit_is_not_an_error_and_leads_the_output(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.backend.on("make", fake_result(stdout="cc a.c\n", stderr="a.c:1: error\n", exit_code=2))
    result = await BashTool().run({"command": "make"}, ctx)
    assert not result.is_error
    assert result.content == "[exit 2]\ncc a.c\n[stderr]\na.c:1: error"
    assert result.metadata["exit_code"] == 2
    assert "error_kind" not in result.metadata

    sandbox.backend.on("grep -q x f", fake_result(exit_code=1))
    quiet = await BashTool().run({"command": "grep -q x f"}, ctx)
    assert (quiet.content, quiet.is_error) == ("[exit 1]\n[no output]", False)
    assert result.metadata["timed_out"] is False


async def test_a_pipeline_cut_short_by_its_reader_is_explained(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    # With pipefail, `producer | head` exits with 128 + SIGPIPE when the producer is cut off.
    sandbox.backend.on("seq 1 1000000 | head -1", fake_result(stdout="1\n", exit_code=141))
    result = await BashTool().run({"command": "seq 1 1000000 | head -1"}, ctx)
    assert not result.is_error
    assert result.content == (
        "[exit 141]\n"
        "[141 = a command in a pipeline was stopped because the next one (e.g. `head`) "
        "stopped reading; usually not a failure]\n"
        "1"
    )
    assert result.metadata["exit_code"] == 141


def test_description_mentions_pipefail() -> None:
    assert "`pipefail` is on" in BashTool().spec.description


async def test_stderr_alone_on_success_is_not_an_error(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.backend.on("warn", fake_result(stderr="warning: x\n"))
    result = await BashTool().run({"command": "warn"}, ctx)
    assert not result.is_error
    assert result.content == "[stderr]\nwarning: x"


async def test_no_output(ctx: ToolContext) -> None:
    result = await BashTool().run({"command": "true"}, ctx)
    assert (result.content, result.is_error) == ("[no output]", False)


async def test_timeout_is_reported(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.on("sleep 99", fake_result(stdout="started\n", exit_code=124, timed_out=True))
    result = await BashTool().run({"command": "sleep 99", "timeout_s": 5}, ctx)
    assert result.is_error
    assert result.content == (
        "started\n[timed out after 5 s and was killed. For long-running commands use "
        "run_in_background=true.]"
    )
    assert result.metadata["timed_out"] is True
    assert result.metadata["exit_code"] == 124
    assert result.metadata["error_kind"] == ERROR_COMMAND_FAILED
    assert sandbox.backend.calls[0].timeout_s == 5.0


async def test_timeout_is_bounded(sandbox: FakeSandbox) -> None:
    limits = ToolLimits(bash_default_timeout_s=7, bash_max_timeout_s=30)
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock(), limits=limits)
    await BashTool().run({"command": "a"}, ctx)
    result = await BashTool().run({"command": "b", "timeout_s": 100_000}, ctx)
    await BashTool().run({"command": "c", "timeout_s": "12"}, ctx)
    assert [call.timeout_s for call in sandbox.backend.calls] == [7.0, 30.0, 12.0]
    assert result.metadata["timeout_s"] == 30.0


@pytest.mark.parametrize("seconds", [0, -5])
async def test_bad_timeout_is_refused(sandbox: FakeSandbox, ctx: ToolContext, seconds: int) -> None:
    result = await BashTool().run({"command": "x", "timeout_s": seconds}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert "timeout_s must be a positive number" in result.content
    assert sandbox.backend.calls == []


@pytest.mark.parametrize("command", ["", "   \n", "a\0b"])
async def test_unusable_command_is_refused(
    sandbox: FakeSandbox, ctx: ToolContext, command: str
) -> None:
    result = await BashTool().run({"command": command}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert sandbox.backend.calls == []


async def test_capture_limit_is_mentioned(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.on("yes", ExecResult(exit_code=0, stdout=b"y\ny\n", truncated=True))
    result = await BashTool().run({"command": "yes"}, ctx)
    assert result.content == "y\ny\n[output exceeded the sandbox capture limit and was cut]"
    assert result.metadata["truncated"] is True


async def test_background_returns_a_job_id_at_once(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    result = await BashTool().run(
        {"command": "npm run dev", "run_in_background": True, "timeout_s": 5}, ctx
    )
    assert not result.is_error
    assert result.content == (
        "Started background job job-1.\n"
        "Output so far: read .agent/jobs/job-1/output\n"
        "Finished when .agent/jobs/job-1/exit_code exists (it holds the exit code)."
    )
    assert result.metadata == {"job_id": "job-1", "output_path": ".agent/jobs/job-1/output"}
    call = sandbox.backend.calls[0]
    assert (call.cmd, call.background) == ("npm run dev", True)
    assert (await sandbox.backend.list_jobs())[0].job_id == "job-1"


async def test_undecodable_output_does_not_fail(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.on("bin", ExecResult(exit_code=0, stdout=b"ok \xff\xfe\n"))
    result = await BashTool().run({"command": "bin"}, ctx)
    assert result.content == "ok \ufffd\ufffd"


class _HangingBackend(FakeBackend):
    """A backend whose commands never finish, to test cancellation."""

    async def run(
        self,
        cmd: Command,
        *,
        cwd: str | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")


async def test_cancellation_passes_through() -> None:
    ctx = ToolContext(backend=_HangingBackend(), clock=FakeClock())
    task = asyncio.create_task(BashTool().run({"command": "sleep 1000"}, ctx))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_fake_sandbox_can_emulate_shell_commands() -> None:
    seen: list[str] = []

    def shell(call: FakeCall) -> ExecResult:
        seen.append(str(call.cmd))
        return fake_result(stdout="emulated", exit_code=3)

    sandbox = FakeSandbox({"a.txt": "x"}, shell=shell)
    sandbox.backend.on("scripted", fake_result(stdout="from the script"))
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock())

    emulated = await BashTool().run({"command": "anything else"}, ctx)
    scripted = await BashTool().run({"command": "scripted"}, ctx)
    plain = await BashTool().run(
        {"command": "ls"}, ToolContext(backend=FakeSandbox().backend, clock=FakeClock())
    )

    assert emulated.content == "[exit 3]\nemulated"
    assert scripted.content == "from the script"  # scripted results win
    assert plain.content == "[no output]"  # without a shell function: empty output
    assert seen == ["anything else"]
    assert sandbox.text("a.txt") == "x"  # helper commands of the file tools still work
