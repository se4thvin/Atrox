"""``atrox sandbox shell``: the docker invocation and the attached process."""

import asyncio
import sys
from pathlib import Path

import pytest

from atrox.core import SandboxConfig, SandboxError
from atrox.sandbox import container_name_for
from atrox.sandbox.interactive import run_attached, shell_argv


def test_shell_argv_runs_as_the_agent_in_the_workspace(tmp_path: Path) -> None:
    config = SandboxConfig(workspace=tmp_path)
    assert shell_argv(config) == [
        "docker",
        "exec",
        "--interactive",
        "--tty",
        "--user",
        "atrox",
        "--workdir",
        "/workspace",
        container_name_for(config),
        "bash",
        "-l",
    ]


def test_shell_argv_options() -> None:
    config = SandboxConfig(container_name="my-box")
    argv = shell_argv(config, command=("sh", "-c", "id"), user="root", tty=False, docker="podman")
    assert argv == [
        "podman",
        "exec",
        "--interactive",
        "--user",
        "root",
        "--workdir",
        "/workspace",
        "my-box",
        "sh",
        "-c",
        "id",
    ]


async def test_run_attached_returns_the_exit_code() -> None:
    assert await run_attached([sys.executable, "-c", "raise SystemExit(7)"]) == 7


async def test_run_attached_reports_a_missing_program() -> None:
    with pytest.raises(SandboxError, match="cannot start 'atrox-no-such-program'"):
        await run_attached(["atrox-no-such-program"])


async def test_cancelling_run_attached_kills_the_process() -> None:
    task = asyncio.create_task(run_attached([sys.executable, "-c", "import time; time.sleep(600)"]))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=30)
