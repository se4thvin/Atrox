"""The tools over ``HostBackend``: same behaviour as in the container.

On a host backend the workspace's real path is not ``/workspace``, so these tests
cover the mapping between the two. They start short local processes only (``sh``,
GNU coreutils, and ``rg`` where installed) and run on Linux; elsewhere they skip.
"""

import shutil
import sys
from pathlib import Path

import pytest

from atrox.core import SystemClock, ToolResult
from atrox.sandbox import HostBackend
from atrox.tools import ERROR_OUTSIDE_WORKSPACE, TODO_FILE, ToolContext, default_registry

pytestmark = pytest.mark.skipif(
    sys.platform != "linux", reason="needs a POSIX sh and GNU coreutils on the host"
)
needs_ripgrep = pytest.mark.skipif(shutil.which("rg") is None, reason="ripgrep is not installed")


@pytest.fixture
def backend(tmp_path: Path) -> HostBackend:
    return HostBackend(tmp_path)


@pytest.fixture
def ctx(backend: HostBackend) -> ToolContext:
    return ToolContext(backend=backend, clock=SystemClock())


async def _call(ctx: ToolContext, tool: str, **args: object) -> ToolResult:
    return await default_registry().get(tool).run(args, ctx)


async def _ok(ctx: ToolContext, tool: str, **args: object) -> str:
    result = await _call(ctx, tool, **args)
    assert not result.is_error, result.content
    return result.content


async def test_file_tools_map_workspace_paths_onto_the_host(
    ctx: ToolContext, tmp_path: Path
) -> None:
    assert await _ok(ctx, "write", path="/workspace/pkg/a.py", content="x = 1\n") == (
        "Created pkg/a.py: 1 lines, 6 bytes."
    )
    assert (tmp_path / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 1\n"
    assert await _ok(ctx, "read", path="pkg/a.py") == "1\tx = 1"

    (tmp_path / "pkg" / "a.py").chmod(0o755)
    edited = await _ok(ctx, "edit", path="pkg/a.py", old_text="x = 1", new_text="x = 2")
    assert edited.startswith("Edited pkg/a.py (1 replacement).")
    assert (tmp_path / "pkg" / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert (tmp_path / "pkg" / "a.py").stat().st_mode & 0o777 == 0o755

    await _ok(ctx, "todo", todos=[{"content": "ship", "status": "in_progress"}])
    assert '"content":"ship"' in (tmp_path / TODO_FILE).read_text(encoding="utf-8")


async def test_bash_runs_in_the_host_workspace(ctx: ToolContext, backend: HostBackend) -> None:
    assert await _ok(ctx, "bash", command="pwd") == str(backend.host_workspace)
    failed = await _call(ctx, "bash", command="echo no >&2; exit 2")
    assert not failed.is_error
    assert failed.content == "[exit 2]\n[stderr]\nno"


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
async def test_bash_pipeline_reports_a_failing_command(ctx: ToolContext) -> None:
    assert (await _call(ctx, "bash", command="false | tail -1")).content == "[exit 1]\n[no output]"
    assert await _ok(ctx, "bash", command="echo ok | tail -1") == "ok"


async def test_boundary_checks_hold_on_the_host(ctx: ToolContext, tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret\n", encoding="utf-8")
    (tmp_path / "out").symlink_to(outside, target_is_directory=True)
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "f.txt").write_text("inside\n", encoding="utf-8")
    (tmp_path / "alias").symlink_to("real", target_is_directory=True)

    for tool, args in (
        ("read", {"path": "out/secret.txt"}),
        ("write", {"path": "out/new.txt", "content": "x"}),
        ("edit", {"path": "out/secret.txt", "old_text": "secret", "new_text": "x"}),
        ("read", {"path": str(outside / "secret.txt")}),
        ("read", {"path": "../x"}),
    ):
        result = await _call(ctx, tool, **args)
        assert result.is_error, (tool, args)
        assert result.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE, (tool, args)
    assert sorted(path.name for path in outside.iterdir()) == ["secret.txt"]
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "secret\n"

    assert await _ok(ctx, "read", path="alias/f.txt") == "1\tinside"


@needs_ripgrep
async def test_search_tools_on_the_host(ctx: ToolContext, tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("NEEDLE = 1\n", encoding="utf-8")
    (tmp_path / ".agent").mkdir()
    (tmp_path / ".agent" / "log.txt").write_text("NEEDLE\n", encoding="utf-8")

    assert await _ok(ctx, "grep", pattern="NEEDLE") == "src/a.py"
    assert await _ok(ctx, "grep", pattern="NEEDLE", path="src", output_mode="content") == (
        "src/a.py:1:NEEDLE = 1"
    )
    assert await _ok(ctx, "glob", pattern="*.py") == "src/a.py"
    assert await _ok(ctx, "glob", pattern="*.py", path="/workspace/src") == "src/a.py"
