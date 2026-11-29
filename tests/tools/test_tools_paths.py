"""Workspace path checks: lexical, and through symbolic links in the sandbox."""

from pathlib import PurePosixPath

import pytest

from atrox.core import SandboxError
from atrox.sandbox import WORKSPACE_ROOT, ExecResult
from atrox.sandbox.fake import fake_result
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    TODO_FILE,
    ToolContext,
    ToolFailure,
    builtin_tools,
    default_registry,
)
from atrox.tools._paths import MISSING_POSIX_TOOLS, normalize_path, resolve_path
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("a.py", "/workspace/a.py"),
        ("./src/../a.py", "/workspace/a.py"),
        ("src/pkg/", "/workspace/src/pkg"),
        ("/workspace/src/a.py", "/workspace/src/a.py"),
        ("/workspace", "/workspace"),
        (".", "/workspace"),
        ("a b/café (1).txt", "/workspace/a b/café (1).txt"),
    ],
)
def test_normalize_accepts_paths_in_the_workspace(given: str, expected: str) -> None:
    assert normalize_path(given, WORKSPACE_ROOT) == PurePosixPath(expected)


@pytest.mark.parametrize(
    "given",
    ["../x", "/etc/passwd", "a/../../x", "/workspace/../etc", "/workspace2/a", "//workspace/a"],
)
def test_normalize_refuses_paths_outside(given: str) -> None:
    with pytest.raises(ToolFailure, match="outside the workspace") as caught:
        normalize_path(given, WORKSPACE_ROOT)
    assert caught.value.kind == ERROR_OUTSIDE_WORKSPACE


@pytest.mark.parametrize(("given", "message"), [("", "empty"), ("  ", "empty"), ("a\0b", "NUL")])
def test_normalize_refuses_unusable_paths(given: str, message: str) -> None:
    with pytest.raises(ToolFailure, match=message) as caught:
        normalize_path(given, WORKSPACE_ROOT)
    assert caught.value.kind == ERROR_INVALID_ARGUMENTS


async def test_resolve_reports_what_is_there(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("src/a.py", "12345")
    sandbox.modes["/workspace/src/a.py"] = 0o755
    sandbox.dirs.add("/workspace/empty")

    file = await resolve_path(ctx, "/workspace/src/./a.py")
    assert (file.display, file.kind, file.mode, file.size) == ("src/a.py", "file", 0o755, 5)
    assert file.real == PurePosixPath("/workspace/src/a.py")
    assert file.relative(WORKSPACE_ROOT) == "src/a.py"

    assert (await resolve_path(ctx, "src")).kind == "dir"
    assert (await resolve_path(ctx, "empty")).kind == "dir"
    root = await resolve_path(ctx, ".")
    assert (root.kind, root.display, root.relative(WORKSPACE_ROOT)) == ("dir", ".", ".")
    missing = await resolve_path(ctx, "nope/x.py")
    assert (missing.kind, missing.mode, missing.size) == ("missing", None, None)

    call = sandbox.backend.calls[0]
    assert call.cmd[0:2] == ("sh", "-c")
    assert call.cmd[-1] == "./src/a.py"
    assert call.cwd == "/workspace"
    assert call.timeout_s == ctx.limits.helper_timeout_s


async def test_resolve_follows_links_inside_the_workspace(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("real/a.py", "x")
    sandbox.links["/workspace/alias"] = "/workspace/real"
    resolved = await resolve_path(ctx, "alias/a.py")
    assert resolved.display == "alias/a.py"
    assert resolved.real == PurePosixPath("/workspace/real/a.py")
    assert resolved.kind == "file"


@pytest.mark.parametrize("target", ["/etc", "/workspace-other", "/"])
async def test_resolve_refuses_links_that_leave_the_workspace(
    sandbox: FakeSandbox, ctx: ToolContext, target: str
) -> None:
    sandbox.links["/workspace/out"] = target
    for path in ("out", "out/passwd"):
        with pytest.raises(ToolFailure, match="symbolic link") as caught:
            await resolve_path(ctx, path)
        assert caught.value.kind == ERROR_OUTSIDE_WORKSPACE


async def test_resolve_never_runs_a_command_for_a_lexically_bad_path(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    with pytest.raises(ToolFailure):
        await resolve_path(ctx, "../../etc/passwd")
    assert sandbox.backend.calls == []


async def test_resolve_reports_a_failed_check(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.backend.queue(fake_result(stderr="realpath: loop: Too many levels", exit_code=3))
    with pytest.raises(ToolFailure, match="cannot resolve 'loop': realpath: loop"):
        await resolve_path(ctx, "loop")
    sandbox.backend.queue(fake_result(exit_code=3))
    with pytest.raises(ToolFailure, match="exit code 3"):
        await resolve_path(ctx, "loop")


def test_touches_paths() -> None:
    tools = default_registry()
    assert tools.get("bash").touches_paths({"command": "rm -rf x"}) == []
    for name in ("read", "edit", "write"):
        tool = tools.get(name)
        assert tool.touches_paths({"path": "/workspace/src/../a.py"}) == ["a.py"]
        assert tool.touches_paths({"path": "../etc/passwd"}) == []
        assert tool.touches_paths({"path": 7}) == []
        assert tool.touches_paths({}) == []
    for name in ("grep", "glob"):
        tool = tools.get(name)
        assert tool.touches_paths({"pattern": "x"}) == ["."]
        assert tool.touches_paths({"pattern": "x", "path": "src/"}) == ["src"]
        assert tool.touches_paths({"pattern": "x", "path": "/etc"}) == []
    assert tools.get("todo").touches_paths({"todos": []}) == [TODO_FILE]


def test_touches_paths_honours_another_workspace_root() -> None:
    root = PurePosixPath("/srv/project")
    for tool in builtin_tools():
        if tool.spec.name in ("read", "edit", "write", "grep", "glob"):
            assert tool.touches_paths({"path": "/srv/project/a", "pattern": "x"}, root) == ["a"]
            assert tool.touches_paths({"path": "/workspace/a", "pattern": "x"}, root) == []


@pytest.mark.parametrize(
    "outcome",
    [
        SandboxError("cannot start 'sh': [WinError 2] The system cannot find the file"),
        fake_result(stderr="sh: 1: realpath: not found", exit_code=3),
        fake_result(
            stderr="realpath: illegal option -- z\nusage: realpath [-q] [path ...]", exit_code=3
        ),
        fake_result(stderr="exec: sh: executable file not found", exit_code=127),
        fake_result(stdout="C:\\project"),
    ],
)
async def test_a_sandbox_without_posix_tools_gives_one_clear_error(
    sandbox: FakeSandbox, ctx: ToolContext, outcome: ExecResult | Exception
) -> None:
    sandbox.backend.queue(outcome)
    with pytest.raises(ToolFailure) as caught:
        await resolve_path(ctx, "a.txt")
    assert caught.value.message == MISSING_POSIX_TOOLS
    assert caught.value.kind == ERROR_SANDBOX
    assert "native Windows" in MISSING_POSIX_TOOLS


async def test_other_sandbox_failures_are_not_mistaken_for_missing_tools(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.backend.queue(SandboxError("container is not available"))
    with pytest.raises(SandboxError, match="not available"):
        await resolve_path(ctx, "a.txt")


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ("src\\win.py", "path contains a backslash. Use forward slashes: 'src/win.py'"),
        ("C:\\Users\\me\\a.txt", "is a Windows path; it does not exist in the sandbox."),
        ("c:/proj/a.txt", "is a Windows path"),
        (
            "nl.txt\n",
            "path contains a control character (such as a newline or tab). Did you mean 'nl.txt'?",
        ),
        ("a\tb.txt", "Did you mean 'ab.txt'?"),
        ("x\r", "Did you mean 'x'?"),
        (" sp.txt", "path has leading or trailing whitespace. Did you mean 'sp.txt'?"),
        ("sp.txt  ", "Did you mean 'sp.txt'?"),
        (
            "~/t.txt",
            "`~` is not expanded here. Use a path relative to the workspace root "
            "(/workspace), e.g. 't.txt'.",
        ),
        ("~", "e.g. 'path/to/file'."),
    ],
)
async def test_malformed_paths_are_refused_with_the_corrected_form(
    sandbox: FakeSandbox, ctx: ToolContext, given: str, message: str
) -> None:
    with pytest.raises(ToolFailure) as caught:
        normalize_path(given, WORKSPACE_ROOT)
    assert message in caught.value.message
    assert caught.value.kind == ERROR_INVALID_ARGUMENTS

    tools = default_registry()
    for name, extra in (
        ("read", {}),
        ("write", {"content": "x"}),
        ("edit", {"old_text": "a", "new_text": "b"}),
        ("grep", {"pattern": "x"}),
        ("glob", {"pattern": "*"}),
    ):
        tool = tools.get(name)
        result = await tool.run({"path": given, **extra}, ctx)
        assert result.is_error, name
        assert message in result.content, name
        assert tool.touches_paths({"path": given, **extra}) == []
    assert sandbox.backend.files == {}
    assert sandbox.backend.calls == []
