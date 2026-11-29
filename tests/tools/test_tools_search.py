"""The grep and glob tools, against the emulated ripgrep of ``FakeSandbox``."""

import pytest

from atrox.core import FakeClock, SandboxError
from atrox.sandbox.fake import fake_result
from atrox.tools import (
    ERROR_COMMAND_FAILED,
    ERROR_INVALID_ARGUMENTS,
    ERROR_NOT_FOUND,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    GlobTool,
    GrepTool,
    ToolContext,
    ToolLimits,
)
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)


@pytest.fixture
def project(sandbox: FakeSandbox) -> FakeSandbox:
    sandbox.write("src/app.py", "import os\n\ndef main():\n    return TODO\n", mtime=30)
    sandbox.write("src/util/text.py", "# todo: tidy\nTODO = 1\n", mtime=50)
    sandbox.write("README.md", "Usage\n\nTODO: write docs\n", mtime=10)
    sandbox.write(".github/ci.yml", "name: ci # TODO\n", mtime=20)
    sandbox.write(".git/config", "TODO in git\n", mtime=99)
    sandbox.write(".agent/logs/out/1.log", "TODO in a log\n", mtime=98)
    sandbox.write("logo.png", b"\x89PNG\x00TODO", mtime=5)
    return sandbox


# --- grep ---------------------------------------------------------------------------


async def test_grep_lists_matching_files_by_default(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GrepTool().run({"pattern": "TODO"}, ctx)
    assert not result.is_error
    assert result.content == ".github/ci.yml\nREADME.md\nsrc/app.py\nsrc/util/text.py"
    assert result.metadata == {
        "exit_code": 0,
        "output_mode": "files",
        "matches": 4,
        "truncated": False,
    }
    call = project.backend.calls[-1]
    assert call.cmd == (
        "rg",
        "--no-config",
        "--color",
        "never",
        "--no-heading",
        "--with-filename",
        "--hidden",
        "--no-require-git",
        "--sort",
        "path",
        "--max-columns",
        "300",
        "--max-columns-preview",
        "--files-with-matches",
        "--glob",
        "!.git/",
        "--glob",
        "!.agent/",
        "--regexp",
        "TODO",
        "--",
        ".",
    )
    assert call.cwd == "/workspace"
    assert call.timeout_s == ctx.limits.helper_timeout_s


async def test_grep_content_mode(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GrepTool().run(
        {"pattern": "todo", "path": "src", "output_mode": "content", "ignore_case": True}, ctx
    )
    assert result.content == (
        "src/app.py:4:    return TODO\nsrc/util/text.py:1:# todo: tidy\nsrc/util/text.py:2:TODO = 1"
    )
    assert "--ignore-case" in project.backend.calls[-1].cmd
    assert "--line-number" in project.backend.calls[-1].cmd


async def test_grep_count_mode(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GrepTool().run({"pattern": "(?i)todo", "output_mode": "count"}, ctx)
    assert result.content == (
        ".github/ci.yml:1\nREADME.md:1\nsrc/app.py:1\nsrc/util/text.py:2\n"
        "[5 matching lines in 4 files]"
    )


async def test_grep_glob_filter_and_single_file(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GrepTool().run({"pattern": "TODO", "glob": "*.py"}, ctx)
    assert result.content == "src/app.py\nsrc/util/text.py"
    cmd = project.backend.calls[-1].cmd
    # The user's glob comes before the exclusions, so it cannot re-include them.
    assert cmd.index("*.py") < cmd.index("!.git/")

    one = await GrepTool().run(
        {"pattern": "TODO", "path": "/workspace/README.md", "output_mode": "content"}, ctx
    )
    assert one.content == "README.md:3:TODO: write docs"


async def test_grep_searches_agent_files_only_when_asked(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    result = await GrepTool().run({"pattern": "TODO", "path": ".agent/logs"}, ctx)
    assert result.content == ".agent/logs/out/1.log"
    cmd = project.backend.calls[-1].cmd
    assert "!.agent/" not in cmd
    assert "!.git/" in cmd


async def test_grep_no_matches_is_not_an_error(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GrepTool().run({"pattern": "zebra"}, ctx)
    assert (result.content, result.is_error) == ("No matches found.", False)
    assert result.metadata["matches"] == 0


async def test_grep_caps_results(project: FakeSandbox, ctx: ToolContext) -> None:
    project.write("many.txt", "hit\n" * 250)
    result = await GrepTool().run({"pattern": "hit", "output_mode": "content"}, ctx)
    lines = result.content.split("\n")
    assert len(lines) == 101
    assert lines[99] == "many.txt:100:hit"
    assert lines[100] == (
        "[150 more result lines not shown; narrow the pattern or path, add a glob, or raise limit]"
    )
    assert result.metadata["matches"] == 250
    assert result.metadata["truncated"] is True

    two = await GrepTool().run({"pattern": "hit", "output_mode": "content", "limit": 2}, ctx)
    assert two.content.split("\n")[:2] == ["many.txt:1:hit", "many.txt:2:hit"]
    assert "[248 more result lines" in two.content


async def test_grep_limit_is_bounded(project: FakeSandbox) -> None:
    ctx = ToolContext(
        backend=project.backend, clock=FakeClock(), limits=ToolLimits(grep_max_limit=3)
    )
    project.write("many.txt", "hit\n" * 10)
    result = await GrepTool().run({"pattern": "hit", "output_mode": "content", "limit": 500}, ctx)
    assert len(result.content.split("\n")) == 4
    zero = await GrepTool().run({"pattern": "hit", "limit": 0}, ctx)
    assert zero.content == "limit must be at least 1"


async def test_grep_cuts_long_lines(project: FakeSandbox, ctx: ToolContext) -> None:
    project.write("min.js", "x" * 400 + "TODO\n")
    result = await GrepTool().run(
        {"pattern": "TODO", "path": "min.js", "output_mode": "content"}, ctx
    )
    assert result.content == "min.js:1:" + "x" * 300 + " [... omitted end of long line]"


async def test_grep_pattern_starting_with_a_dash(project: FakeSandbox, ctx: ToolContext) -> None:
    project.write("opts.txt", "use --force here\n")
    result = await GrepTool().run({"pattern": "--force", "output_mode": "content"}, ctx)
    assert result.content == "opts.txt:1:use --force here"


async def test_grep_errors(project: FakeSandbox, ctx: ToolContext) -> None:
    grep = GrepTool()
    regex = await grep.run({"pattern": "(unclosed"}, ctx)
    assert regex.metadata["error_kind"] == ERROR_COMMAND_FAILED
    assert regex.content.startswith("grep failed: regex parse error:")

    missing = await grep.run({"pattern": "x", "path": "nope"}, ctx)
    assert missing.metadata["error_kind"] == ERROR_NOT_FOUND
    assert missing.content == "No such file or directory: nope"

    outside = await grep.run({"pattern": "root", "path": "/etc"}, ctx)
    assert outside.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE

    empty = await grep.run({"pattern": ""}, ctx)
    assert empty.content == "pattern is empty"

    mode = await grep.run({"pattern": "x", "output_mode": "lines"}, ctx)
    assert mode.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
    assert "`output_mode` must be one of" in mode.content

    assert all(r.is_error for r in (regex, missing, outside, empty, mode))


async def test_grep_accepts_the_mode_in_any_letter_case(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    result = await GrepTool().run({"pattern": "TODO", "glob": "*.md", "output_mode": "Count"}, ctx)
    assert result.content.startswith("README.md:1")


async def test_grep_partial_failure_still_returns_matches(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    project.backend.on(
        "rg --no-config --color never --no-heading --with-filename --hidden "
        "--no-require-git --sort path "
        "--max-columns 300 --max-columns-preview --files-with-matches --glob !.git/ "
        "--glob !.agent/ --regexp x -- .",
        fake_result(stdout="./a.py\n", stderr="rg: ./locked: Permission denied", exit_code=2),
    )
    result = await GrepTool().run({"pattern": "x"}, ctx)
    assert (result.content, result.is_error) == ("a.py", False)


async def test_search_timeout_and_missing_ripgrep(project: FakeSandbox, ctx: ToolContext) -> None:
    project.backend.queue(  # the path check
        fake_result(stdout="/workspace\0/workspace\0d\0"),
        fake_result(exit_code=124, timed_out=True),
    )
    slow = await GrepTool().run({"pattern": "x"}, ctx)
    assert slow.metadata["error_kind"] == ERROR_COMMAND_FAILED
    assert slow.content.startswith("The search timed out.")

    project.backend.queue(
        fake_result(stdout="/workspace\0/workspace\0d\0"),
        fake_result(exit_code=124, timed_out=True),
    )
    slow_glob = await GlobTool().run({"pattern": "*"}, ctx)
    assert slow_glob.content.startswith("The search timed out.")

    project.has_ripgrep = False
    for result in (
        await GrepTool().run({"pattern": "x"}, ctx),
        await GlobTool().run({"pattern": "*"}, ctx),
    ):
        assert result.is_error
        assert result.metadata["error_kind"] == ERROR_SANDBOX
        assert "ripgrep (rg) is not installed" in result.content


# --- glob ---------------------------------------------------------------------------


async def test_glob_lists_newest_first(project: FakeSandbox, ctx: ToolContext) -> None:
    result = await GlobTool().run({"pattern": "*.py"}, ctx)
    assert not result.is_error
    assert result.content == "src/util/text.py\nsrc/app.py"
    assert result.metadata == {"matches": 2, "truncated": False}
    call = project.backend.calls[-1]
    assert call.cmd == (
        "rg",
        "--no-config",
        "--color",
        "never",
        "--files",
        "--null",
        "--hidden",
        "--no-require-git",
        "--sortr",
        "modified",
        "--glob",
        "*.py",
        "--glob",
        "!.git/",
        "--glob",
        "!.agent/",
    )
    assert call.cwd == "/workspace"


async def test_glob_patterns(project: FakeSandbox, ctx: ToolContext) -> None:
    glob = GlobTool()
    assert (await glob.run({"pattern": "src/*.py"}, ctx)).content == "src/app.py"
    assert (await glob.run({"pattern": "./src/**/*.py"}, ctx)).content == (
        "src/util/text.py\nsrc/app.py"
    )
    assert (await glob.run({"pattern": "**/*.{md,yml}"}, ctx)).content == (
        ".github/ci.yml\nREADME.md"
    )
    everything = (await glob.run({"pattern": "*"}, ctx)).content.split("\n")
    assert everything == [
        "src/util/text.py",
        "src/app.py",
        ".github/ci.yml",
        "README.md",
        "logo.png",
    ]


async def test_glob_in_a_directory_is_relative_to_it(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    result = await GlobTool().run({"pattern": "util/*.py", "path": "src"}, ctx)
    assert result.content == "src/util/text.py"
    assert project.backend.calls[-1].cwd == "/workspace/src"

    logs = await GlobTool().run({"pattern": "**/*.log", "path": ".agent"}, ctx)
    assert logs.content == ".agent/logs/out/1.log"


async def test_glob_accepts_an_absolute_pattern_in_the_workspace(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    result = await GlobTool().run({"pattern": "/workspace/src/*.py", "path": "src/util"}, ctx)
    assert result.content == "src/app.py"

    outside = await GlobTool().run({"pattern": "/etc/*.conf"}, ctx)
    assert outside.is_error
    assert outside.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE
    assert "'/etc/*.conf' is outside the workspace" in outside.content


async def test_glob_nothing_found_and_errors(project: FakeSandbox, ctx: ToolContext) -> None:
    glob = GlobTool()
    none = await glob.run({"pattern": "*.rs"}, ctx)
    assert (none.content, none.is_error, none.metadata) == (
        "No files found.",
        False,
        {"matches": 0},
    )

    not_dir = await glob.run({"pattern": "*", "path": "README.md"}, ctx)
    assert not_dir.metadata["error_kind"] == ERROR_NOT_FOUND
    assert not_dir.content == "Not a directory: README.md"

    missing = await glob.run({"pattern": "*", "path": "nope"}, ctx)
    assert missing.content == "Not a directory: nope"

    empty = await glob.run({"pattern": "  "}, ctx)
    assert empty.content == "pattern is empty"

    project.backend.queue(
        fake_result(stdout="/workspace\0/workspace\0d\0"),
        fake_result(stderr="rg: error parsing glob '[': unclosed character class", exit_code=2),
    )
    bad = await glob.run({"pattern": "["}, ctx)
    assert bad.metadata["error_kind"] == ERROR_COMMAND_FAILED
    assert bad.content.startswith("glob failed: rg: error parsing glob")

    assert all(r.is_error for r in (not_dir, missing, empty, bad))


async def test_glob_caps_results(sandbox: FakeSandbox) -> None:
    ctx = ToolContext(backend=sandbox.backend, clock=FakeClock(), limits=ToolLimits(glob_limit=3))
    for number in range(8):
        sandbox.write(f"f{number}.txt", "x", mtime=number)
    result = await GlobTool().run({"pattern": "*.txt"}, ctx)
    assert result.content == (
        "f7.txt\nf6.txt\nf5.txt\n[5 more files not shown; use a more specific pattern]"
    )
    assert result.metadata == {"matches": 8, "truncated": True}


async def test_ripgrep_that_cannot_be_started_on_a_host_backend(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    probe = fake_result(stdout="/workspace\0/workspace\0d\0")
    project.backend.queue(probe, SandboxError("cannot start 'rg': [Errno 2] No such file"))
    missing = await GrepTool().run({"pattern": "x"}, ctx)
    assert missing.content == "Sandbox error: ripgrep (rg) is not installed in the sandbox."

    project.backend.queue(probe, SandboxError("container is not available"))
    broken = await GlobTool().run({"pattern": "*"}, ctx)
    assert broken.content == "Sandbox error: container is not available"
    assert {missing.metadata["error_kind"], broken.metadata["error_kind"]} == {ERROR_SANDBOX}


async def test_grep_keeps_a_line_with_unusual_separators_whole(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    project.write("ff.txt", "hit one\x0chit two\u2028hit three\x85end\nlast hit\n")
    result = await GrepTool().run(
        {"pattern": "hit", "path": "ff.txt", "output_mode": "content"}, ctx
    )
    assert result.content == "ff.txt:1:hit one\x0chit two\u2028hit three\x85end\nff.txt:2:last hit"
    assert result.metadata["matches"] == 2


async def test_grep_refuses_special_files_and_glob_refuses_negation(
    project: FakeSandbox, ctx: ToolContext
) -> None:
    project.backend.queue(fake_result(stdout="/workspace\0/workspace/pipe\0o\0"))
    fifo = await GrepTool().run({"pattern": "x", "path": "pipe"}, ctx)
    assert fifo.content == "pipe is not a regular file or directory."
    assert fifo.metadata["error_kind"] == ERROR_NOT_FOUND

    negated = await GlobTool().run({"pattern": "!*.js"}, ctx)
    assert negated.is_error
    assert negated.content.startswith("pattern must not start with `!`")
