"""Every built-in tool against the real sandbox image. Opt-in: ``pytest --run-docker``.

Builds the image from ``sandbox/`` (tag ``atrox-sandbox:test``, shared with the
sandbox tests as a build cache), starts one container named ``atrox-test-tools`` on a
temporary workspace and removes the container, its network and volumes afterwards.
"""

import asyncio
import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from atrox.core import SandboxConfig, SystemClock, ToolResult
from atrox.providers import estimate_output_tokens
from atrox.sandbox import DockerBackend, JobId, JobState, compose_down, compose_up
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_IO,
    ERROR_NOT_FOUND,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_UNSUPPORTED,
    TODO_FILE,
    ToolContext,
    default_registry,
)

pytestmark = pytest.mark.docker

IMAGE = "atrox-sandbox:test"
NAME = "atrox-test-tools"


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> Iterator[SandboxConfig]:
    workspace: Path = tmp_path_factory.mktemp("tools-workspace")
    config = SandboxConfig.model_validate(
        {"container_name": NAME, "image": IMAGE, "workspace": workspace}
    )
    asyncio.run(compose_down(config, remove_volumes=True))
    try:
        asyncio.run(compose_up(config))
        yield config
        # Empty the workspace from inside: it holds links and odd names made on
        # Linux that the host (Windows) may not be able to remove afterwards.
        asyncio.run(DockerBackend(config).run("find /workspace -mindepth 1 -delete"))
    finally:
        asyncio.run(compose_down(config, remove_volumes=True))


@pytest.fixture
def ctx(config: SandboxConfig) -> ToolContext:
    return ToolContext(backend=DockerBackend(config), clock=SystemClock())


async def _call(ctx: ToolContext, tool: str, **args: object) -> ToolResult:
    return await default_registry().get(tool).run(args, ctx)


async def _ok(ctx: ToolContext, tool: str, **args: object) -> str:
    result = await _call(ctx, tool, **args)
    assert not result.is_error, result.content
    return result.content


async def _sh(ctx: ToolContext, command: str) -> str:
    result = await ctx.backend.run(command)
    assert result.ok, result.stderr_text
    return result.stdout_text


# --- bash ---------------------------------------------------------------------------


async def test_bash_runs_in_the_workspace_root_with_a_fresh_shell(ctx: ToolContext) -> None:
    assert await _ok(ctx, "bash", command="pwd && mkdir -p b1 && cd b1 && X=1") == "/workspace"
    assert await _ok(ctx, "bash", command='pwd; echo "X=${X:-unset}"') == "/workspace\nX=unset"


async def test_bash_reports_the_exit_code_and_both_streams(ctx: ToolContext) -> None:
    result = await _call(ctx, "bash", command="echo out; echo err >&2; exit 3")
    assert not result.is_error
    assert result.content == "[exit 3]\nout\n[stderr]\nerr"
    assert result.metadata["exit_code"] == 3
    assert result.metadata["timed_out"] is False


async def test_bash_pipeline_reports_a_failing_command(ctx: ToolContext) -> None:
    assert (await _call(ctx, "bash", command="false | tail -1")).content == "[exit 1]\n[no output]"
    failed = await _call(ctx, "bash", command="(echo 2 failed; exit 3) | tail -n 5 | grep failed")
    assert failed.content == "[exit 3]\n2 failed"
    assert failed.metadata["exit_code"] == 3
    # The last failing command wins; a pipeline of successes is still a success.
    assert (await _call(ctx, "bash", command="exit 3 | exit 4 | true")).metadata["exit_code"] == 4
    assert await _ok(ctx, "bash", command="echo ok | tail -1") == "ok"
    # Only the tool's own shell has the option: a script it starts keeps its own semantics.
    assert await _ok(ctx, "bash", command="sh -c 'false | cat'; bash -c 'false | cat'") == (
        "[no output]"
    )

    cut = await _call(ctx, "bash", command="seq 1 1000000 | head -n 1")
    assert cut.metadata["exit_code"] == 141
    assert cut.content.startswith("[exit 141]\n[141 = a command in a pipeline was stopped")
    assert cut.content.endswith("\n1")


async def test_bash_pipefail_holds_for_background_jobs_and_timeouts(ctx: ToolContext) -> None:
    job = await _call(ctx, "bash", command="false | tail -1", run_in_background=True)
    status = await ctx.backend.wait_job(JobId(job.metadata["job_id"]), 20)
    assert (status.state, status.exit_code) == (JobState.EXITED, 1)

    slow = await _call(ctx, "bash", command="(echo up; sleep 32.9) | tail -1", timeout_s=1)
    assert slow.is_error
    assert slow.metadata["timed_out"] is True
    assert "[exit" not in slow.content
    assert await _sh(ctx, "pgrep -f 'sleep 32[.]9' || true") == ""


async def test_bash_has_the_common_command_line_tools(ctx: ToolContext) -> None:
    tools = "xxd file tree less bc zip unzip sqlite3 ps pkill killall lsof patch rsync"
    missing = await _ok(
        ctx, "bash", command=f"for t in {tools}; do command -v $t >/dev/null || echo $t; done"
    )
    assert missing == "[no output]"
    assert await _ok(ctx, "bash", command="printf 'AB' | xxd -p; echo '6*7' | bc") == "4142\n42"
    assert await _ok(ctx, "bash", command="sqlite3 :memory: 'select 1+1'") == "2"
    assert "ELF" in await _ok(ctx, "bash", command="file -bL /bin/bash")


async def test_bash_timeout_kills_the_command(ctx: ToolContext) -> None:
    result = await _call(ctx, "bash", command="echo started; sleep 31.7; echo done", timeout_s=1)
    assert result.is_error
    assert result.metadata["timed_out"] is True
    assert result.content.startswith("started\n[timed out after 1 s")
    assert "done" not in result.content
    assert await _sh(ctx, "pgrep -f 'sleep 31[.]7' || true") == ""


async def test_bash_background_job_can_be_followed_with_read(ctx: ToolContext) -> None:
    result = await _call(
        ctx, "bash", command="echo first; sleep 0.3; echo last; exit 4", run_in_background=True
    )
    assert not result.is_error
    job_id = JobId(result.metadata["job_id"])
    assert f"Started background job {job_id}." in result.content

    status = await ctx.backend.wait_job(job_id, 20)
    assert (status.state, status.exit_code) == (JobState.EXITED, 4)
    assert await _ok(ctx, "read", path=result.metadata["output_path"]) == "1\tfirst\n2\tlast"
    assert await _ok(ctx, "read", path=f".agent/jobs/{job_id}/exit_code") == "1\t4"


# --- write, read, edit --------------------------------------------------------------


async def test_read_pages_through_a_dense_file_without_losing_a_line(ctx: ToolContext) -> None:
    await _sh(ctx, "mkdir -p dense && seq 100000001 100000400 | paste -d' ' - - - - > dense/n.txt")
    budget = ctx.limits.read_page_tokens
    seen: list[str] = []
    offset = 1
    while True:
        page = await _call(ctx, "read", path="dense/n.txt", offset=offset)
        assert estimate_output_tokens(page.content) <= budget
        lines = page.content.split("\n")
        if page.metadata["complete"]:
            seen += lines
            break
        offset = page.metadata["end_line"] + 1
        assert lines[-1].endswith(f"; continue with offset={offset}]")
        seen += lines[:-1]
    assert offset > 1
    assert "\n".join(line.split("\t", 1)[1] for line in seen) + "\n" == await _sh(
        ctx, "cat dense/n.txt"
    )


async def test_write_read_edit_round_trip(ctx: ToolContext) -> None:
    source = "def add(a, b):\n    return a - b\n\n\nprint(add(2, 3))\n"
    created = await _ok(ctx, "write", path="rt/pkg/calc.py", content=source)
    assert created == "Created rt/pkg/calc.py: 5 lines, 51 bytes."
    assert await _ok(ctx, "read", path="/workspace/rt/pkg/calc.py") == (
        "1\tdef add(a, b):\n2\t    return a - b\n3\t\n4\t\n5\tprint(add(2, 3))"
    )
    assert await _ok(ctx, "read", path="rt/pkg/calc.py", offset=2, limit=1) == (
        "2\t    return a - b\n[lines 2-2 of 5; continue with offset=3]"
    )

    edited = await _ok(
        ctx, "edit", path="rt/pkg/calc.py", old_text="return a - b", new_text="return a + b"
    )
    assert edited.startswith("Edited rt/pkg/calc.py (1 replacement).\n--- a/rt/pkg/calc.py")
    assert "-    return a - b\n+    return a + b" in edited
    assert await _ok(ctx, "bash", command="python3 rt/pkg/calc.py") == "5"

    again = await _ok(ctx, "write", path="rt/pkg/calc.py", content="print('new')\n")
    assert again == "Overwrote rt/pkg/calc.py: 1 lines, 13 bytes."
    assert await _sh(ctx, "cat rt/pkg/calc.py") == "print('new')\n"


async def test_edit_errors_and_the_write_suggestion(ctx: ToolContext) -> None:
    await _ok(
        ctx, "write", path="ee/Makefile", content="all:\n\tcc main.c\n\nclean:\n\trm -f a.out\n"
    )
    spaces = await _call(ctx, "edit", path="ee/Makefile", old_text="    cc main.c", new_text="x")
    assert spaces.is_error
    assert "the file indents with tabs, old_text does not" in spaces.content
    assert "2\t\tcc main.c" in spaces.content
    assert "failed edit number" not in spaces.content

    await _ok(ctx, "write", path="ee/dup.txt", content="x = 1\ny = 2\nx = 1\n")
    twice = await _call(ctx, "edit", path="ee/dup.txt", old_text="x = 1", new_text="x = 9")
    assert "occurs 2 times in ee/dup.txt (starting at lines 1, 3)" in twice.content
    second = await _call(ctx, "edit", path="ee/dup.txt", old_text="z = 0", new_text="z = 1")
    assert "This is failed edit number 2 in a row on ee/dup.txt" in second.content

    await _ok(ctx, "edit", path="ee/dup.txt", old_text="x = 1", new_text="x = 9", replace_all=True)
    assert await _sh(ctx, "cat ee/dup.txt") == "x = 9\ny = 2\nx = 9\n"


async def test_edit_keeps_mode_line_endings_and_bom(ctx: ToolContext) -> None:
    await ctx.backend.put_file("keep/run.sh", b"#!/bin/sh\necho old\n")
    await _sh(ctx, "chmod 750 keep/run.sh")
    await _ok(ctx, "edit", path="keep/run.sh", old_text="old", new_text="new")
    assert await _sh(ctx, "stat -c %a keep/run.sh && ./keep/run.sh") == "750\nnew\n"
    await _ok(ctx, "write", path="keep/run.sh", content="#!/bin/sh\necho newer\n")
    assert await _sh(ctx, "stat -c %a keep/run.sh && ./keep/run.sh") == "750\nnewer\n"

    await ctx.backend.put_file("keep/win.txt", b"\xef\xbb\xbfone\r\ntwo\r\n")
    assert await _ok(ctx, "read", path="keep/win.txt") == "1\tone\n2\ttwo"
    await _ok(ctx, "edit", path="keep/win.txt", old_text="one\ntwo", new_text="one\n1.5\ntwo")
    assert await ctx.backend.get_file("keep/win.txt") == b"\xef\xbb\xbfone\r\n1.5\r\ntwo\r\n"


async def test_awkward_file_names(ctx: ToolContext) -> None:
    for name in ("odd/-rf", "odd/two words.txt", "odd/café.txt", "odd/a'b\"c.txt"):
        await _ok(ctx, "write", path=name, content="alpha\n")
        await _ok(ctx, "edit", path=name, old_text="alpha", new_text="beta")
        assert await _ok(ctx, "read", path=name) == "1\tbeta"
    listed = await _ok(ctx, "glob", pattern="*", path="odd")
    assert sorted(listed.split("\n")) == sorted(
        ["odd/-rf", "odd/two words.txt", "odd/café.txt", "odd/a'b\"c.txt"]
    )
    assert await _ok(ctx, "grep", pattern="beta", path="odd/-rf", output_mode="content") == (
        "odd/-rf:1:beta"
    )


async def test_read_refuses_what_it_cannot_show(ctx: ToolContext) -> None:
    await _sh(
        ctx, "mkdir -p bin && head -c 300 /dev/urandom > bin/blob && printf '\\0\\1' >> bin/blob"
    )
    await _sh(ctx, "cp bin/blob bin/shot.png")
    binary = await _call(ctx, "read", path="bin/blob")
    assert binary.metadata["error_kind"] == ERROR_UNSUPPORTED
    assert "is a binary file (302 bytes)" in binary.content
    image = await _call(ctx, "read", path="bin/shot.png")
    assert "is an image" in image.content
    directory = await _call(ctx, "read", path="bin")
    assert directory.metadata["error_kind"] == ERROR_NOT_FOUND
    assert "bin is a directory" in directory.content
    missing = await _call(ctx, "read", path="bin/none.txt")
    assert missing.content.startswith("File not found: bin/none.txt.")
    assert all(r.is_error for r in (binary, image, directory, missing))


# --- workspace boundary -------------------------------------------------------------


async def test_paths_outside_the_workspace_are_refused(ctx: ToolContext) -> None:
    for tool, args in (
        ("read", {"path": "/etc/passwd"}),
        ("read", {"path": "../../etc/passwd"}),
        ("write", {"path": "/tmp/x", "content": "x"}),
        ("edit", {"path": "/etc/hosts", "old_text": "a", "new_text": "b"}),
        ("grep", {"pattern": "root", "path": "/etc"}),
        ("glob", {"pattern": "*", "path": "/"}),
        ("glob", {"pattern": "/etc/*"}),
    ):
        result = await _call(ctx, tool, **args)
        assert result.is_error, (tool, args)
        assert result.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE, (tool, args)
    assert await _sh(ctx, "ls /tmp/x 2>/dev/null || echo absent") == "absent\n"


async def test_symbolic_links_cannot_lead_out_of_the_workspace(ctx: ToolContext) -> None:
    made = await ctx.backend.run(
        "mkdir -p ln/real && echo inside > ln/real/f.txt && ln -s /etc ln/etc "
        "&& ln -s /tmp/escaped.txt ln/new && ln -s real ln/alias && ln -s ../ln/alias ln/hop"
    )
    if not made.ok:
        pytest.skip(f"cannot create symbolic links in this workspace: {made.stderr_text}")

    for tool, args in (
        ("read", {"path": "ln/etc/passwd"}),
        ("edit", {"path": "ln/etc/hosts", "old_text": "localhost", "new_text": "x"}),
        ("write", {"path": "ln/etc/atrox-test", "content": "x"}),
        ("write", {"path": "ln/new", "content": "x"}),  # dangling link to outside
        ("grep", {"pattern": "root", "path": "ln/etc"}),
        ("glob", {"pattern": "*", "path": "ln/etc"}),
    ):
        result = await _call(ctx, tool, **args)
        assert result.is_error, (tool, args)
        assert result.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE, (tool, args)
        assert "symbolic link" in result.content
    assert await _sh(ctx, "ls /tmp/escaped.txt 2>/dev/null || echo absent") == "absent\n"

    # Links that stay inside work, and writes land on the real file.
    assert await _ok(ctx, "read", path="ln/hop/f.txt") == "1\tinside"
    await _ok(ctx, "edit", path="ln/alias/f.txt", old_text="inside", new_text="changed")
    assert await _sh(ctx, "cat ln/real/f.txt && test -L ln/alias && echo link") == "changed\nlink\n"
    # Searching does not follow links found on the way.
    assert "passwd" not in await _ok(ctx, "glob", pattern="**/passwd", path="ln")


# --- grep, glob ---------------------------------------------------------------------


async def test_grep_modes_filters_and_exclusions(ctx: ToolContext) -> None:
    await _sh(
        ctx,
        "mkdir -p gs/src gs/.github gs/.git gs/.agent/logs gs/build && cd gs "
        "&& printf 'import os\\nNEEDLE = 1\\n' > src/a.py "
        "&& printf 'needle lower\\nNEEDLE again\\n' > src/b.txt "
        "&& echo 'NEEDLE: ci' > .github/ci.yml && echo NEEDLE > .git/config "
        "&& echo NEEDLE > .agent/logs/1.log && echo NEEDLE > build/out.js",
    )
    assert await _ok(ctx, "grep", pattern="NEEDLE", path="gs") == (
        "gs/.github/ci.yml\ngs/build/out.js\ngs/src/a.py\ngs/src/b.txt"
    )
    assert await _ok(
        ctx, "grep", pattern="needle", path="gs/src", output_mode="content", ignore_case=True
    ) == ("gs/src/a.py:2:NEEDLE = 1\ngs/src/b.txt:1:needle lower\ngs/src/b.txt:2:NEEDLE again")
    assert await _ok(
        ctx, "grep", pattern="(?i)needle", path="gs", glob="*.txt", output_mode="count"
    ) == ("gs/src/b.txt:2\n[2 matching lines in 1 files]")
    assert await _ok(ctx, "grep", pattern="NEEDLE", path="gs/.agent") == "gs/.agent/logs/1.log"
    assert (
        await _ok(ctx, "grep", pattern="NEEDLE", path="gs", glob=".git/**") == "No matches found."
    )
    assert await _ok(ctx, "grep", pattern="NEEDLE", path="gs", output_mode="content", limit=1) == (
        "gs/.github/ci.yml:1:NEEDLE: ci\n"
        "[3 more result lines not shown; narrow the pattern or path, add a glob, or raise limit]"
    )
    assert await _ok(ctx, "grep", pattern="no such thing", path="gs") == "No matches found."
    assert await _ok(ctx, "grep", pattern="-NEEDLE", path="gs") == "No matches found."

    bad = await _call(ctx, "grep", pattern="NEEDLE(", path="gs")
    assert bad.is_error
    assert "regex parse error" in bad.content

    # .gitignore is honoured although the workspace is not a git repository.
    await _sh(ctx, "cd gs && rm -rf .git && echo 'build/' > .gitignore")
    assert await _ok(ctx, "grep", pattern="NEEDLE", path="gs") == (
        "gs/.github/ci.yml\ngs/src/a.py\ngs/src/b.txt"
    )
    assert "gs/build/out.js" not in await _ok(ctx, "glob", pattern="**/*.js", path="gs")


async def test_grep_from_the_workspace_root(ctx: ToolContext) -> None:
    await _ok(ctx, "write", path="rootgrep-unique.txt", content="zq9-marker\n")
    assert await _ok(ctx, "grep", pattern="zq9-marker") == "rootgrep-unique.txt"
    assert await _ok(ctx, "grep", pattern="zq9-marker", output_mode="content") == (
        "rootgrep-unique.txt:1:zq9-marker"
    )


async def test_glob_sorts_by_modification_time(ctx: ToolContext) -> None:
    await _sh(
        ctx,
        "mkdir -p gl/src/deep gl/.agent && cd gl "
        "&& touch -d '2026-01-01 00:00:00' src/old.py "
        "&& touch -d '2026-01-03 00:00:00' src/deep/new.py "
        "&& touch -d '2026-01-02 00:00:00' mid.py "
        "&& touch -d '2026-01-04 00:00:00' notes.md .agent/state.py",
    )
    assert await _ok(ctx, "glob", pattern="*.py", path="gl") == (
        "gl/src/deep/new.py\ngl/mid.py\ngl/src/old.py"
    )
    assert await _ok(ctx, "glob", pattern="gl/src/*.py") == "gl/src/old.py"
    assert await _ok(ctx, "glob", pattern="/workspace/gl/src/**/*.py") == (
        "gl/src/deep/new.py\ngl/src/old.py"
    )
    assert await _ok(ctx, "glob", pattern="deep/*.py", path="gl/src") == "gl/src/deep/new.py"
    assert await _ok(ctx, "glob", pattern="*.{md,rs}", path="gl") == "gl/notes.md"
    assert await _ok(ctx, "glob", pattern="*.py", path="gl/.agent") == "gl/.agent/state.py"
    assert await _ok(ctx, "glob", pattern="*.zzz", path="gl") == "No files found."

    not_dir = await _call(ctx, "glob", pattern="*", path="gl/mid.py")
    assert not_dir.content == "Not a directory: gl/mid.py"
    bad = await _call(ctx, "glob", pattern="[", path="gl")
    assert bad.is_error
    assert bad.content.startswith("glob failed:")


# --- todo ---------------------------------------------------------------------------


async def test_todo_is_stored_in_the_workspace(ctx: ToolContext, config: SandboxConfig) -> None:
    rendered = await _ok(
        ctx,
        "todo",
        todos=[
            {"content": "Reproduce the bug", "status": "completed"},
            {"content": "Fix it", "status": "in_progress"},
            {"content": "Run the tests", "status": "pending"},
        ],
    )
    assert rendered == (
        "Todos (1/3 completed):\n[x] 1. Reproduce the bug\n[>] 2. Fix it\n[ ] 3. Run the tests"
    )
    stored = json.loads(await _sh(ctx, f"cat {TODO_FILE}"))
    assert stored["version"] == 1
    assert [item["status"] for item in stored["todos"]] == ["completed", "in_progress", "pending"]
    assert config.workspace is not None
    assert json.loads((config.workspace / TODO_FILE).read_text(encoding="utf-8")) == stored

    refused = await _call(
        ctx,
        "todo",
        todos=[
            {"content": "a", "status": "in_progress"},
            {"content": "b", "status": "in_progress"},
        ],
    )
    assert refused.is_error
    assert json.loads(await _sh(ctx, f"cat {TODO_FILE}")) == stored


async def test_grep_keeps_lines_with_form_feeds_whole(ctx: ToolContext) -> None:
    await _sh(ctx, "mkdir -p ff && printf 'hit one\\fhit two\\nlast hit\\n' > ff/ff.txt")
    assert await _ok(ctx, "grep", pattern="hit", path="ff", output_mode="content") == (
        "ff/ff.txt:1:hit one\x0chit two\nff/ff.txt:2:last hit"
    )


# --- review regressions -------------------------------------------------------------


async def test_malformed_paths_create_nothing(ctx: ToolContext) -> None:
    await _sh(ctx, "mkdir -p junk")
    for bad in ("junk\\win.py", "C:\\junk\\a.txt", "junk/nl.txt\n", " junk/sp.txt", "~/junk.txt"):
        result = await _call(ctx, "write", path=bad, content="x")
        assert result.is_error, bad
        assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS, bad
    assert (
        await _sh(ctx, "ls -A junk; ls -A | grep -c -e '^~' -e junk.txt -e 'C:' || true") == "0\n"
    )


async def test_file_system_refusals_are_io_errors(ctx: ToolContext) -> None:
    await _ok(ctx, "write", path="io/s.txt", content="plain\n")
    child = await _call(ctx, "write", path="io/s.txt/child.txt", content="x")
    assert child.is_error
    assert child.metadata["error_kind"] == ERROR_IO
    assert child.content.startswith("Cannot write io/s.txt/child.txt: ")
    assert await _ok(ctx, "read", path="io/s.txt") == "1\tplain"


async def test_overlapping_edits_all_land(ctx: ToolContext) -> None:
    words = ["alpha", "beta", "gamma", "delta"]
    await _ok(ctx, "write", path="conc/c.txt", content="".join(f"{word}\n" for word in words))
    results = await asyncio.gather(
        *(
            _call(ctx, "edit", path="conc/c.txt", old_text=word, new_text=word.upper())
            for word in words
        )
    )
    assert [r.is_error for r in results] == [False] * 4
    assert await _sh(ctx, "cat conc/c.txt") == "ALPHA\nBETA\nGAMMA\nDELTA\n"


async def test_invalid_unicode_is_refused_before_anything_runs(ctx: ToolContext) -> None:
    broken = "a " + chr(0xD83D) + " b"
    todo = await _call(ctx, "todo", todos=[{"content": broken, "status": "pending"}])
    written = await _call(ctx, "write", path="uni/" + chr(0xD83D) + ".txt", content="x")
    for result in (todo, written):
        assert result.is_error
        assert result.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS
        assert "broken character" in result.content
    # `ls` fails (no such directory), and with pipefail so would a pipeline through it.
    assert await _sh(ctx, "{ ls uni 2>/dev/null || true; } | wc -l") == "0\n"
