"""The read and write tools."""

import codecs

import pytest

from atrox.core import FakeClock, SandboxError
from atrox.sandbox import ExecResult, HealthReport
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_IO,
    ERROR_NOT_FOUND,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_SANDBOX,
    ERROR_UNSUPPORTED,
    EditTool,
    ReadTool,
    ToolContext,
    ToolLimits,
    WriteTool,
)
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)

# --- read ---------------------------------------------------------------------------


async def test_read_numbers_the_lines(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("src/app.py", "import os\n\n\tprint(os.name)\n")
    result = await ReadTool().run({"path": "src/app.py"}, ctx)
    assert not result.is_error
    assert result.content == "1\timport os\n2\t\n3\t\tprint(os.name)"
    assert result.metadata == {
        "path": "src/app.py",
        "total_lines": 3,
        "start_line": 1,
        "end_line": 3,
        "complete": True,
    }


async def test_read_accepts_an_absolute_workspace_path(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("a.txt", "x")
    result = await ReadTool().run({"path": "/workspace/a.txt"}, ctx)
    assert result.content == "1\tx"


async def test_read_pages_with_offset_and_limit(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("n.txt", "".join(f"l{n}\n" for n in range(1, 11)))
    result = await ReadTool().run({"path": "n.txt", "offset": 4, "limit": 3}, ctx)
    assert result.content == "4\tl4\n5\tl5\n6\tl6\n[lines 4-6 of 10; continue with offset=7]"
    assert result.metadata["complete"] is False

    last = await ReadTool().run({"path": "n.txt", "offset": 9, "limit": 50}, ctx)
    assert last.content == "9\tl9\n10\tl10"

    # Offset 0 and negative offsets mean "from the top".
    top = await ReadTool().run({"path": "n.txt", "offset": 0, "limit": 1}, ctx)
    assert top.content.startswith("1\tl1\n")


async def test_read_default_limit(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("big.txt", "x\n" * 2500)
    result = await ReadTool().run({"path": "big.txt"}, ctx)
    lines = result.content.split("\n")
    assert len(lines) == 2001
    assert lines[-1] == "[lines 1-2000 of 2500; continue with offset=2001]"


async def test_read_cuts_long_lines(sandbox: FakeSandbox) -> None:
    ctx = ToolContext(
        backend=sandbox.backend, clock=FakeClock(), limits=ToolLimits(read_max_line_chars=10)
    )
    sandbox.write("min.js", "a" * 25 + "\nshort\n")
    result = await ReadTool().run({"path": "min.js"}, ctx)
    assert result.content == "1\taaaaaaaaaa... [line cut, 25 chars in total]\n2\tshort"


async def test_read_handles_crlf_and_other_encodings(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("crlf.txt", b"a\r\nb\r\n")
    assert (await ReadTool().run({"path": "crlf.txt"}, ctx)).content == "1\ta\n2\tb"
    sandbox.write("wide.txt", codecs.BOM_UTF16_LE + "hé\n".encode("utf-16-le"))
    assert (await ReadTool().run({"path": "wide.txt"}, ctx)).content == "1\thé"
    sandbox.write("latin.txt", b"caf\xe9\n")
    assert (await ReadTool().run({"path": "latin.txt"}, ctx)).content == "1\tcafé"
    sandbox.write("bom.txt", codecs.BOM_UTF8 + b"x\n")
    assert (await ReadTool().run({"path": "bom.txt"}, ctx)).content == "1\tx"


async def test_read_empty_file(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("empty.txt", "")
    result = await ReadTool().run({"path": "empty.txt"}, ctx)
    assert (result.content, result.is_error) == ("[empty.txt is empty]", False)


async def test_read_errors(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("src/a.py", "one\ntwo\n")
    sandbox.write("logo.PNG", b"\x89PNG\r\n\x1a\n\x00")
    sandbox.write("app.bin", b"\x7fELF\x00\x00\x01")
    read = ReadTool()

    past = await read.run({"path": "src/a.py", "offset": 3}, ctx)
    assert past.content == "offset 3 is past the end of src/a.py (2 lines)."
    assert past.metadata["error_kind"] == ERROR_INVALID_ARGUMENTS

    limit = await read.run({"path": "src/a.py", "limit": 0}, ctx)
    assert limit.content == "limit must be at least 1"

    missing = await read.run({"path": "src/b.py"}, ctx)
    assert missing.is_error
    assert missing.metadata["error_kind"] == ERROR_NOT_FOUND
    assert missing.content.startswith("File not found: src/b.py.")

    directory = await read.run({"path": "src"}, ctx)
    assert directory.metadata["error_kind"] == ERROR_NOT_FOUND
    assert directory.content.startswith("src is a directory, not a file.")

    image = await read.run({"path": "logo.PNG"}, ctx)
    assert image.metadata["error_kind"] == ERROR_UNSUPPORTED
    assert image.content == "logo.PNG is an image; images cannot be read by this tool."

    binary = await read.run({"path": "app.bin"}, ctx)
    assert binary.metadata["error_kind"] == ERROR_UNSUPPORTED
    assert binary.content.startswith("app.bin is a binary file (7 bytes), not text.")

    outside = await read.run({"path": "/etc/passwd"}, ctx)
    assert outside.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE
    assert "'/etc/passwd' is outside the workspace" in outside.content

    assert all(r.is_error for r in (past, limit, missing, directory, image, binary, outside))


async def test_read_refuses_a_link_out_of_the_workspace(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.links["/workspace/secrets"] = "/home/atrox/.ssh"
    result = await ReadTool().run({"path": "secrets/id_ed25519"}, ctx)
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE


async def test_read_refuses_a_file_over_the_size_limit(sandbox: FakeSandbox) -> None:
    ctx = ToolContext(
        backend=sandbox.backend,
        clock=FakeClock(),
        limits=ToolLimits(max_text_file_bytes=1024 * 1024),
    )
    sandbox.write("dump.sql", b"x" * (2 * 1024 * 1024))
    result = await ReadTool().run({"path": "dump.sql"}, ctx)
    assert result.metadata["error_kind"] == ERROR_UNSUPPORTED
    assert result.content.startswith("dump.sql is too large to load (2.0 MiB, limit 1 MiB).")
    assert len(sandbox.backend.calls) == 1  # only the path check; nothing was transferred


async def test_read_a_file_removed_after_the_check(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    # The path check still saw a file, but it is gone when it is fetched.
    probe = b"/workspace\0/workspace/gone.txt\0f\x00644 3\n"
    sandbox.backend.queue(ExecResult(exit_code=0, stdout=probe))
    result = await ReadTool().run({"path": "gone.txt"}, ctx)
    assert result.is_error
    assert result.content == "File not found: gone.txt."


# --- write --------------------------------------------------------------------------


async def test_write_creates_a_file(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    result = await WriteTool().run({"path": "pkg/deep/mod.py", "content": "a = 1\nb = 2\n"}, ctx)
    assert not result.is_error
    assert result.content == "Created pkg/deep/mod.py: 2 lines, 12 bytes."
    assert result.metadata == {
        "path": "pkg/deep/mod.py",
        "lines": 2,
        "bytes": 12,
        "created": True,
    }
    assert sandbox.text("pkg/deep/mod.py") == "a = 1\nb = 2\n"
    # A new file gets the sandbox's default mode: no chmod is run.
    assert [call.cmd[0] for call in sandbox.backend.calls] == ["sh"]


async def test_write_overwrites_and_keeps_the_mode(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("run.sh", "#!/bin/sh\nold\n")
    sandbox.modes["/workspace/run.sh"] = 0o755
    result = await WriteTool().run({"path": "run.sh", "content": "#!/bin/sh\necho hé"}, ctx)
    assert result.content == "Overwrote run.sh: 2 lines, 18 bytes."
    assert result.metadata["created"] is False
    assert sandbox.read("run.sh") == "#!/bin/sh\necho hé".encode()
    assert sandbox.backend.calls[-1].cmd == ("chmod", "755", "--", "./run.sh")


async def test_write_empty_content(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    result = await WriteTool().run({"path": "pkg/__init__.py", "content": ""}, ctx)
    assert result.content == "Created pkg/__init__.py: 0 lines, 0 bytes."
    assert sandbox.read("pkg/__init__.py") == b""


async def test_write_goes_to_the_real_path_behind_a_link(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.links["/workspace/current"] = "/workspace/releases/v2"
    await WriteTool().run({"path": "current/app.cfg", "content": "x"}, ctx)
    assert list(sandbox.backend.files) == ["/workspace/releases/v2/app.cfg"]


async def test_write_errors(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("src/a.py", "x")
    sandbox.links["/workspace/out"] = "/etc"
    write = WriteTool()

    directory = await write.run({"path": "src", "content": "x"}, ctx)
    assert directory.content == "src is a directory; give a file path."

    outside = await write.run({"path": "../x", "content": "x"}, ctx)
    assert outside.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE

    linked = await write.run({"path": "out/cron.d/job", "content": "x"}, ctx)
    assert linked.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE

    surrogate = await write.run({"path": "s.txt", "content": "bad \ud800"}, ctx)
    assert "not valid Unicode" in surrogate.content

    assert all(r.is_error for r in (directory, outside, linked, surrogate))
    assert list(sandbox.backend.files) == ["/workspace/src/a.py"]


@pytest.mark.parametrize("missing", ["path", "content"])
async def test_write_needs_both_arguments(ctx: ToolContext, missing: str) -> None:
    args = {"path": "a", "content": "b"}
    del args[missing]
    result = await WriteTool().run(args, ctx)
    assert result.content == f"Invalid arguments for write: missing required parameter `{missing}`"


async def test_special_files_are_refused(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    probe = ExecResult(exit_code=0, stdout=b"/workspace\0/workspace/pipe\0o\0")
    sandbox.backend.queue(probe, probe)
    written = await WriteTool().run({"path": "pipe", "content": "x"}, ctx)
    assert written.content == "pipe exists and is not a regular file."
    read = await ReadTool().run({"path": "pipe"}, ctx)
    assert read.content == "pipe is not a regular file."
    assert written.is_error
    assert read.is_error


async def _refuse(path: str, data: bytes = b"") -> bytes:
    raise SandboxError(f"writing {path} failed: mkdir: cannot create directory: Not a directory")


async def _down() -> HealthReport:
    return HealthReport(ok=False, backend="fake", detail="container is gone")


async def test_file_system_refusals_are_io_errors_not_sandbox_failures(
    sandbox: FakeSandbox, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox.write("s.txt", "a\n")
    monkeypatch.setattr(sandbox.backend, "put_file", _refuse)
    monkeypatch.setattr(sandbox.backend, "get_file", _refuse)

    written = await WriteTool().run({"path": "s.txt/child.txt", "content": "x"}, ctx)
    read = await ReadTool().run({"path": "s.txt"}, ctx)
    edited = await EditTool().run({"path": "s.txt", "old_text": "a", "new_text": "b"}, ctx)
    for result in (written, read, edited):
        assert result.is_error
        assert result.metadata["error_kind"] == ERROR_IO
        assert "Not a directory" in result.content
    assert written.content.startswith("Cannot write s.txt/child.txt: ")
    assert read.content.startswith("Cannot read s.txt: ")

    # The same failure with the sandbox down is a sandbox failure.
    monkeypatch.setattr(sandbox.backend, "health", _down)
    for result in (
        await WriteTool().run({"path": "t.txt", "content": "x"}, ctx),
        await ReadTool().run({"path": "s.txt"}, ctx),
    ):
        assert result.metadata["error_kind"] == ERROR_SANDBOX
        assert result.content.startswith("Sandbox error: writing ")


async def test_mode_that_cannot_be_restored_is_reported(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("run.sh", "old\n")
    sandbox.modes["/workspace/run.sh"] = 0o4755
    sandbox.backend.on(
        "chmod 755 -- ./run.sh", ExecResult(exit_code=1, stderr=b"chmod: Operation not permitted")
    )
    result = await WriteTool().run({"path": "run.sh", "content": "new\n"}, ctx)
    assert result.metadata["error_kind"] == ERROR_IO
    assert result.content == (
        "run.sh was written, but its mode 755 could not be restored: chmod: Operation not permitted"
    )
    assert sandbox.text("run.sh") == "new\n"
