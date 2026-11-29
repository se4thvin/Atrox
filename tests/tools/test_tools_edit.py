"""The edit tool: exact replacement, helpful mismatch errors, encodings."""

import asyncio
import codecs

import pytest

from atrox.core import FakeClock
from atrox.tools import (
    ERROR_INVALID_ARGUMENTS,
    ERROR_MULTIPLE_MATCHES,
    ERROR_NO_MATCH,
    ERROR_NOT_FOUND,
    ERROR_OUTSIDE_WORKSPACE,
    ERROR_UNSUPPORTED,
    EditTool,
    ToolContext,
    ToolLimits,
    WriteTool,
)
from atrox.tools.testing import FakeSandbox

pytest_plugins = ("tool_fixtures",)

SOURCE = """\
import os


def area(width, height):
    return width * height


def perimeter(width, height):
    return 2 * (width + height)
"""


async def _edit(
    ctx: ToolContext, path: str, old: str, new: str, **more: object
) -> tuple[str, bool]:
    result = await EditTool().run({"path": path, "old_text": old, "new_text": new, **more}, ctx)
    return result.content, result.is_error


async def test_replaces_a_unique_match_and_shows_a_diff(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("geo.py", SOURCE)
    result = await EditTool().run(
        {
            "path": "geo.py",
            "old_text": "    return width * height\n",
            "new_text": "    # square units\n    return width * height\n",
        },
        ctx,
    )
    assert not result.is_error
    assert result.metadata == {"path": "geo.py", "replacements": 1}
    assert result.content == (
        "Edited geo.py (1 replacement).\n"
        "--- a/geo.py\n"
        "+++ b/geo.py\n"
        "@@ -3,4 +3,5 @@\n"
        " \n"
        " def area(width, height):\n"
        "+    # square units\n"
        "     return width * height\n"
        " "
    )
    assert sandbox.text("geo.py") == SOURCE.replace(
        "    return width * height\n", "    # square units\n    return width * height\n"
    )


async def test_diff_line_numbers_for_a_change_at_the_end(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("n.txt", "".join(f"line {n}\n" for n in range(1, 31)))
    content, _ = await _edit(ctx, "n.txt", "line 30", "LINE 30")
    assert content.splitlines()[3:] == [
        "@@ -28,3 +28,3 @@",
        " line 28",
        " line 29",
        "-line 30",
        "+LINE 30",
    ]


async def test_deleting_text(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    content, is_error = await _edit(ctx, "geo.py", "import os\n\n\n", "")
    assert not is_error
    assert sandbox.text("geo.py").startswith("def area")
    assert "-import os" in content


async def test_multiple_matches_need_replace_all(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    result = await EditTool().run(
        {"path": "geo.py", "old_text": "(width, height)", "new_text": "(w, h)"}, ctx
    )
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_MULTIPLE_MATCHES
    assert result.content == (
        "old_text occurs 2 times in geo.py (starting at lines 4, 8). Add neighbouring "
        "lines to old_text so it matches one place only, or set replace_all=true to "
        "change all of them."
    )
    assert sandbox.text("geo.py") == SOURCE

    result = await EditTool().run(
        {
            "path": "geo.py",
            "old_text": "(width, height)",
            "new_text": "(w, h)",
            "replace_all": True,
        },
        ctx,
    )
    assert not result.is_error
    assert result.content.startswith("Edited geo.py (2 replacements).\n--- a/geo.py")
    assert result.metadata["replacements"] == 2
    assert sandbox.text("geo.py").count("(w, h)") == 2


async def test_many_matches_list_only_the_first_lines(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("x.txt", "x = 1\n" * 14)
    content, _ = await _edit(ctx, "x.txt", "x = 1", "x = 2")
    assert (
        "occurs 14 times in x.txt (starting at lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...)" in content
    )


async def test_no_match_shows_the_closest_lines(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    result = await EditTool().run(
        {
            "path": "geo.py",
            "old_text": "def perimeter(w, height):\n    return 2 * (w + height)\n",
            "new_text": "pass\n",
        },
        ctx,
    )
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_NO_MATCH
    assert result.metadata["consecutive_failures"] == 1
    assert result.content == (
        "old_text was not found in geo.py; nothing was changed. Closest lines in the "
        "file (line number, tab, text):\n"
        "8\tdef perimeter(width, height):\n"
        "9\t    return 2 * (width + height)\n"
        "--\n"
        "4\tdef area(width, height):\n"
        "5\t    return width * height\n"
        "Copy old_text exactly from the file (without the line numbers)."
    )
    assert sandbox.text("geo.py") == SOURCE


async def test_no_match_and_nothing_similar(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    content, is_error = await _edit(ctx, "geo.py", "SELECT * FROM users;", "x")
    assert is_error
    assert "No similar line was found either" in content


async def test_whitespace_hint_tabs_versus_spaces(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("Makefile", "build:\n\tgcc -o app main.c\n\tstrip app\n")
    content, is_error = await _edit(
        ctx, "Makefile", "    gcc -o app main.c\n    strip app\n", "\tgcc -O2 -o app main.c\n"
    )
    assert is_error
    assert content == (
        "old_text was not found in Makefile; nothing was changed. It does match lines "
        "2-3 when leading/trailing whitespace is ignored: the file indents with tabs, "
        "old_text does not. The file has exactly:\n"
        "2\t\tgcc -o app main.c\n"
        "3\t\tstrip app"
    )


async def test_whitespace_hint_indentation_depth(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    content, _ = await _edit(ctx, "geo.py", "        return width * height\n", "    return 0\n")
    assert "It does match lines 5-5 when leading/trailing whitespace is ignored" in content
    assert "the indentation differs (file: 4 characters, old_text: 8)" in content
    assert content.endswith("5\t    return width * height")


async def test_whitespace_hint_trailing_spaces_and_blank_lines(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("t.txt", "alpha  \nbeta\n")
    content, _ = await _edit(ctx, "t.txt", "alpha\nbeta\n", "x")
    assert "trailing whitespace differs" in content

    sandbox.write("u.txt", "alpha\nbeta\n")
    content, _ = await _edit(ctx, "u.txt", "\n\nalpha\nbeta\n", "x")
    assert "blank lines or line breaks differ" in content


async def test_line_number_prefix_hint(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    content, is_error = await _edit(
        ctx, "geo.py", "4\tdef area(width, height):\n5\t    return width * height\n", "x"
    )
    assert is_error
    assert "old_text seems to include the line-number prefixes shown by read" in content


async def test_whitespace_only_old_text_and_empty_file(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("geo.py", SOURCE)
    content, _ = await _edit(ctx, "geo.py", "\t\t\n", "x")
    assert "old_text is only whitespace" in content
    sandbox.write("empty.py", "")
    content, _ = await _edit(ctx, "empty.py", "x", "y")
    assert content.endswith("The file is empty; use write to give it content.")


async def test_suggests_write_after_two_failures_in_a_row(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("geo.py", SOURCE)
    sandbox.write("other.py", SOURCE)
    hint = "This is failed edit number {} in a row on geo.py."
    edit = EditTool()

    first = await edit.run({"path": "geo.py", "old_text": "nope 1", "new_text": "x"}, ctx)
    assert "failed edit number" not in first.content
    # A failure on another file does not count for this one.
    other = await edit.run({"path": "other.py", "old_text": "nope", "new_text": "x"}, ctx)
    assert "failed edit number" not in other.content

    second = await edit.run({"path": "./geo.py", "old_text": "width", "new_text": "w"}, ctx)
    assert second.metadata["error_kind"] == ERROR_MULTIPLE_MATCHES
    assert second.metadata["consecutive_failures"] == 2
    assert hint.format(2) in second.content
    assert second.content.endswith("or replace the whole file with write.")

    third = await edit.run(
        {"path": "/workspace/geo.py", "old_text": "nope 3", "new_text": "x"}, ctx
    )
    assert hint.format(3) in third.content

    ok = await edit.run({"path": "geo.py", "old_text": "import os", "new_text": "import sys"}, ctx)
    assert not ok.is_error
    assert ctx.edit_failures.count("geo.py") == 0
    again = await edit.run({"path": "geo.py", "old_text": "nope 4", "new_text": "x"}, ctx)
    assert "failed edit number" not in again.content
    assert ctx.edit_failures.count("other.py") == 1


async def test_write_resets_the_failure_count(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    for _ in range(2):
        await _edit(ctx, "geo.py", "nope", "x")
    assert ctx.edit_failures.count("geo.py") == 2
    await WriteTool().run({"path": "geo.py", "content": "fresh\n"}, ctx)
    assert ctx.edit_failures.count("geo.py") == 0


async def test_hint_threshold_comes_from_the_limits(sandbox: FakeSandbox) -> None:
    ctx = ToolContext(
        backend=sandbox.backend, clock=FakeClock(), limits=ToolLimits(edit_failures_before_hint=1)
    )
    sandbox.write("geo.py", SOURCE)
    content, _ = await _edit(ctx, "geo.py", "nope", "x")
    assert "failed edit number 1 in a row" in content


async def test_crlf_files_keep_their_line_endings(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("win.txt", b"one\r\ntwo\r\nthree\r\n")
    content, is_error = await _edit(ctx, "win.txt", "one\ntwo\n", "one\n2\ntwo\n")
    assert not is_error
    assert sandbox.read("win.txt") == b"one\r\n2\r\ntwo\r\nthree\r\n"
    assert "+2" in content
    assert "\r" not in content

    # Text already given with CRLF is not doubled, and a single-line edit works too.
    await _edit(ctx, "win.txt", "two\r\nthree", "two\r\n3")
    await _edit(ctx, "win.txt", "one", "1\nuno")
    assert sandbox.read("win.txt") == b"1\r\nuno\r\n2\r\ntwo\r\n3\r\n"


async def test_lf_files_do_not_gain_carriage_returns(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("unix.txt", "one\ntwo\n")
    _, is_error = await _edit(ctx, "unix.txt", "one\r\ntwo\r\n", "1\r\n2\r\n")
    assert not is_error
    assert sandbox.read("unix.txt") == b"1\n2\n"


async def test_encodings_are_preserved(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("bom.cs", codecs.BOM_UTF8 + "int café = 1;\n".encode())
    await _edit(ctx, "bom.cs", "= 1", "= 2")
    assert sandbox.read("bom.cs") == codecs.BOM_UTF8 + "int café = 2;\n".encode()

    sandbox.write("wide.txt", codecs.BOM_UTF16_BE + "héllo\r\n".encode("utf-16-be"))
    await _edit(ctx, "wide.txt", "héllo", "bye 世")
    assert sandbox.read("wide.txt") == codecs.BOM_UTF16_BE + "bye 世\r\n".encode("utf-16-be")

    sandbox.write("legacy.txt", b"caf\xe9 = 1\n")
    await _edit(ctx, "legacy.txt", "= 1", "= 2")
    assert sandbox.read("legacy.txt") == b"caf\xe9 = 2\n"
    await _edit(ctx, "legacy.txt", "café", "thé")
    assert sandbox.read("legacy.txt") == b"th\xe9 = 2\n"

    result = await EditTool().run(
        {"path": "legacy.txt", "old_text": "= 2", "new_text": "= 世"}, ctx
    )
    assert result.is_error
    assert result.metadata["error_kind"] == ERROR_UNSUPPORTED
    assert "is not UTF-8" in result.content
    assert sandbox.read("legacy.txt") == b"th\xe9 = 2\n"


async def test_file_mode_is_kept(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("run.sh", "#!/bin/sh\necho old\n")
    sandbox.modes["/workspace/run.sh"] = 0o750
    await _edit(ctx, "run.sh", "old", "new")
    assert sandbox.backend.calls[-1].cmd == ("chmod", "750", "--", "./run.sh")
    assert sandbox.modes["/workspace/run.sh"] == 0o750


async def test_edit_through_a_link_changes_the_real_file(
    sandbox: FakeSandbox, ctx: ToolContext
) -> None:
    sandbox.write("real/cfg.ini", "a=1\n")
    sandbox.links["/workspace/cfg.ini"] = "/workspace/real/cfg.ini"
    content, is_error = await _edit(ctx, "cfg.ini", "a=1", "a=2")
    assert not is_error
    assert content.startswith("Edited cfg.ini (1 replacement).")
    assert dict(sandbox.backend.files) == {"/workspace/real/cfg.ini": b"a=2\n"}


async def test_long_diffs_are_cut(sandbox: FakeSandbox) -> None:
    ctx = ToolContext(
        backend=sandbox.backend, clock=FakeClock(), limits=ToolLimits(diff_max_lines=6)
    )
    sandbox.write("n.txt", "".join(f"v = {n}\n" for n in range(40)))
    content, _ = await _edit(ctx, "n.txt", "v = ", "value = ", replace_all=True)
    lines = content.splitlines()
    assert len(lines) == 8
    assert lines[-1] == "... (77 more diff lines)"


async def test_huge_changes_skip_the_diff(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("n.txt", "".join(f"v = {n}\n" for n in range(1500)))
    content, is_error = await _edit(ctx, "n.txt", "v = ", "w = ", replace_all=True)
    assert not is_error
    assert content == (
        "Edited n.txt (1500 replacements).\n(diff not shown: the change spans 1500 lines)"
    )


async def test_argument_errors(sandbox: FakeSandbox, ctx: ToolContext) -> None:
    sandbox.write("geo.py", SOURCE)
    sandbox.write("app.bin", b"\x00\x01")
    edit = EditTool()

    empty = await edit.run({"path": "geo.py", "old_text": "", "new_text": "x"}, ctx)
    assert empty.content.startswith("old_text is empty.")
    same = await edit.run({"path": "geo.py", "old_text": "os", "new_text": "os"}, ctx)
    assert same.content == "old_text and new_text are identical; nothing to change."
    assert {empty.metadata["error_kind"], same.metadata["error_kind"]} == {ERROR_INVALID_ARGUMENTS}

    missing = await edit.run({"path": "nope.py", "old_text": "a", "new_text": "b"}, ctx)
    assert missing.metadata["error_kind"] == ERROR_NOT_FOUND
    assert "create the file with write" in missing.content

    binary = await edit.run({"path": "app.bin", "old_text": "a", "new_text": "b"}, ctx)
    assert binary.metadata["error_kind"] == ERROR_UNSUPPORTED

    outside = await edit.run({"path": "/etc/hosts", "old_text": "a", "new_text": "b"}, ctx)
    assert outside.metadata["error_kind"] == ERROR_OUTSIDE_WORKSPACE

    assert all(r.is_error for r in (empty, same, missing, binary, outside))
    # None of these count as failed matches.
    assert ctx.edit_failures.count("geo.py") == 0
    assert sandbox.text("geo.py") == SOURCE


async def test_overlapping_edits_of_one_file_do_not_lose_an_update(
    sandbox: FakeSandbox, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox.write("conc.txt", "alpha\nbeta\ngamma\n")
    sandbox.links["/workspace/alias.txt"] = "/workspace/conc.txt"
    fetch = sandbox.backend.get_file

    async def slow_get_file(path: str) -> bytes:
        data = await fetch(path)
        await asyncio.sleep(0)  # let the other calls run between read and write
        await asyncio.sleep(0)
        return data

    monkeypatch.setattr(sandbox.backend, "get_file", slow_get_file)
    edit = EditTool()
    results = await asyncio.gather(
        edit.run({"path": "conc.txt", "old_text": "alpha", "new_text": "ALPHA"}, ctx),
        edit.run({"path": "./conc.txt", "old_text": "beta", "new_text": "BETA"}, ctx),
        # The same file through a link shares the lock: it is keyed by the real path.
        edit.run({"path": "alias.txt", "old_text": "gamma", "new_text": "GAMMA"}, ctx),
    )
    assert [r.is_error for r in results] == [False, False, False]
    assert sandbox.text("conc.txt") == "ALPHA\nBETA\nGAMMA\n"


async def test_a_write_waiting_for_an_edit_sees_the_file_it_created(
    sandbox: FakeSandbox, ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = sandbox.backend.put_file

    async def slow_put_file(path: str, data: bytes) -> None:
        await asyncio.sleep(0)
        await store(path, data)

    monkeypatch.setattr(sandbox.backend, "put_file", slow_put_file)
    first, second = await asyncio.gather(
        WriteTool().run({"path": "new.txt", "content": "one\n"}, ctx),
        WriteTool().run({"path": "new.txt", "content": "two\n"}, ctx),
    )
    assert first.content.startswith("Created new.txt")
    assert second.content.startswith("Overwrote new.txt")
    assert sandbox.text("new.txt") == "two\n"


def test_different_files_have_different_locks(ctx: ToolContext) -> None:
    locks = ctx.path_locks
    assert locks.lock("/workspace/a") is locks.lock("/workspace/a")
    assert locks.lock("/workspace/a") is not locks.lock("/workspace/b")
