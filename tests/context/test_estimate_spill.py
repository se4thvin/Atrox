from pathlib import Path

import pytest

from atrox import context
from atrox.context import (
    DEFAULT_SPILL_DIR,
    FileOutputSink,
    MemoryOutputSink,
    OutputSink,
    estimate_output_tokens,
    lexical_token_count,
)
from atrox.providers import estimate_text_tokens

# --- token estimates ----------------------------------------------------------------


def test_empty_text_is_zero_tokens() -> None:
    assert lexical_token_count("") == 0
    assert estimate_output_tokens("") == 0


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("1234567890", 10),  # every digit is a token
        ("a3f9c2e1", 8),  # and so is every character of a digest
        ("hello", 2),  # letters: one token per four
        ("hello world", 4),
        ("of 12", 4),  # a space before a digit does not join it
        ("x = y", 3),  # single spaces are free, punctuation is one each
        ("=" * 80, 10),  # a run of one symbol: one per eight
        ("a.b/c", 5),
        ("        indented", 3),  # a run of spaces is one token
        ("a\nb\tc", 5),
        ("你好", 2),
        ("🚀", 3),
        ("━" * 40, 40),
    ],
)
def test_lexical_count(text: str, tokens: int) -> None:
    assert lexical_token_count(text) == tokens


def test_lexical_count_is_additive_over_lines() -> None:
    lines = ["Get:12 http://archive.ubuntu.com jammy/main [123 kB]", "", "  ==== 50% ====", "🚀 ok"]
    whole = lexical_token_count("\n".join(lines))
    assert whole == sum(lexical_token_count(line) for line in lines) + len(lines) - 1


@pytest.mark.parametrize(
    "text",
    [
        "The quick brown fox jumps over the lazy dog. " * 20,
        "2026-11-28T14:03:22.123456Z INFO request_id=8f14e45f-ceea-467f-9a36 took 12.5ms\n" * 20,
        "/usr/lib/python3/dist-packages/pip/_internal/operations/install/wheel.py\n" * 20,
        "你好世界" * 50,
        "\N{REPLACEMENT CHARACTER}" * 100,
    ],
)
def test_estimate_is_never_below_the_provider_estimate(text: str) -> None:
    assert estimate_output_tokens(text) >= estimate_text_tokens(text)
    assert estimate_output_tokens(text) >= lexical_token_count(text)


def test_estimate_does_not_undercount_digit_heavy_logs() -> None:
    # Measured with a Qwen3 tokenizer: 20 of these lines are 1359 tokens; the
    # provider estimate (bytes / 3.2) says 582.
    log = "2026-11-28T14:03:22.123456Z INFO request_id=8f14e45f-ceea-467f-9a36-dedd4bea2543"
    log += " took 12.5ms\n"
    assert estimate_text_tokens(log * 20) < 1359 <= estimate_output_tokens(log * 20)
    # 400 digits are 400 tokens.
    assert estimate_output_tokens("1234567890" * 40) == 400


# --- sinks --------------------------------------------------------------------------


def test_file_sink_writes_raw_bytes_under_the_workspace(tmp_path: Path) -> None:
    sink: OutputSink = FileOutputSink(tmp_path)
    data = b"\x1b[31mraw\x1b[0m\r\n\xff\x00 bytes"
    path = sink.write("01JDK2Z9QXABCDEF", data)
    assert path == ".agent/logs/out/01JDK2Z9QXABCDEF.log"
    written = tmp_path / ".agent" / "logs" / "out" / "01JDK2Z9QXABCDEF.log"
    assert written.read_bytes() == data
    assert [entry.name for entry in written.parent.iterdir()] == ["01JDK2Z9QXABCDEF.log"]


def test_file_sink_directory_and_shown_directory(tmp_path: Path) -> None:
    sink = FileOutputSink(tmp_path, directory="logs/tool", shown_directory="/workspace/logs/tool")
    assert sink.write("a.b_c-1", b"x") == "/workspace/logs/tool/a.b_c-1.log"
    assert (tmp_path / "logs" / "tool" / "a.b_c-1.log").read_bytes() == b"x"
    assert FileOutputSink(tmp_path, directory="out").write("id", b"") == "out/id.log"


@pytest.mark.parametrize(
    "output_id", ["", "../escape", "a/b", "a\\b", ".hidden", "with space", "nul\x00", "x" * 129]
)
def test_file_sink_rejects_unsafe_ids(tmp_path: Path, output_id: str) -> None:
    with pytest.raises(ValueError, match="not a safe file name"):
        FileOutputSink(tmp_path).write(output_id, b"data")
    assert not (tmp_path / ".agent").exists()


@pytest.mark.parametrize("directory", ["/abs/olute", "../outside", "logs/../../outside"])
def test_file_sink_rejects_directories_outside_the_root(tmp_path: Path, directory: str) -> None:
    with pytest.raises(ValueError, match="relative to the root"):
        FileOutputSink(tmp_path, directory=directory)


def test_file_sink_reports_an_unwritable_target(tmp_path: Path) -> None:
    (tmp_path / ".agent").write_text("a file where the directory should be", encoding="utf-8")
    with pytest.raises(OSError, match=r"\.agent"):
        FileOutputSink(tmp_path).write("id", b"data")


def test_memory_sink_keeps_outputs_by_path() -> None:
    sink = MemoryOutputSink()
    path = sink.write("id-1", b"one")
    assert path == ".agent/logs/out/id-1.log"
    assert sink.outputs == {path: b"one"}
    sink.outputs.clear()
    assert sink.outputs == {path: b"one"}
    assert MemoryOutputSink("/tmp/out").write("x", b"") == "/tmp/out/x.log"


def test_public_api_is_exported() -> None:
    assert set(context.__all__) >= {
        "FileOutputSink",
        "MemoryOutputSink",
        "OutputLimits",
        "OutputPipeline",
        "OutputSink",
        "ProcessedOutput",
        "TokenEstimator",
        "estimate_output_tokens",
    }
    assert all(hasattr(context, name) for name in context.__all__)


# --- paths and ids that must not leave the root, on any platform ---------------------


@pytest.mark.parametrize(
    "directory",
    [
        "C:\\x",  # drive-absolute
        "C:/x",
        "C:x",  # drive-relative
        "\\abs",  # rooted on the current drive
        "\\\\srv\\share\\q",  # UNC
        "//srv/share/q",
        "a\\..\\..\\b",  # leaves the root with Windows separators
        "a/../../b",
        "..",
        "logs\\out",  # a backslash is never a separator here
    ],
)
def test_file_sink_rejects_windows_and_posix_escapes(tmp_path: Path, directory: str) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    with pytest.raises(ValueError, match="relative to the root"):
        FileOutputSink(root, directory=directory)
    assert list(tmp_path.iterdir()) == [root]
    assert list(root.iterdir()) == []


@pytest.mark.parametrize(
    "output_id",
    [
        "C:\\x",
        "C:x",
        "\\abs",
        "/abs",
        "\\\\srv\\share\\q",
        "//srv/share/q",
        "a\\..\\..\\b",
        "a/../../b",
        "..",
        "..\\up",
        "NUL",
        "con",
        "COM1.txt",
        "lpt9",
    ],
)
def test_sinks_reject_ids_that_are_not_plain_file_names(tmp_path: Path, output_id: str) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    for sink in (FileOutputSink(root), MemoryOutputSink()):
        with pytest.raises(ValueError, match="not a safe file name"):
            sink.write(output_id, b"data")
    assert list(tmp_path.iterdir()) == [root]
    assert list(root.iterdir()) == []


def test_file_sink_stays_inside_a_root_given_relatively_or_through_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "workspace").mkdir()
    monkeypatch.chdir(tmp_path)
    sink = FileOutputSink(Path("workspace"))
    assert sink.write("id", b"data") == ".agent/logs/out/id.log"
    assert (tmp_path / "workspace" / ".agent" / "logs" / "out" / "id.log").read_bytes() == b"data"


def test_file_sink_refuses_a_directory_that_is_a_link_out_of_the_root(tmp_path: Path) -> None:
    root = tmp_path / "workspace"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    try:
        (root / "logs").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(ValueError, match="relative to the root"):
        FileOutputSink(root, directory="logs/out")
    # A link that appears after the sink was created is caught on write.
    sink = FileOutputSink(root, directory="later/out")
    (root / "later").symlink_to(outside, target_is_directory=True)
    with pytest.raises(PermissionError, match="leaves the workspace"):
        sink.write("id", b"data")
    assert list(outside.iterdir()) == []


# --- ids are never reused for another output ------------------------------------------


def test_file_sink_refuses_to_replace_a_different_output(tmp_path: Path) -> None:
    sink = FileOutputSink(tmp_path)
    path = sink.write("call_0", b"first")
    # The same output again (a replay) is fine and changes nothing.
    assert sink.write("call_0", b"first") == path
    with pytest.raises(FileExistsError, match="already stored under this id"):
        sink.write("call_0", b"other")
    with pytest.raises(FileExistsError, match="already stored under this id"):
        sink.write("call_0", b"a longer second output")
    assert (tmp_path / DEFAULT_SPILL_DIR / "call_0.log").read_bytes() == b"first"
    assert [entry.name for entry in (tmp_path / DEFAULT_SPILL_DIR).iterdir()] == ["call_0.log"]


def test_ids_that_differ_only_in_case_do_not_overwrite_each_other(tmp_path: Path) -> None:
    sink = FileOutputSink(tmp_path)
    sink.write("call_1", b"lower")
    directory = tmp_path / DEFAULT_SPILL_DIR
    if (directory / "CALL_1.log").exists():  # case-insensitive file system
        with pytest.raises(FileExistsError):
            sink.write("CALL_1", b"upper")
    else:
        assert sink.write("CALL_1", b"upper") == ".agent/logs/out/CALL_1.log"
    assert (directory / "call_1.log").read_bytes() == b"lower"
    # The memory sink behaves like the stricter file system everywhere.
    memory = MemoryOutputSink()
    memory.write("call_1", b"lower")
    with pytest.raises(FileExistsError):
        memory.write("CALL_1", b"upper")
    assert memory.write("call_1", b"lower") == ".agent/logs/out/call_1.log"
    assert memory.outputs == {".agent/logs/out/call_1.log": b"lower"}
