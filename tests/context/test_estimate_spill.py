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


def test_file_sink_replaces_an_earlier_output_with_the_same_id(tmp_path: Path) -> None:
    sink = FileOutputSink(tmp_path)
    assert sink.write("call-1", b"first") == sink.write("call-1", b"second")
    assert (tmp_path / DEFAULT_SPILL_DIR / "call-1.log").read_bytes() == b"second"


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
