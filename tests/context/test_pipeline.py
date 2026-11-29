import re
from pathlib import Path

import pytest

from atrox.context import (
    FileOutputSink,
    MemoryOutputSink,
    OutputLimits,
    OutputPipeline,
    ProcessedOutput,
    clean_lines,
    decode_output,
    estimate_output_tokens,
    render_line,
)
from atrox.core import ContextConfig, canonical_json

ESC = "\x1b"
PATH = ".agent/logs/out/call-1.log"
FOOTER = re.compile(
    r"\[output truncated: (?P<lines>\d+) lines?, (?P<bytes>\d+) bytes, ~(?P<tokens>\d+) tokens"
    r" in full\. (?P<rest>.*)\]"
)
MARKER = re.compile(r"\[\.\.\. (?P<count>\d+) lines omitted \((?P<first>\d+)-(?P<last>\d+)\)")
SED = re.compile(r"`sed -n '(?P<first>\d+),(?P<last>\d+)p' (?P<path>\S+)`")


def pipeline(
    cap: int = 2000, *, sink: MemoryOutputSink | None = None, **limits: int
) -> OutputPipeline:
    return OutputPipeline(
        ContextConfig(tool_output_cap_tokens=cap),
        MemoryOutputSink() if sink is None else sink,
        limits=OutputLimits(**limits),
    )


def numbered(count: int, text: str = "line {} of the log with some ordinary words") -> bytes:
    return "".join(text.format(i) + "\n" for i in range(1, count + 1)).encode()


def words(count: int) -> bytes:
    """Lines that are all different in shape, so nothing collapses."""
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    return "".join(
        f"{alphabet[i % 26] * (1 + i % 5)} {alphabet[i % 23] * 3} entry {alphabet[i % 7]}\n"
        for i in range(count)
    ).encode()


# --- small outputs ------------------------------------------------------------------


def test_small_output_passes_through() -> None:
    sink = MemoryOutputSink()
    result = pipeline(sink=sink).process("call-1", b"hello\nworld\n", exit_code=0)
    assert result == ProcessedOutput(
        text="hello\nworld",
        original_lines=2,
        original_bytes=12,
        original_tokens=estimate_output_tokens("hello\nworld\n"),
        kept_tokens=estimate_output_tokens("hello\nworld"),
        spill_path=PATH,
    )
    assert sink.outputs == {PATH: b"hello\nworld\n"}


def test_empty_output_is_not_spilled() -> None:
    sink = MemoryOutputSink()
    for raw in (b"", ""):
        assert pipeline(sink=sink).process("call-1", raw) == ProcessedOutput("", 0, 0, 0, 0)
    assert sink.outputs == {}


def test_text_input_is_spilled_as_utf8() -> None:
    sink = MemoryOutputSink()
    result = pipeline(sink=sink).process("call-1", "héllo 🚀\n")
    assert result.text == "héllo 🚀"
    assert sink.outputs[PATH] == "héllo 🚀\n".encode()
    assert result.original_bytes == len("héllo 🚀\n".encode())


def test_terminal_noise_is_cleaned_and_raw_output_is_spilled() -> None:
    raw = (
        f"{ESC}[1mCollecting torch{ESC}[0m\r\n"
        + "".join(f"\r{ESC}[2K{p}% of 750 MB" for p in range(101))
        + "\r\nwarning: retry\nwarning: retry\nwarning: retry\ndone\n"
    ).encode()
    sink = MemoryOutputSink()
    result = pipeline(sink=sink).process("call-1", raw)
    assert result.text == "Collecting torch\n100% of 750 MB\nwarning: retry (repeated 3x)\ndone"
    assert not result.truncated
    assert (result.original_lines, result.original_bytes) == (6, len(raw))
    assert (result.identical_collapsed, result.similar_collapsed) == (2, 0)
    assert result.kept_tokens < result.original_tokens // 20
    assert sink.outputs[PATH] == raw


def test_similar_lines_collapse_only_when_the_output_is_over_the_cap() -> None:
    def progress(steps: int) -> bytes:
        return "".join(
            f"Progress {i * 1024} of {steps * 1024}\n" for i in range(steps + 1)
        ).encode()

    # Within the cap nothing is dropped: a column of numbers is "similar lines" too.
    small = pipeline().process("call-1", progress(100))
    assert small.text == progress(100).decode().rstrip()
    assert (small.similar_collapsed, small.truncated) == (0, False)
    table = "".join(f"{i * 0.37:.2f}\n" for i in range(200)).encode()
    assert pipeline().process("call-1", table).text == table.decode().rstrip()

    # Over the cap the run is collapsed, and that alone makes the output fit.
    large = pipeline().process("call-1", progress(2000))
    assert large.text == (
        "Progress 0 of 2048000\n"
        "[... 1999 similar lines omitted (lines 2-2000) ...]\n"
        "Progress 2048000 of 2048000\n"
        f"[similar lines were collapsed; full output: {PATH}]"
    )
    assert (large.similar_collapsed, large.truncated, large.omitted_lines) == (1999, False, 0)
    unsaved = OutputPipeline(ContextConfig()).process("call-1", progress(2000))
    assert unsaved.text.count("\n") == 2
    # Paging the omitted lines in pieces that fit shows every one of them.
    page = b"".join(progress(2000).splitlines(keepends=True)[1:101])
    assert pipeline().process("call-2", page).text == page.decode().rstrip()


def test_clean_false_keeps_the_output_verbatim() -> None:
    raw = f"same\nsame\nsame\n{ESC}[31mred{ESC}[0m\n1%\r2%\n".encode()
    result = pipeline().process("call-1", raw, clean=False)
    assert result.text == raw.decode().removesuffix("\n")
    assert result.identical_collapsed == 0


def test_invalid_utf8_is_replaced_not_raised() -> None:
    result = pipeline().process("call-1", b"caf\xe9 \xff ok\n" * 3)
    assert result.text == "caf\N{REPLACEMENT CHARACTER} \N{REPLACEMENT CHARACTER} ok (repeated 3x)"
    assert not result.binary


# --- the cap ------------------------------------------------------------------------


def test_large_output_keeps_head_and_tail_at_line_ends() -> None:
    raw = words(3000)
    cleaned = [line.text for line in clean_lines(decode_output(raw)).lines]
    assert len(cleaned) == 3000
    result = pipeline().process("call-1", raw, exit_code=0)

    assert result.truncated
    assert result.kept_tokens <= 2000
    assert result.kept_tokens == estimate_output_tokens(result.text)
    shown = result.text.split("\n")
    marker_at = next(i for i, line in enumerate(shown) if MARKER.match(line))
    marker = MARKER.match(shown[marker_at])
    footer = FOOTER.fullmatch(shown[-1])
    assert marker is not None
    assert footer is not None
    first, last = int(marker["first"]), int(marker["last"])
    # Whole lines only, in order, with nothing between them but the marker.
    assert shown[:marker_at] == cleaned[: first - 1]
    assert shown[marker_at + 1 : -1] == cleaned[last:]
    assert int(marker["count"]) == last - first + 1 == result.omitted_lines
    assert result.error_lines == ()
    # Head about 30% of the cap, tail about 60%.
    head_tokens = estimate_output_tokens("\n".join(shown[:marker_at]))
    tail_tokens = estimate_output_tokens("\n".join(shown[marker_at + 1 : -1]))
    assert 500 <= head_tokens <= 600
    assert 1100 <= tail_tokens <= 1400
    # The footer: totals, the path and a paging command for exactly the cut.
    assert (int(footer["lines"]), int(footer["bytes"])) == (3000, len(raw))
    assert int(footer["tokens"]) == result.original_tokens > 15_000
    sed = SED.search(footer["rest"])
    assert sed is not None
    assert (int(sed["first"]), int(sed["last"]), sed["path"]) == (first, last, PATH)
    assert "read (offset/limit)" in footer["rest"]
    assert "grep" in footer["rest"]


def test_paging_command_selects_the_omitted_raw_lines() -> None:
    raw = words(2500)
    result = pipeline().process("call-1", raw)
    sed = SED.search(result.text)
    assert sed is not None
    raw_lines = raw.decode().split("\n")
    paged = raw_lines[int(sed["first"]) - 1 : int(sed["last"])]
    shown = result.text.split("\n")
    assert len(paged) == result.omitted_lines
    assert paged[0] not in shown
    assert paged[-1] not in shown
    assert raw_lines[int(sed["first"]) - 2] in shown
    assert raw_lines[int(sed["last"])] in shown


@pytest.mark.parametrize("cap", [200, 300, 500, 1000, 2000, 4000, 8000])
@pytest.mark.parametrize("failing", [False, True])
def test_kept_text_never_exceeds_the_cap(cap: int, failing: bool) -> None:
    raw = numbered(400, "{} ERROR something failed in /srv/app/module.py at 12:30:45.123") + words(
        4000
    )
    result = pipeline(cap).process("call-1", raw, exit_code=1 if failing else 0)
    assert result.truncated
    assert result.kept_tokens <= cap
    assert result.kept_tokens >= cap * 3 // 4
    assert FOOTER.fullmatch(result.text.split("\n")[-1])


def test_a_cap_smaller_than_the_footer_still_yields_the_footer() -> None:
    result = pipeline(20).process("call-1", words(500), exit_code=1)
    lines = result.text.split("\n")
    assert MARKER.match(lines[0])
    assert FOOTER.fullmatch(lines[-1])
    assert len(lines) == 2
    assert result.omitted_lines == 500


def test_collapsing_can_make_the_cap_unnecessary() -> None:
    raw = b"Waiting for database ...\n" * 50_000 + b"gave up\n"
    result = pipeline().process("call-1", raw, exit_code=1)
    assert result.text == "Waiting for database ... (repeated 50000x)\ngave up"
    assert not result.truncated
    assert result.identical_collapsed == 49_999


def test_line_numbers_are_those_of_the_raw_output_after_collapsing() -> None:
    raw = b"boot\n" + b"spam\n" * 1000 + words(3000) + b"spam\n" * 500 + b"end\n"
    result = pipeline().process("call-1", raw)
    shown = result.text.split("\n")
    assert shown[:2] == ["boot", "spam (repeated 1000x)"]
    assert shown[-3:-1] == ["spam (repeated 500x)", "end"]
    marker = next(match for match in map(MARKER.match, shown) if match)
    raw_lines = raw.decode().split("\n")
    assert raw_lines[int(marker["first"]) - 2] in shown
    assert raw_lines[int(marker["first"]) - 1] not in shown
    assert raw_lines[int(marker["last"])] in shown
    assert result.original_lines == 4502


def test_one_very_long_line_is_shortened_in_the_middle() -> None:
    raw = ("{" + ",".join(f'"key{i}":{i}' for i in range(40_000)) + "}\n").encode()
    result = pipeline().process("call-1", raw)
    body, footer = result.text.split("\n")
    assert result.truncated
    assert result.kept_tokens <= 2000
    assert body.startswith('{"key0":0,"key1":1,')
    assert body.endswith('"key39999":39999}')
    assert re.search(r" \[\.\.\. \d+ chars omitted \.\.\.\] ", body)
    assert footer == (
        f"[output truncated: 1 line, {len(raw)} bytes, ~{result.original_tokens} tokens in full."
        f" Full output: {PATH} (long lines were shortened).]"
    )
    assert result.omitted_lines == 0


def test_long_lines_among_many_are_shortened_only_when_shown() -> None:
    long = "x" * 5000 + " tail-of-line"
    raw = (long + "\n").encode() + words(3000) + (long + "\n").encode()
    result = pipeline().process("call-1", raw)
    shown = result.text.split("\n")
    assert shown[0].startswith("xxxx")
    assert "chars omitted" in shown[0]
    assert shown[-2].endswith(" tail-of-line")
    assert result.kept_tokens <= 2000


# --- error lines --------------------------------------------------------------------


def failing_build() -> bytes:
    lines = [f"compiling unit {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    lines[1200] = "src/parser.c:412:17: error: 'tok' undeclared (first use in this function)"
    lines[1201] = "make: *** [Makefile:42: build/parser.o] Error 1"
    lines[1500] = "Traceback (most recent call last):"
    lines[1503] = "ValueError: bad value"
    lines[1700] = f"{ESC}[31mFAILED{ESC}[0m tests/test_api.py::test_create"
    lines[1800] = "E   assert 500 == 201"
    lines[1900] = "npm ERR! code ERESOLVE"
    lines[2000] = "E: Unable to locate package libfoo-dev"
    lines[2100] = "thread 'main' panicked at src/main.rs:4:5"
    lines[2200] = "fatal: not a git repository"
    lines[2300] = "0 errors, 12 warnings"
    return "".join(line + "\n" for line in lines).encode()


def test_error_lines_of_the_cut_are_quoted_after_a_failure() -> None:
    raw = failing_build()
    result = pipeline().process("call-1", raw, exit_code=2)
    assert result.error_lines == (1201, 1202, 1501, 1504, 1701, 1801, 1901, 2001, 2101, 2201)
    assert result.kept_tokens <= 2000
    shown = result.text.split("\n")
    marker_at = next(i for i, line in enumerate(shown) if MARKER.match(line))
    assert shown[marker_at].endswith(
        "; 10 of 10 error-looking lines from there follow (line: text) ...]"
    )
    quoted = shown[marker_at + 1 : marker_at + 11]
    assert quoted[0] == (
        "1201: src/parser.c:412:17: error: 'tok' undeclared (first use in this function)"
    )
    assert quoted[4] == "1701: FAILED tests/test_api.py::test_create"
    # Every quoted number is the line's number in the raw, spilled output.
    raw_lines = raw.decode().split("\n")
    for line in quoted:
        number, _, text = line.partition(": ")
        assert render_line(raw_lines[int(number) - 1]) == text
    assert "0 errors, 12 warnings" not in result.text


@pytest.mark.parametrize("exit_code", [None, 0])
def test_error_lines_are_not_quoted_without_a_failure(exit_code: int | None) -> None:
    result = pipeline().process("call-1", failing_build(), exit_code=exit_code)
    assert result.error_lines == ()
    assert "error-looking" not in result.text
    assert "undeclared" not in result.text


def test_error_lines_are_limited_in_number_and_length() -> None:
    lines = [f"step {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    for i in range(1000, 1050):
        lines[i] = f"ERROR in {chr(97 + i % 26) * (1 + i % 3)}: " + "very long message " * 40
    raw = "".join(line + "\n" for line in lines).encode()
    result = pipeline(4000, max_error_lines=3, max_error_line_chars=60).process(
        "call-1", raw, exit_code=1
    )
    assert result.error_lines == (1001, 1002, 1003)
    assert "; 3 of 50 error-looking lines from there follow" in result.text
    assert f"\n1001: {lines[1000][:60]} [...]\n1002: {lines[1001][:60]} [...]\n" in result.text
    assert pipeline(max_error_lines=0).process("call-1", raw, exit_code=1).error_lines == ()


def test_error_lines_that_end_up_in_the_tail_are_not_quoted_twice() -> None:
    lines = [f"step {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    lines[2990] = "error: the last thing that went wrong"
    raw = "".join(line + "\n" for line in lines).encode()
    result = pipeline().process("call-1", raw, exit_code=1)
    assert result.error_lines == ()
    assert result.text.count("the last thing that went wrong") == 1
    assert "error-looking" not in result.text


def test_unused_error_budget_goes_to_the_tail() -> None:
    raw = words(3000)
    plain = pipeline().process("call-1", raw, exit_code=0)
    failed = pipeline().process("call-1", raw, exit_code=1)
    assert failed.error_lines == ()
    # All of it but the few tokens reserved for the longer marker.
    assert 0 <= failed.omitted_lines - plain.omitted_lines <= 6
    unreserved = pipeline(error_percent=0).process("call-1", raw, exit_code=1)
    assert unreserved.omitted_lines == failed.omitted_lines


# --- binary, huge, spill failures ---------------------------------------------------


def test_binary_output_is_replaced_by_a_notice() -> None:
    raw = bytes(range(256)) * 64
    sink = MemoryOutputSink()
    result = pipeline(sink=sink).process("call-1", raw)
    assert result.text == f"[binary output: {len(raw)} bytes, not shown. Full output: {PATH}]"
    assert result.binary
    assert result.truncated
    assert result.original_bytes == len(raw)
    assert sink.outputs[PATH] == raw
    unsaved = OutputPipeline(ContextConfig()).process("call-1", raw)
    assert unsaved.text == "[binary output: 16384 bytes, not shown. The full output was not saved.]"


def test_binary_data_starting_with_a_utf16_mark_is_still_binary() -> None:
    raw = b"\xff\xfe" + bytes(range(1, 256)) * 16
    assert pipeline().process("call-1", raw).binary
    utf16 = b"\xff\xfe" + "Volume in drive C\r\nDirectory of C:\\\r\n".encode("utf-16-le")
    assert pipeline().process("call-1", utf16).text == "Volume in drive C\nDirectory of C:\\"


def test_output_beyond_max_clean_bytes_is_only_read_at_its_ends() -> None:
    raw = numbered(60_000)
    sink = MemoryOutputSink()
    result = pipeline(sink=sink, max_clean_bytes=30_000).process("call-1", raw, exit_code=1)
    assert sink.outputs[PATH] == raw
    assert result.truncated
    assert result.kept_tokens <= 2000
    assert (result.original_lines, result.original_bytes) == (60_000, len(raw))
    # The token total is extrapolated from the part that was read.
    exact = estimate_output_tokens(raw.decode())
    assert abs(result.original_tokens - exact) < exact // 20
    shown = result.text.split("\n")
    assert shown[0] == "line 1 of the log with some ordinary words"
    assert shown[-2] == "line 60000 of the log with some ordinary words"
    marker = next(match for match in map(MARKER.match, shown) if match)
    raw_lines = raw.decode().split("\n")
    assert raw_lines[int(marker["first"]) - 2] in shown
    assert raw_lines[int(marker["last"])] in shown
    assert int(marker["count"]) == result.omitted_lines > 59_000


def test_windowed_output_that_cleans_to_little_still_marks_the_gap() -> None:
    raw = b"same line\n" * 10_000
    result = pipeline(max_clean_bytes=3_000).process("call-1", raw)
    shown = result.text.split("\n")
    assert shown[0] == "same line (repeated 100x)"
    assert MARKER.match(shown[1])
    assert shown[2] == "same line (repeated 200x)"
    assert FOOTER.fullmatch(shown[3])
    assert result.omitted_lines == 9_700


def test_windowed_single_line_has_no_line_range() -> None:
    raw = b"0123456789" * 50_000
    result = pipeline(max_clean_bytes=6_000).process("call-1", raw)
    shown = result.text.split("\n")
    assert shown[1] == "[... part of the output omitted ...]"
    assert shown[-1].endswith(f"Full output: {PATH} (long lines were shortened).]")
    assert result.kept_tokens <= 2000
    assert result.original_lines == 1


class FailingSink:
    def write(self, output_id: str, data: bytes) -> str:
        raise PermissionError(13, "Permission denied", f"/workspace/{output_id}.log")


def test_a_failing_sink_does_not_fail_the_tool_call() -> None:
    process = OutputPipeline(ContextConfig(), FailingSink()).process
    small = process("call-1", b"fine\n")
    assert (small.text, small.spill_path) == ("fine", None)
    assert small.spill_error == "PermissionError: Permission denied"
    large = process("call-1", words(3000))
    assert large.spill_path is None
    assert large.text.endswith("tokens in full. The full output was not saved.]")
    assert "sed" not in large.text
    assert large.kept_tokens <= 2000


def test_an_unsafe_output_id_is_a_programming_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a safe file name"):
        OutputPipeline(ContextConfig(), FileOutputSink(tmp_path)).process("../x", b"data")


def test_file_sink_end_to_end(tmp_path: Path) -> None:
    raw = words(3000)
    result = OutputPipeline(ContextConfig(), FileOutputSink(tmp_path)).process("01ABC", raw)
    assert result.spill_path == ".agent/logs/out/01ABC.log"
    assert (tmp_path / result.spill_path).read_bytes() == raw
    assert "`sed -n '" in result.text


# --- determinism, estimators, metadata ----------------------------------------------


def test_same_input_gives_identical_bytes() -> None:
    raw = failing_build() + f"{ESC}[1mdone{ESC}[0m\r\n".encode() * 30
    first = pipeline().process("call-1", raw, exit_code=1)
    second = pipeline().process("call-1", raw, exit_code=1)
    assert first == second
    assert first.text.encode() == second.text.encode()
    assert canonical_json(first.metadata()) == canonical_json(second.metadata())
    # Only the id changes the text, and only through the path.
    other = pipeline().process("call-2", raw, exit_code=1)
    assert other.text == first.text.replace("call-1", "call-2")


def newline_heavy(text: str) -> int:
    """An estimator that is not additive over lines: a newline costs five tokens."""
    return len(text) + 5 * text.count("\n")


@pytest.mark.parametrize("head_heavy", [False, True])
def test_a_custom_estimator_is_respected_even_if_not_additive(head_heavy: bool) -> None:
    # The line-by-line selection charges one token per newline, so with this
    # estimator the first selection is too large and lines are given up: from the
    # tail when it holds more lines than the head, else from the head.
    short = "".join(f"{chr(97 + i % 26)}{chr(97 + i % 7)}\n" for i in range(1500))
    long = "".join(f"{chr(97 + i % 26) * 150} {chr(97 + i % 7)}\n" for i in range(200))
    raw = (short + long if head_heavy else long + short).encode()
    process = OutputPipeline(
        ContextConfig(tool_output_cap_tokens=3000), MemoryOutputSink(), estimator=newline_heavy
    ).process
    result = process("call-1", raw)
    assert result.truncated
    assert 2500 <= result.kept_tokens == newline_heavy(result.text) <= 3000
    shown = result.text.split("\n")
    assert FOOTER.fullmatch(shown[-1])
    marker_at = next(i for i, line in enumerate(shown) if MARKER.match(line))
    assert (marker_at > len(shown) - marker_at) == head_heavy
    assert process("call-1", b"short\noutput\n").kept_tokens == 17


def test_metadata_is_json_compatible_and_fits_the_completed_event() -> None:
    result = pipeline().process("call-1", failing_build(), exit_code=2)
    metadata = result.metadata()
    assert canonical_json(metadata)
    assert metadata["raw_output_path"] == PATH
    assert metadata["capped"] is True
    assert metadata["error_lines"] == list(result.error_lines)
    assert metadata["kept_tokens"] == result.kept_tokens
    assert metadata["spill_error"] is None
    small = pipeline().process("call-1", b"ok\n").metadata()
    assert small.keys() == metadata.keys()
    assert small["capped"] is False


def test_to_tool_result() -> None:
    result = pipeline().process("call-1", b"boom\n", exit_code=3)
    tool_result = result.to_tool_result(is_error=True, exit_code=3)
    assert tool_result.content == "boom"
    assert tool_result.is_error
    assert tool_result.metadata == {**result.metadata(), "exit_code": 3}
    assert not result.to_tool_result().is_error


@pytest.mark.parametrize(
    "limits",
    [
        {"head_percent": 90, "error_percent": 15},
        {"head_percent": -1},
        {"error_percent": -1},
        {"identical_run_min": 1},
        {"similar_run_min": 3},
        {"max_clean_bytes": 0},
        {"max_error_lines": -1},
        {"max_error_line_chars": 0},
    ],
)
def test_limits_are_validated(limits: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=r"must be|positive"):
        OutputLimits(**limits)


# --- review fixes: which error lines, unscanned output, id reuse ----------------------


def test_many_failure_lines_do_not_crowd_out_the_cause() -> None:
    lines = [f"step {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    for i in range(150):
        lines[400 + i] = f"tests/test_api.py::test_{chr(97 + i % 26) * (1 + i % 5)} FAILED"
    lines[1500] = "E   assert 5 == 4"
    lines[1600] = "src/app.py:10: error: Name 'x' is not defined"
    raw = "".join(line + "\n" for line in lines).encode()
    result = pipeline().process("call-1", raw, exit_code=1)
    # The two lines that name a cause are chosen first; FAILED lines fill the rest.
    assert result.error_lines == (*range(401, 409), 1501, 1601)
    assert "; 10 of 152 error-looking lines from there follow (line: text) ...]" in result.text
    assert "\n1501: E   assert 5 == 4\n1601: src/app.py:10: error: Name" in result.text


def test_the_same_error_with_other_numbers_is_quoted_once() -> None:
    lines = [f"step {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    for i in range(40):
        lines[500 + 30 * i] = f"ERROR 5{i:02d}: connection to 10.0.0.{i} refused"
    lines[2000] = "ERROR: giving up"
    raw = "".join(line + "\n" for line in lines).encode()
    result = pipeline().process("call-1", raw, exit_code=1)
    assert result.error_lines == (501, 2001)
    assert "; 2 of 41 error-looking lines from there follow" in result.text
    assert "\n501: ERROR 500: connection to 10.0.0.0 refused\n2001: ERROR: giving up\n" in (
        result.text
    )


def test_causes_are_quoted_before_other_error_lines_when_the_limit_is_low() -> None:
    lines = [f"step {chr(97 + i % 26) * (2 + i % 4)} ok" for i in range(3000)]
    lines[500] = "tests/test_a.py::test_one FAILED"
    lines[600] = "permission denied while opening the cache"
    lines[1500] = "ZeroDivisionError: division by zero"
    lines[1600] = "fatal: not a git repository"
    raw = "".join(line + "\n" for line in lines).encode()
    result = pipeline(max_error_lines=3).process("call-1", raw, exit_code=1)
    assert result.error_lines == (501, 1501, 1601)
    assert "; 3 of 4 error-looking lines" in result.text


def test_marker_says_when_a_failed_output_was_too_large_to_scan() -> None:
    lines = [f"line {i} of the log with some ordinary words" for i in range(60_000)]
    lines[30_000] = "error: the only cause, far from both ends"
    raw = "".join(line + "\n" for line in lines).encode()
    failed = pipeline(max_clean_bytes=30_000).process("call-1", raw, exit_code=1)
    assert failed.error_lines == ()
    marker = next(line for line in failed.text.split("\n") if MARKER.match(line))
    assert marker.endswith("; too large to check all of it for errors, search the full output ...]")
    assert "search it with grep" in failed.text
    assert failed.kept_tokens <= 2000
    # Not after a success, and not when everything was read.
    passed = pipeline(max_clean_bytes=30_000).process("call-1", raw, exit_code=0)
    assert "too large to check" not in passed.text
    whole = pipeline().process("call-1", raw, exit_code=1)
    assert "too large to check" not in whole.text
    assert "error: the only cause, far from both ends" in whole.text


def test_an_id_that_is_already_taken_is_reported_and_keeps_the_first_output() -> None:
    sink = MemoryOutputSink()
    process = pipeline(sink=sink).process
    first = process("call_0", b"first output\n")
    again = process("call_0", b"first output\n")
    assert first == again
    second = process("call_0", words(3000))
    assert second.spill_path is None
    assert second.spill_error == (
        "FileExistsError: a different output is already stored under this id"
    )
    assert second.text.endswith("The full output was not saved.]")
    assert sink.outputs == {".agent/logs/out/call_0.log": b"first output\n"}
