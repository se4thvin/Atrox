import codecs
import time

import pytest

from atrox.context import (
    CleanLine,
    clean_lines,
    decode_output,
    looks_binary,
    plain_lines,
    render_line,
)

ESC = "\x1b"
REPLACEMENT = "\N{REPLACEMENT CHARACTER}"


def texts(output: str, **options: int) -> list[str]:
    return [line.text for line in clean_lines(output, **options).lines]


# --- decode_output ------------------------------------------------------------------


def test_decode_valid_utf8() -> None:
    assert decode_output("héllo 你好 🚀\n".encode()) == "héllo 你好 🚀\n"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (b"caf\xe9", f"caf{REPLACEMENT}"),
        (b"cut \xe4\xbd", f"cut {REPLACEMENT}"),
        (b"\xff\xfe\xfd", REPLACEMENT * 3),
        (b"lone \xed\xa0\x80 surrogate", f"lone {REPLACEMENT * 3} surrogate"),
        (b"", ""),
    ],
)
def test_decode_invalid_utf8_never_raises(raw: bytes, expected: str) -> None:
    assert decode_output(raw) == expected


def test_decode_honours_byte_order_marks() -> None:
    assert decode_output(codecs.BOM_UTF8 + b"abc") == "abc"
    assert decode_output(codecs.BOM_UTF16_LE + "dir\r\n".encode("utf-16-le")) == "dir\r\n"
    assert decode_output(codecs.BOM_UTF16_BE + "dir".encode("utf-16-be")) == "dir"
    # An odd number of bytes after the mark is not an error either.
    assert decode_output(codecs.BOM_UTF16_LE + b"a\x00b") == f"a{REPLACEMENT}"


def test_looks_binary() -> None:
    assert not looks_binary("")
    assert not looks_binary("plain text\n\twith tabs\r\n")
    assert not looks_binary(f"{ESC}[31mred{ESC}[0m \x07 bell \x0c form feed \x08")
    assert not looks_binary("one stray \x00 in a long line of ordinary text")
    assert looks_binary("\x00\x01\x02\x03 abc")
    assert looks_binary(decode_output(bytes(range(256)) * 4))
    assert not looks_binary("你好世界 🚀 résumé")


# --- render_line --------------------------------------------------------------------


def test_plain_line_is_returned_unchanged() -> None:
    line = "  indented, with trailing spaces   "
    assert render_line(line) is line


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (f"{ESC}[31mred{ESC}[0m plain", "red plain"),
        (f"{ESC}[1;38;5;197mbold{ESC}[m", "bold"),
        (f"{ESC}[38;2;255;0;0mtruecolor{ESC}[0m", "truecolor"),
        (f"{ESC}[?25lhidden cursor{ESC}[?25h", "hidden cursor"),
        (f"{ESC}[2J{ESC}[Hcleared", "cleared"),
        (f"{ESC}[1A{ESC}[3Bup and down", "up and down"),
        # OSC: window title (BEL), hyperlink (ST).
        (f"{ESC}]0;title\x07text", "text"),
        (f"{ESC}]8;;https://example.com{ESC}\\link{ESC}]8;;{ESC}\\ after", "link after"),
        # DCS and APC strings.
        (f"a{ESC}Pq#0;2;0;0;0{ESC}\\b", "ab"),
        (f"a{ESC}_payload{ESC}\\b", "ab"),
        # Charset selection, keypad mode, save/restore cursor.
        (f"{ESC}(B{ESC}=text{ESC}7{ESC}8", "text"),
        # A lone escape and other control characters.
        (f"trailing{ESC}", "trailing"),
        ("nul\x00 bell\x07 del\x7f c1\x9b", "nul bell del c1"),
        ("tab\tstays", "tab\tstays"),
        (f"keeps trailing spaces  {ESC}[0m", "keeps trailing spaces  "),
    ],
)
def test_escape_sequences_are_removed(line: str, expected: str) -> None:
    assert render_line(line) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("10%\r50%\r100%", "100%"),
        ("Downloading 100%\rdone", "done"),
        ("progress\r", "progress"),
        ("50%\r      \rDone", "Done"),
        ("50%\r      ", ""),
        (f"working...\r{ESC}[K", ""),
        (f"working...\r{ESC}[2Kfinished", "finished"),
        (f"{ESC}[32m 10%{ESC}[0m\r{ESC}[32m 20%{ESC}[0m", " 20%"),
        ("\r\r\rtext", "text"),
    ],
)
def test_carriage_return_redraws_the_line(line: str, expected: str) -> None:
    assert render_line(line) == expected


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("abc\x08d", "abd"),
        ("abc\x08\x08\x08\x08xy", "xyc"),
        ("spin |\x08/\x08-\x08\\", "spin \\"),
        ("man\x08n", "man"),
        (f"abcdef{ESC}[3D{ESC}[K", "abc"),
        (f"abcdef{ESC}[3D{ESC}[0K", "abc"),
        (f"abcdef{ESC}[3D{ESC}[1Kz", "   zef"),
        (f"abcdef{ESC}[2K", ""),
        (f"abcdef{ESC}[1GX", "Xbcdef"),
        (f"abcdef{ESC}[3GX", "abXdef"),
        (f"abcdef{ESC}[GX", "Xbcdef"),
        (f"ab{ESC}[3Ccd", "ab   cd"),
        (f"ab{ESC}[Ccd", "ab cd"),
        (f"abcdef{ESC}[2DX", "abcdXf"),
        (f"abcdef{ESC}[99DX", "Xbcdef"),
        # A partial update after a deliberate cursor move keeps the rest of the row.
        (f"total:    0\r{ESC}[10C7", "total:    7"),
    ],
)
def test_backspace_erase_and_cursor_moves(line: str, expected: str) -> None:
    assert render_line(line) == expected


def test_huge_cursor_moves_are_clamped() -> None:
    rendered = render_line(f"a{ESC}[999999999Cb{ESC}[999999999Gc")
    assert len(rendered) <= 4096 + 2
    assert rendered.startswith("a")
    assert rendered.strip("a ") == "cb"


def test_malformed_parameters_use_the_default() -> None:
    assert render_line(f"abc{ESC}[;5Dx") == "abx"
    assert render_line(f"abc{ESC}[?2Kd") == "abcd"


# --- clean_lines --------------------------------------------------------------------


def test_line_endings_are_normalised() -> None:
    assert texts("a\r\nb\r\r\nc\nd") == ["a", "b", "c", "d"]
    assert texts("a\n") == ["a"]
    assert texts("") == []
    assert texts("\n") == [""]
    assert texts("a\n\nb") == ["a", "", "b"]


def test_only_newline_ends_a_line() -> None:
    separators = "a\x0bb\x0cc\x1cd\x85e\N{LINE SEPARATOR}f"
    assert len(clean_lines(separators).lines) == 1
    assert len(plain_lines(separators).lines) == 1


def test_lines_keep_their_raw_numbers() -> None:
    cleaned = clean_lines("a\nb\nc\n", first_line=10)
    assert cleaned.lines == (CleanLine("a", 10, 10), CleanLine("b", 11, 11), CleanLine("c", 12, 12))
    assert (cleaned.identical_collapsed, cleaned.similar_collapsed) == (0, 0)


def test_identical_lines_collapse() -> None:
    cleaned = clean_lines("start\n" + "retrying...\n" * 40 + "end\n")
    assert cleaned.lines == (
        CleanLine("start", 1, 1),
        CleanLine("retrying... (repeated 40x)", 2, 41),
        CleanLine("end", 42, 42),
    )
    assert cleaned.identical_collapsed == 39
    assert cleaned.similar_collapsed == 0


def test_two_identical_lines_are_kept() -> None:
    assert texts("a\na\nb\nb\nb\n") == ["a", "a", "b (repeated 3x)"]
    assert texts("a\na\n", identical_run_min=2) == ["a (repeated 2x)"]


def test_blank_runs_collapse_to_one_blank_line() -> None:
    cleaned = clean_lines("a\n\n   \n\t\n\nb\n\n\nc\n")
    assert [line.text for line in cleaned.lines] == ["a", "", "b", "", "", "c"]
    assert cleaned.lines[1] == CleanLine("", 2, 5)
    assert cleaned.identical_collapsed == 3


def test_similar_lines_collapse_to_first_marker_last() -> None:
    progress = "".join(f"Downloading torch {p}%\n" for p in range(0, 101, 10))
    cleaned = clean_lines("Collecting torch\n" + progress + "Done\n")
    assert cleaned.lines == (
        CleanLine("Collecting torch", 1, 1),
        CleanLine("Downloading torch 0%", 2, 2),
        CleanLine("[... 9 similar lines omitted (lines 3-11) ...]", 3, 11),
        CleanLine("Downloading torch 100%", 12, 12),
        CleanLine("Done", 13, 13),
    )
    assert cleaned.similar_collapsed == 9
    assert cleaned.identical_collapsed == 0


def test_bar_length_and_numbers_do_not_break_a_run() -> None:
    bars = [f"[{'=' * n}>{' ' * (20 - n)}] {n * 5}% {n * 1.5:.1f}MB/s" for n in range(1, 20)]
    assert texts("\n".join(bars)) == [
        bars[0],
        "[... 17 similar lines omitted (lines 2-18) ...]",
        bars[-1],
    ]


def test_short_runs_and_different_words_are_kept() -> None:
    four = [f"step {i}" for i in range(4)]
    assert texts("\n".join(four)) == four
    assert texts("\n".join(four), similar_run_min=4) == [
        "step 0",
        "[... 2 similar lines omitted (lines 2-3) ...]",
        "step 3",
    ]
    names = [f"Collecting {name}" for name in ("numpy", "pandas", "scipy", "torch", "jax", "six")]
    assert texts("\n".join(names)) == names
    # Letters are never squeezed: `book` and `bok` are different lines.
    words = ["book", "bok", "boook", "bok", "book", "bok"]
    assert texts("\n".join(words)) == words


def test_identical_lines_inside_a_short_similar_run_still_collapse() -> None:
    assert texts("try 1\ntry 1\ntry 1\ntry 2\n") == ["try 1 (repeated 3x)", "try 2"]


def test_redraws_are_resolved_before_collapsing() -> None:
    raw = "".join(f"\r{ESC}[2K{ESC}[32m{p}%{ESC}[0m" for p in range(101)) + "\r\nInstalled\r\n"
    assert texts(raw) == ["100%", "Installed"]


def test_plain_lines_change_nothing() -> None:
    raw = f"same\nsame\nsame\n{ESC}[31mred{ESC}[0m\r\n10%\r20%\n"
    plain = plain_lines(raw, first_line=5)
    assert [line.text for line in plain.lines] == [
        "same",
        "same",
        "same",
        f"{ESC}[31mred{ESC}[0m\r",
        "10%\r20%",
    ]
    assert [line.first for line in plain.lines] == [5, 6, 7, 8, 9]
    assert (plain.identical_collapsed, plain.similar_collapsed) == (0, 0)


def test_cleaning_is_idempotent() -> None:
    raw = "a\r\n" + "x 1\n" * 3 + "".join(f"p {i}%\n" for i in range(9)) + f"{ESC}[1mend{ESC}[0m"
    once = "\n".join(texts(raw))
    assert "\n".join(texts(once)) == once


# --- hostile input ------------------------------------------------------------------


def test_eight_bit_csi_is_removed_whole() -> None:
    assert render_line("\x9b31mred\x9b0m") == "red"
    assert render_line("abcdef\x9b3D\x9bK") == "abc"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        # Erase-to-start again and again: cells already blank are not rewritten,
        # but the result is the same as writing them every time.
        (f"abc{ESC}[1K{ESC}[1Kd", "   d"),
        (f"abc{ESC}[1K{ESC}[1GX{ESC}[3G{ESC}[1Kd", "  d"),
        (f"abcdef{ESC}[1K{ESC}[2GXYZ{ESC}[2D{ESC}[1K", "   Z"),
        (f"abcdef{ESC}[1K{ESC}[3D{ESC}[KZ", "   Z"),
        (f"abc{ESC}[1K{ESC}[2Kxy{ESC}[1K", ""),
        (f"abc{ESC}[1K\rnew", "new"),
        # Cursor forward never goes past the clamp, and never back.
        (f"{'x' * 2000}{ESC}[5Cy", "x" * 2000 + "y"),
    ],
)
def test_repeated_erases_keep_terminal_semantics(line: str, expected: str) -> None:
    assert render_line(line) == expected


@pytest.mark.parametrize(
    "unit",
    [
        f"a{ESC}[1K",  # the reviewer's case: quadratic before the fix
        f"{ESC}[1024Gx{ESC}[1G{ESC}[K",  # pad to the clamp, erase to the end
        f"{ESC}[1Gx{ESC}[1024G{ESC}[1K",  # dirty the first cell, erase to the start
        f"ab{ESC}[1K\x08\x08",
        f"abc\r{ESC}[2K",
        f"a{ESC}[999999999C{ESC}[1K",
        f"a{ESC}]0;title\x07{ESC}[1K{ESC}[D",
    ],
    ids=["erase-start", "pad-erase-end", "dirty-erase-start", "backspace", "redraw", "far", "osc"],
)
def test_a_megabyte_of_control_sequences_on_one_line_is_linear(unit: str) -> None:
    def best_time(line: str) -> float:
        timings = []
        for _ in range(2):
            started = time.perf_counter()
            assert len(render_line(line)) <= len(line)
            timings.append(time.perf_counter() - started)
        return min(timings)

    quarter = unit * (250_000 // len(unit))
    small = best_time(quarter)
    large = best_time(quarter * 4)
    # A megabyte takes 0.2 to 0.4 s on a laptop and up to 1.5 s on CI under
    # coverage tracing; the quadratic erase needed more than a minute.
    assert large < 5.0
    # Four times the input, about four times the time. Quadratic would be 16.
    assert large < 8 * small + 0.05


def test_megabyte_lines_of_erases_through_clean_lines() -> None:
    raw = (f"a{ESC}[1K" * 200_000 + "\n") * 2
    started = time.perf_counter()
    cleaned = clean_lines(raw)
    assert time.perf_counter() - started < 10.0
    assert [line.text for line in cleaned.lines] == ["", ""]
