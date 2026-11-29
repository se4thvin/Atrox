"""Encoding detection, binary detection and line splitting."""

import codecs

import pytest

from atrox.tools._text import decode_text, encode_text, looks_binary, split_lines


@pytest.mark.parametrize(
    ("text", "lines"),
    [
        ("", []),
        ("a", ["a"]),
        ("a\n", ["a"]),
        ("a\n\n", ["a", ""]),
        ("\n", [""]),
        ("a\r\nb\r\n", ["a", "b"]),
        ("a\x0cb\u2028c\n", ["a\x0cb\u2028c"]),
    ],
)
def test_split_lines(text: str, lines: list[str]) -> None:
    assert split_lines(text) == lines


@pytest.mark.parametrize(
    ("data", "encoding", "text"),
    [
        (b"plain", "utf-8", "plain"),
        ("héllo 世界".encode(), "utf-8", "héllo 世界"),
        (codecs.BOM_UTF8 + b"bom", "utf-8-sig", "bom"),
        (codecs.BOM_UTF16_LE + "wide\n".encode("utf-16-le"), "utf-16-le", "wide\n"),
        (codecs.BOM_UTF16_BE + "wide\n".encode("utf-16-be"), "utf-16-be", "wide\n"),
        (b"caf\xe9\r\n", "latin-1", "café\r\n"),
        (codecs.BOM_UTF8 + b"\xff", "latin-1", "ï»¿ÿ"),
        (codecs.BOM_UTF16_LE + b"\x00\xd8", "latin-1", "ÿþ\x00Ø"),
    ],
)
def test_decode_then_encode_gives_the_same_bytes(data: bytes, encoding: str, text: str) -> None:
    decoded = decode_text(data)
    assert (decoded.encoding, decoded.text) == (encoding, text)
    assert encode_text(decoded.text, decoded.encoding) == data


def test_encode_latin_1_refuses_other_characters() -> None:
    with pytest.raises(UnicodeEncodeError):
        encode_text("世", "latin-1")


def test_looks_binary() -> None:
    assert looks_binary(b"\x89PNG\r\n\x1a\n\x00\x00")
    assert not looks_binary(b"text\n")
    assert not looks_binary(b"")
    assert not looks_binary(codecs.BOM_UTF16_LE + "a".encode("utf-16-le"))
    assert looks_binary(codecs.BOM_UTF32_LE + "a".encode("utf-32-le"))
    assert not looks_binary(b"a" * 9000 + b"\x00")  # only the start is sniffed
