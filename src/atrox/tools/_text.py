"""Text handling shared by the file tools: encodings, binary detection, lines."""

import codecs
from dataclasses import dataclass
from typing import Final

__all__ = ["DecodedText", "decode_text", "encode_text", "looks_binary", "split_lines"]

_SNIFF_BYTES: Final[int] = 8192
_UTF16_BOMS: Final[dict[bytes, str]] = {
    codecs.BOM_UTF16_LE: "utf-16-le",
    codecs.BOM_UTF16_BE: "utf-16-be",
}
_BOMS: Final[dict[str, bytes]] = {
    "utf-8-sig": codecs.BOM_UTF8,
    "utf-16-le": codecs.BOM_UTF16_LE,
    "utf-16-be": codecs.BOM_UTF16_BE,
}


@dataclass(frozen=True, slots=True)
class DecodedText:
    """A file's text and how to turn it back into the same bytes.

    Attributes:
        text: The decoded text, without a byte-order mark, line endings untouched.
        encoding: ``utf-8``, ``utf-8-sig`` (UTF-8 with a BOM), ``utf-16-le`` or
            ``utf-16-be`` (with a BOM), or ``latin-1`` for bytes that are not valid
            UTF-8 (every byte maps to one character, so they survive a round trip).
    """

    text: str
    encoding: str


def _utf16_encoding(data: bytes) -> str | None:
    if data.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        return None
    for bom, encoding in _UTF16_BOMS.items():
        if data.startswith(bom):
            return encoding
    return None


def looks_binary(data: bytes) -> bool:
    """Return True if ``data`` does not look like text (a NUL byte near the start).

    UTF-16 text with a byte-order mark is text, although it is full of NUL bytes.
    """
    if _utf16_encoding(data) is not None:
        return False
    return b"\0" in data[:_SNIFF_BYTES]


def decode_text(data: bytes) -> DecodedText:
    """Decode a text file: by its byte-order mark, else UTF-8, else Latin-1."""
    try:
        if data.startswith(codecs.BOM_UTF8):
            return DecodedText(data[len(codecs.BOM_UTF8) :].decode("utf-8"), "utf-8-sig")
        utf16 = _utf16_encoding(data)
        if utf16 is not None:
            return DecodedText(data[2:].decode(utf16), utf16)
        return DecodedText(data.decode("utf-8"), "utf-8")
    except UnicodeDecodeError:
        return DecodedText(data.decode("latin-1"), "latin-1")


def encode_text(text: str, encoding: str) -> bytes:
    """Encode ``text`` the way :func:`decode_text` found the file.

    Raises:
        UnicodeEncodeError: If the text has characters the encoding cannot hold
            (only possible for ``latin-1``).
    """
    if encoding in _BOMS:
        codec = "utf-8" if encoding == "utf-8-sig" else encoding
        return _BOMS[encoding] + text.encode(codec)
    return text.encode(encoding)


def split_lines(text: str) -> list[str]:
    r"""Split ``text`` at ``\n`` only, dropping line terminators (``\n``, ``\r\n``).

    A final newline does not start another line; the empty string has no lines.
    Unlike ``str.splitlines`` this does not split at form feeds or Unicode line
    separators, so line numbers agree with ``grep``, editors and compilers.
    """
    if not text:
        return []
    lines = text.split("\n")
    if lines[-1] == "":
        lines.pop()
    return [line.removesuffix("\r") for line in lines]
