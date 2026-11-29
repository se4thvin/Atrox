"""A reader for the small part of YAML that tool configuration files use.

ATROX keeps its dependencies minimal, and the only YAML it has to read is
machine-written configuration (Goose's ``config.yaml``). This module reads that
subset and refuses the rest, rather than guessing:

* block mappings and block sequences, nested by indentation (a sequence may sit at
  the indentation of its key, as ``serde_yaml`` writes it);
* scalars: plain, ``'single'`` and ``"double"`` quoted; ``null``/``~``,
  ``true``/``false``, integers and floats;
* one-line flow collections of scalars: ``[a, "b"]``, ``{k: v}``, ``[]``, ``{}``;
* comments and blank lines, an optional leading ``---``.

Anchors, aliases, tags, block scalars (``|``, ``>``), multi-line strings, tabs for
indentation and multiple documents raise ``ValueError`` with the line number.

Pure functions, no state.
"""

import json
import re
from typing import Any, Final

__all__ = ["parse_yaml"]

_INT: Final[re.Pattern[str]] = re.compile(r"[+-]?\d+")
_FLOAT: Final[re.Pattern[str]] = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_NULLS: Final[frozenset[str]] = frozenset({"", "~", "null", "Null", "NULL"})
_TRUE: Final[frozenset[str]] = frozenset({"true", "True", "TRUE"})
_FALSE: Final[frozenset[str]] = frozenset({"false", "False", "FALSE"})
_UNSUPPORTED_STARTS: Final[tuple[str, ...]] = ("&", "*", "!", "|", ">", "%", "@", "`")

_Line = tuple[int, int, str]  # (line number, indentation, content without indentation)


def parse_yaml(text: str) -> Any:
    """Parse ``text`` and return plain Python data (dict, list, str, int, float, bool, None).

    Raises:
        ValueError: The text uses YAML outside the supported subset, or is malformed.
    """
    lines = _lines(text)
    if not lines:
        return None
    value, index = _block(lines, 0, lines[0][1])
    if index != len(lines):
        number, _, content = lines[index]
        raise ValueError(f"line {number}: unexpected indentation before `{content}`")
    return value


def _lines(text: str) -> list[_Line]:
    result: list[_Line] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "---" and not result:
            continue
        if stripped in ("---", "..."):
            raise ValueError(f"line {number}: multiple YAML documents are not supported")
        indent = len(raw) - len(raw.lstrip(" "))
        if raw[indent : indent + 1] == "\t":
            raise ValueError(f"line {number}: tabs cannot be used for indentation")
        result.append((number, indent, _strip_comment(raw[indent:]).rstrip()))
    return result


def _strip_comment(content: str) -> str:
    quote = ""
    for index, char in enumerate(content):
        if quote:
            if char == "\\" and quote == '"':
                continue
            if char == quote and not (quote == '"' and content[index - 1] == "\\"):
                quote = ""
        elif char in "'\"":
            quote = char
        elif char == "#" and (index == 0 or content[index - 1] in " \t"):
            return content[:index]
    return content


def _is_item(content: str) -> bool:
    return content == "-" or content.startswith("- ")


def _block(lines: list[_Line], index: int, indent: int) -> tuple[Any, int]:
    if _is_item(lines[index][2]):
        return _sequence(lines, index, indent)
    return _mapping(lines, index, indent)


def _mapping(lines: list[_Line], index: int, indent: int) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(lines):
        number, line_indent, content = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise ValueError(f"line {number}: unexpected indentation before `{content}`")
        if _is_item(content):
            break
        key, rest = _split_key(content, number)
        if key in result:
            raise ValueError(f"line {number}: duplicate key `{key}`")
        index += 1
        if rest:
            result[key] = _scalar_or_flow(rest, number)
        elif index < len(lines) and (
            lines[index][1] > indent or (lines[index][1] == indent and _is_item(lines[index][2]))
        ):
            result[key], index = _block(lines, index, lines[index][1])
        else:
            result[key] = None
    return result, index


def _sequence(lines: list[_Line], index: int, indent: int) -> tuple[list[Any], int]:
    result: list[Any] = []
    while index < len(lines):
        number, line_indent, content = lines[index]
        if line_indent != indent or not _is_item(content):
            if line_indent > indent:
                raise ValueError(f"line {number}: unexpected indentation before `{content}`")
            break
        rest = content[1:].lstrip(" ")
        if not rest:
            index += 1
            if index < len(lines) and lines[index][1] > indent:
                value, index = _block(lines, index, lines[index][1])
            else:
                value = None
        elif _looks_like_mapping(rest):
            # `- key: value`: a mapping whose first line shares the dash's line.
            inner_indent = indent + (len(content) - len(rest))
            lines[index] = (number, inner_indent, rest)
            value, index = _mapping(lines, index, inner_indent)
        else:
            value = _scalar_or_flow(rest, number)
            index += 1
        result.append(value)
    return result, index


def _looks_like_mapping(content: str) -> bool:
    if content[0] in "[{":
        return False
    try:
        _split_key(content, 0)
    except ValueError:
        return False
    return True


def _split_key(content: str, number: int) -> tuple[str, str]:
    if content[0] in "'\"":
        end = _closing_quote(content, number)
        key = _quoted(content[: end + 1], number)
        after = content[end + 1 :].lstrip(" ")
        if not after.startswith(":"):
            raise ValueError(f"line {number}: expected `:` after the key")
        return key, after[1:].strip()
    position = 0
    while True:
        position = content.find(":", position)
        if position == -1:
            raise ValueError(f"line {number}: expected `key: value`, got `{content}`")
        if position + 1 == len(content) or content[position + 1] == " ":
            return content[:position].strip(), content[position + 1 :].strip()
        position += 1


def _closing_quote(content: str, number: int) -> int:
    quote = content[0]
    index = 1
    while index < len(content):
        if quote == '"' and content[index] == "\\":
            index += 2
            continue
        if content[index] == quote:
            if quote == "'" and content[index + 1 : index + 2] == "'":
                index += 2
                continue
            return index
        index += 1
    raise ValueError(f"line {number}: unterminated quoted string")


def _quoted(text: str, number: int) -> str:
    if text[0] == "'":
        return text[1:-1].replace("''", "'")
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {number}: unsupported escape in {text}") from exc
    return str(value)


def _scalar_or_flow(text: str, number: int) -> Any:
    if text[0] == "[" or text[0] == "{":
        return _flow(text, number)
    return _scalar(text, number)


def _scalar(text: str, number: int) -> Any:  # noqa: PLR0911 - one return per scalar type
    if text[:1] in ("'", '"'):
        end = _closing_quote(text, number)
        if end != len(text) - 1:
            raise ValueError(f"line {number}: unexpected text after the quoted string")
        return _quoted(text, number)
    if text.startswith(_UNSUPPORTED_STARTS):
        raise ValueError(f"line {number}: unsupported YAML syntax `{text}`")
    if text in _NULLS:
        return None
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    if _INT.fullmatch(text):
        return int(text)
    if _FLOAT.fullmatch(text):
        return float(text)
    return text


def _flow(text: str, number: int) -> Any:
    closing = "]" if text[0] == "[" else "}"
    if text[-1] != closing:
        raise ValueError(f"line {number}: multi-line flow collections are not supported")
    parts = _split_flow(text[1:-1], number)
    if text[0] == "[":
        return [_scalar(part, number) for part in parts]
    result: dict[str, Any] = {}
    for part in parts:
        key, rest = _split_key(part, number)
        result[key] = _scalar(rest, number) if rest else None
    return result


def _split_flow(inner: str, number: int) -> list[str]:
    parts: list[str] = []
    start = 0
    index = 0
    while index < len(inner):
        char = inner[index]
        if char in "'\"":
            index += _closing_quote(inner[index:], number)
        elif char in "[{":
            raise ValueError(f"line {number}: nested flow collections are not supported")
        elif char == ",":
            parts.append(inner[start:index].strip())
            start = index + 1
        index += 1
    last = inner[start:].strip()
    if last:
        parts.append(last)
    if any(not part for part in parts):
        raise ValueError(f"line {number}: empty entry in a flow collection")
    return parts
