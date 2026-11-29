r"""Lenient JSON parsing for tool-call arguments written by a model.

Local models produce JSON that is *almost* right: a trailing comma, single quotes,
a raw newline inside a string, a Python ``True``, a missing final brace.
:func:`repair_json` parses such text and reports every liberty it took, so the caller
can tell the engine that a repair happened (``docs/ARCHITECTURE.md`` section 6,
rule 6).

What is repaired:

* a Markdown code fence around the value, and prose before the first ``{`` / ``[``;
* single-quoted strings and unquoted object keys;
* trailing commas and a missing comma between two object members;
* raw control characters (newline, tab) inside a string;
* invalid escapes such as ``\'`` or ``\d`` (kept literally);
* an unescaped double quote inside a string, when what follows it cannot end a
  string (heuristic);
* Python literals ``True`` / ``False`` / ``None``;
* missing closing braces and brackets at the end of the text;
* extra text after the value.

What is **not** repaired: a string that is still open at the end of the text. That
is a value cut off in the middle (output limit reached), and running a tool with
half a command is worse than asking the model again.

Pure functions, no state.
"""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final

__all__ = ["JsonRepair", "repair_json"]

_FENCE: Final[re.Pattern[str]] = re.compile(
    r"\A\s*```[A-Za-z0-9_-]*[ \t]*\r?\n(?P<body>.*?)(?:\r?\n[ \t]*```\s*\Z|\Z)", re.DOTALL
)
_NUMBER: Final[re.Pattern[str]] = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_BARE_KEY: Final[re.Pattern[str]] = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
_LITERALS: Final[tuple[tuple[str, Any, str | None], ...]] = (
    ("true", True, None),
    ("false", False, None),
    ("null", None, None),
    ("True", True, "replaced Python literal True"),
    ("False", False, "replaced Python literal False"),
    ("None", None, "replaced Python literal None"),
)
_SIMPLE_ESCAPES: Final[Mapping[str, str]] = MappingProxyType(
    {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }
)
_HEX_DIGITS: Final[int] = 4
# Characters that may legally follow the closing quote of a string.
_AFTER_STRING: Final[frozenset[str]] = frozenset(",}]:")


@dataclass(frozen=True, slots=True)
class JsonRepair:
    """The outcome of a successful lenient parse.

    Attributes:
        value: The parsed JSON value.
        repairs: What had to be fixed, in the order it was found, without
            duplicates. Empty when the text was valid JSON.
        trailing: Text found after the value and ignored (stripped); empty when
            there was none.
    """

    value: Any
    repairs: tuple[str, ...] = ()
    trailing: str = ""


class _UnrepairableError(Exception):
    """Internal: the text cannot be read as JSON even leniently."""


def repair_json(text: str, *, allow_truncated: bool = True) -> JsonRepair | None:
    """Parse ``text`` as JSON, fixing common model mistakes.

    Args:
        text: The text to parse.
        allow_truncated: Whether missing closing braces/brackets at the end of the
            text may be added. Pass ``False`` when the model's output was cut off by
            the output limit: the value is then known to be incomplete.

    Returns:
        The value and the list of repairs, or ``None`` if the text is not
        recognisable as JSON.
    """
    try:
        return JsonRepair(json.loads(text))
    except (ValueError, RecursionError):
        pass
    repairs: list[str] = []
    body = text
    fence = _FENCE.match(body)
    if fence is not None:
        body = fence.group("body")
        repairs.append("removed code fence")
    start = _first_container(body)
    if start is None:
        return None
    if body[:start].strip():
        repairs.append("ignored text before the JSON value")
    parser = _Parser(body, start, allow_truncated=allow_truncated, repairs=repairs)
    try:
        value = parser.parse_value()
    except (_UnrepairableError, RecursionError):
        return None
    trailing = body[parser.pos :].strip()
    if trailing:
        repairs.append("ignored text after the JSON value")
    return JsonRepair(value, tuple(dict.fromkeys(repairs)), trailing)


def _first_container(text: str) -> int | None:
    positions = [pos for pos in (text.find("{"), text.find("[")) if pos >= 0]
    return min(positions) if positions else None


class _Parser:
    """Recursive-descent JSON parser that tolerates the mistakes listed above."""

    def __init__(self, text: str, pos: int, *, allow_truncated: bool, repairs: list[str]) -> None:
        self.text: Final[str] = text
        self.pos = pos
        self._allow_truncated: Final[bool] = allow_truncated
        self._repairs: Final[list[str]] = repairs

    def parse_value(self) -> Any:
        """Parse the value starting at ``pos`` and leave ``pos`` just after it."""
        self._skip_space()
        char = self._peek()
        if char == "{":
            return self._parse_object()
        if char == "[":
            return self._parse_array()
        if char in ('"', "'"):
            return self._parse_string()
        return self._parse_scalar()

    def _peek(self) -> str:
        return self.text[self.pos] if self.pos < len(self.text) else ""

    def _skip_space(self) -> None:
        while self.pos < len(self.text) and self.text[self.pos].isspace():
            self.pos += 1

    def _truncated(self, what: str) -> None:
        if not self._allow_truncated:
            raise _UnrepairableError
        self._repairs.append(f"closed unterminated {what}")

    def _parse_object(self) -> dict[str, Any]:
        self.pos += 1
        result: dict[str, Any] = {}
        while True:
            self._skip_space()
            char = self._peek()
            if char == "}":
                self.pos += 1
                return result
            if char == "":
                self._truncated("object")
                return result
            key = self._parse_key()
            self._skip_space()
            if self._peek() != ":":
                if self._peek() == "":
                    self._truncated("object")
                    return result
                raise _UnrepairableError
            self.pos += 1
            self._skip_space()
            if self._peek() == "":
                self._truncated("object")
                return result
            result[key] = self.parse_value()
            self._after_member("}")

    def _parse_array(self) -> list[Any]:
        self.pos += 1
        result: list[Any] = []
        while True:
            self._skip_space()
            char = self._peek()
            if char == "]":
                self.pos += 1
                return result
            if char == "":
                self._truncated("array")
                return result
            result.append(self.parse_value())
            self._after_member("]")

    def _after_member(self, closer: str) -> None:
        """Consume the separator after an object member or array item."""
        self._skip_space()
        char = self._peek()
        if char == ",":
            self.pos += 1
            self._skip_space()
            if self._peek() == closer:
                self._repairs.append("removed trailing comma")
        elif char in ('"', "'") and closer == "}":
            self._repairs.append("inserted missing comma")
        elif char not in (closer, ""):
            raise _UnrepairableError

    def _parse_key(self) -> str:
        if self._peek() in ('"', "'"):
            return self._parse_string()
        match = _BARE_KEY.match(self.text, self.pos)
        if match is None:
            raise _UnrepairableError
        self.pos = match.end()
        self._repairs.append("quoted unquoted key")
        return match.group()

    def _parse_string(self) -> str:
        quote = self._peek()
        if quote == "'":
            self._repairs.append("replaced single quotes")
        self.pos += 1
        out: list[str] = []
        while True:
            char = self._peek()
            if char == "":
                raise _UnrepairableError  # cut off inside a string: never guessed
            self.pos += 1
            if char == "\\":
                out.append(self._parse_escape(quote))
            elif char == quote:
                if self._closes_string():
                    return "".join(out)
                self._repairs.append("escaped unescaped quote inside string")
                out.append(char)
            else:
                if char < " ":
                    self._repairs.append("escaped raw control character inside string")
                out.append(char)

    def _closes_string(self) -> bool:
        """Whether the quote just read ends the string (look at what follows it)."""
        rest = self.text[self.pos :].lstrip()
        return rest == "" or rest[0] in _AFTER_STRING

    def _parse_escape(self, quote: str) -> str:
        char = self._peek()
        if char == "":
            raise _UnrepairableError
        self.pos += 1
        if char in _SIMPLE_ESCAPES:
            return _SIMPLE_ESCAPES[char]
        if char == quote:
            return char
        if char == "u":
            digits = self.text[self.pos : self.pos + _HEX_DIGITS]
            if len(digits) == _HEX_DIGITS and all(d in "0123456789abcdefABCDEF" for d in digits):
                self.pos += _HEX_DIGITS
                return self._join_surrogates(int(digits, 16))
        self._repairs.append("kept invalid escape sequence literally")
        return "\\" + char

    def _join_surrogates(self, code: int) -> str:
        """Return the character for ``code``, joining a UTF-16 surrogate pair."""
        high_start, low_start, low_end = 0xD800, 0xDC00, 0xDFFF
        if high_start <= code < low_start and self.text.startswith("\\u", self.pos):
            digits = self.text[self.pos + 2 : self.pos + 2 + _HEX_DIGITS]
            try:
                low = int(digits, 16) if len(digits) == _HEX_DIGITS else -1
            except ValueError:
                low = -1
            if low_start <= low <= low_end:
                self.pos += 2 + _HEX_DIGITS
                return chr(0x10000 + ((code - high_start) << 10) + (low - low_start))
        if high_start <= code <= low_end:
            self._repairs.append("replaced lone surrogate")
            return "�"
        return chr(code)

    def _parse_scalar(self) -> Any:
        for word, value, repair in _LITERALS:
            if self.text.startswith(word, self.pos):
                self.pos += len(word)
                if repair is not None:
                    self._repairs.append(repair)
                return value
        match = _NUMBER.match(self.text, self.pos)
        if match is None:
            raise _UnrepairableError
        self.pos = match.end()
        literal = match.group()
        return float(literal) if any(c in literal for c in ".eE") else int(literal)
