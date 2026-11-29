from typing import Any

import pytest

from atrox.providers.jsonrepair import repair_json


def test_valid_json_needs_no_repair() -> None:
    result = repair_json('{"a": [1, 2.5, true, null, "x\\ny"]}')
    assert result is not None
    assert result.value == {"a": [1, 2.5, True, None, "x\ny"]}
    assert result.repairs == ()


@pytest.mark.parametrize(
    ("text", "value", "repair"),
    [
        ('{"a": 1,}', {"a": 1}, "removed trailing comma"),
        ("[1, 2,]", [1, 2], "removed trailing comma"),
        ("{'a': 'b'}", {"a": "b"}, "replaced single quotes"),
        ("{'a': 'it\\'s'}", {"a": "it's"}, "replaced single quotes"),
        ('{a: 1, b-c: "x"}', {"a": 1, "b-c": "x"}, "quoted unquoted key"),
        ('{"cmd": "line1\nline2\tend"}', {"cmd": "line1\nline2\tend"}, "escaped raw control"),
        ('{"a": True, "b": False, "c": None}', {"a": True, "b": False, "c": None}, "Python"),
        ('{"a": {"b": [1, 2', {"a": {"b": [1, 2]}}, "closed unterminated array"),
        ('{"a": {"b": 1}', {"a": {"b": 1}}, "closed unterminated object"),
        ('{"a": 1, "b":', {"a": 1}, "closed unterminated object"),
        ('{"a": 1, "b"', {"a": 1}, "closed unterminated object"),
        ('{"a": 1}}', {"a": 1}, "ignored text after"),
        ('```json\n{"a": 1}\n```', {"a": 1}, "removed code fence"),
        ('```\n{"a": 1,}\n```', {"a": 1}, "removed code fence"),
        ('Here you go: {"a": 1}', {"a": 1}, "ignored text before"),
        ('{"a": 1 "b": 2}', {"a": 1, "b": 2}, "inserted missing comma"),
        ('{"p": "C:\\dir\\x"}', {"p": "C:\\dir\\x"}, "kept invalid escape"),
        ('{"c": "echo "hi" there"}', {"c": 'echo "hi" there'}, "escaped unescaped quote"),
        ('{"e": "\\ud83d\\ude00", f: 1}', {"e": "\U0001f600", "f": 1}, None),
        ('{"n": -1.5e3, "m": 10,}', {"n": -1500.0, "m": 10}, None),
    ],
)
def test_repairs(text: str, value: Any, repair: str | None) -> None:
    result = repair_json(text)
    assert result is not None
    assert result.value == value
    assert result.repairs
    if repair is not None:
        assert any(repair in note for note in result.repairs), result.repairs


@pytest.mark.parametrize(
    "text",
    [
        "",
        "no json here",
        '{"command": "rm -rf /tmp/bui',  # cut off inside a string: never guessed
        '{"a": @}',
        '{"a" 1}',
        "{1: 2}",
        '{"a": "x\\',
    ],
)
def test_unrepairable(text: str) -> None:
    assert repair_json(text) is None


def test_truncation_repair_can_be_refused() -> None:
    assert repair_json('{"a": {"b": 1}', allow_truncated=False) is None
    assert repair_json('{"a": [1, 2', allow_truncated=False) is None
    ok = repair_json('{"a": 1,}', allow_truncated=False)
    assert ok is not None
    assert ok.value == {"a": 1}


def test_repairs_are_listed_once_in_order() -> None:
    result = repair_json("{'a': 'b', 'c': 'd',}")
    assert result is not None
    assert result.repairs == ("replaced single quotes", "removed trailing comma")


def test_lone_surrogate_is_replaced() -> None:
    result = repair_json('{"a": "\\ud83d", b: 1}')
    assert result is not None
    assert result.value == {"a": "\ufffd", "b": 1}


def test_deep_nesting_does_not_crash() -> None:
    assert repair_json("[" * 100_000) is None
