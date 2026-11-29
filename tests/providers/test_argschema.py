from typing import Any

import pytest

from atrox.providers.schema import example_arguments, validate_arguments

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "count": {"type": "integer"},
        "ratio": {"type": "number"},
        "flag": {"type": "boolean"},
        "mode": {"type": "string", "enum": ["read", "write"]},
        "tags": {"type": "array", "items": {"type": "string"}},
        "opts": {
            "type": "object",
            "properties": {"depth": {"type": "integer"}},
            "required": ["depth"],
        },
        "maybe": {"type": ["integer", "null"]},
        "either": {"anyOf": [{"type": "integer"}, {"type": "array", "items": {"type": "integer"}}]},
    },
    "required": ["path"],
    "additionalProperties": False,
}


def test_valid_arguments_pass_unchanged() -> None:
    args = {
        "path": "a.txt",
        "count": 3,
        "ratio": 2,
        "flag": False,
        "mode": "read",
        "tags": ["x"],
        "opts": {"depth": 1},
        "maybe": None,
        "either": [1, 2],
    }
    result = validate_arguments(args, SCHEMA)
    assert result.ok
    assert result.value == args
    assert result.repairs == ()


@pytest.mark.parametrize(
    ("args", "expected", "repair"),
    [
        ({"path": "a", "count": "5"}, {"path": "a", "count": 5}, "from string to integer"),
        ({"path": "a", "count": 5.0}, {"path": "a", "count": 5}, "from number to integer"),
        ({"path": "a", "ratio": "0.5"}, {"path": "a", "ratio": 0.5}, "from string to number"),
        ({"path": "a", "ratio": "3"}, {"path": "a", "ratio": 3}, "from string to number"),
        ({"path": "a", "flag": "True"}, {"path": "a", "flag": True}, "to boolean"),
        ({"path": 12}, {"path": "12"}, "from integer to string"),
        ({"path": "a", "tags": '["x", "y"]'}, {"path": "a", "tags": ["x", "y"]}, "JSON string"),
        ({"path": "a", "opts": "{'depth': 2}"}, {"path": "a", "opts": {"depth": 2}}, "JSON string"),
        ({"path": "a", "count": None}, {"path": "a"}, "dropped null optional"),
        ({"path": "a", "mode": "READ"}, {"path": "a", "mode": "read"}, "listed value"),
        ({"path": "a", "either": "7"}, {"path": "a", "either": 7}, "to integer"),
        ({"path": "a", "opts": {"depth": "3"}}, {"path": "a", "opts": {"depth": 3}}, "opts.depth"),
    ],
)
def test_coercions(args: dict[str, Any], expected: dict[str, Any], repair: str) -> None:
    result = validate_arguments(args, SCHEMA)
    assert result.ok, result.errors
    assert result.value == expected
    assert any(repair in note for note in result.repairs), result.repairs


@pytest.mark.parametrize(
    ("args", "error"),
    [
        ({}, "missing required parameter `path`"),
        ({"path": "a", "count": "many"}, "`count` must be an integer, got string"),
        ({"path": "a", "count": True}, "`count` must be an integer, got boolean"),
        ({"path": "a", "count": 1.5}, "`count` must be an integer"),
        ({"path": "a", "flag": "maybe"}, "`flag` must be a boolean"),
        ({"path": True}, "`path` must be a string"),
        ({"path": "a", "mode": "append"}, '`mode` must be one of "read", "write"'),
        ({"path": "a", "tags": [1, {}]}, "`tags[1]` must be a string"),
        ({"path": "a", "tags": "x"}, "`tags` must be an array"),
        ({"path": "a", "opts": {}}, "missing required parameter `opts.depth`"),
        ({"path": "a", "pth": 1}, "unknown parameter `pth` (did you mean `path`?)"),
        ({"path": "a", "zzz": 1}, "unknown parameter `zzz`"),
        ({"path": "a", "either": "x"}, "`either` does not match any allowed form"),
        ({"path": None}, "`path` must be a string, got null"),
    ],
)
def test_errors(args: dict[str, Any], error: str) -> None:
    result = validate_arguments(args, SCHEMA)
    assert not result.ok
    assert any(error in message for message in result.errors), result.errors


def test_all_errors_are_reported_together() -> None:
    result = validate_arguments({"count": "x", "bogus": 1}, SCHEMA)
    assert len(result.errors) == 3


def test_extra_parameters_are_kept_unless_forbidden() -> None:
    result = validate_arguments({"a": 1, "b": "x"}, {"type": "object", "properties": {}})
    assert result.ok
    assert result.value == {"a": 1, "b": "x"}


def test_exact_type_wins_over_coercion_in_a_type_list() -> None:
    schema = {"type": "object", "properties": {"v": {"type": ["integer", "string"]}}}
    assert validate_arguments({"v": "5"}, schema).value == {"v": "5"}
    assert validate_arguments({"v": 5}, schema).value == {"v": 5}


def test_enum_does_not_confuse_true_with_one() -> None:
    schema = {"type": "object", "properties": {"v": {"enum": [1, 2]}}}
    assert not validate_arguments({"v": True}, schema).ok
    assert validate_arguments({"v": 1}, schema).ok


def test_schema_without_keywords_accepts_anything() -> None:
    assert validate_arguments({"x": [1, {"y": None}]}, {}).ok


def test_long_values_are_shortened_in_errors() -> None:
    result = validate_arguments({"path": "a", "count": "x" * 500}, SCHEMA)
    assert len(result.errors[0]) < 200


def test_example_arguments_cover_required_parameters() -> None:
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "n": {"type": "integer"},
            "r": {"type": "number"},
            "b": {"type": "boolean"},
            "mode": {"enum": ["read", "write"]},
            "tags": {"type": "array"},
            "opts": {"type": "object", "properties": {"d": {"type": "integer"}}, "required": ["d"]},
            "nothing": {"type": "null"},
            "any": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
            "optional": {"type": "string"},
        },
        "required": ["path", "n", "r", "b", "mode", "tags", "opts", "nothing", "any"],
    }
    example = example_arguments(schema)
    assert example == {
        "path": "<path>",
        "n": 1,
        "r": 1.0,
        "b": True,
        "mode": "read",
        "tags": [],
        "opts": {"d": 1},
        "nothing": None,
        "any": 1,
    }
    assert validate_arguments(example, schema).ok
    assert example_arguments({"type": "string"}) == {}
