"""Tool names and schema normalisation."""

import re
from typing import Any

import pytest

from atrox.extensions.mcp import normalize_input_schema, qualified_names, sanitize_name_part
from atrox.extensions.mcp.naming import MAX_TOOL_NAME_CHARS
from atrox.extensions.mcp.schema import MAX_SCHEMA_DEPTH

VALID_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")

# --- names --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("github", "github"),
        ("my-server_2", "my-server_2"),
        ("my server", "my_server"),
        ("a.b/c:d", "a_b_c_d"),
        ("søk", "s_k"),
        ("", "_"),
    ],
)
def test_sanitize_name_part(text: str, expected: str) -> None:
    assert sanitize_name_part(text) == expected


def test_plain_names_follow_the_claude_convention() -> None:
    names = qualified_names([("github", "search_issues"), ("files", "read")])
    assert names == {
        ("github", "search_issues"): "mcp__github__search_issues",
        ("files", "read"): "mcp__files__read",
    }


def test_names_do_not_depend_on_the_order_of_the_pairs() -> None:
    pairs = [("b", "x"), ("a", "y"), ("a b", "z"), ("a_b", "z")]
    assert qualified_names(pairs) == qualified_names(reversed(pairs))


def test_long_names_are_cut_and_stay_unique() -> None:
    first = ("server", "t" * 100)
    second = ("server", "t" * 100 + "x")
    names = qualified_names([first, second])
    assert len(set(names.values())) == 2
    for name in names.values():
        assert len(name) == MAX_TOOL_NAME_CHARS
        assert VALID_NAME.fullmatch(name)
        assert name.startswith("mcp__server__ttt")


def test_colliding_names_all_get_a_suffix() -> None:
    # Different pairs, same plain name: lossy sanitising and an ambiguous separator.
    names = qualified_names([("a b", "t"), ("a_b", "t"), ("a", "b__c"), ("a__b", "c"), ("ok", "t")])
    assert names[("ok", "t")] == "mcp__ok__t"
    clashing = [names[("a b", "t")], names[("a_b", "t")]]
    assert all(re.fullmatch(r"mcp__a_b__t_[0-9a-f]{8}", name) for name in clashing)
    ambiguous = [names[("a", "b__c")], names[("a__b", "c")]]
    assert all(re.fullmatch(r"mcp__a__b__c_[0-9a-f]{8}", name) for name in ambiguous)
    assert len(set(names.values())) == len(names)


def test_a_suffix_is_stable_when_unrelated_tools_come_and_go() -> None:
    before = qualified_names([("a b", "t"), ("a_b", "t")])
    after = qualified_names([("a b", "t"), ("a_b", "t"), ("zzz", "other")])
    assert before[("a b", "t")] == after[("a b", "t")]


def test_a_name_crafted_to_match_a_suffixed_name_cannot_shadow_it() -> None:
    honest = qualified_names([("a b", "t"), ("a_b", "t")])
    target = honest[("a b", "t")]  # mcp__a_b__t_<digest>
    crafted = ("a_b", target.removeprefix("mcp__a_b__"))
    names = qualified_names([("a b", "t"), ("a_b", "t"), crafted])
    assert len(set(names.values())) == 3
    assert all(VALID_NAME.fullmatch(name) for name in names.values())


def test_duplicate_pairs_are_one_entry() -> None:
    assert qualified_names([("s", "t"), ("s", "t")]) == {("s", "t"): "mcp__s__t"}


# --- schemas ------------------------------------------------------------------------


@pytest.mark.parametrize("schema", [None, "text", [], 3, True, {}, {"type": "array"}])
def test_a_root_that_is_not_an_object_schema_becomes_an_empty_one(schema: object) -> None:
    assert normalize_input_schema(schema) == {"type": "object", "properties": {}}


def test_missing_properties_are_added_and_headers_removed() -> None:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "x",
        "title": "Args",
        "type": "object",
        "description": "kept",
    }
    assert normalize_input_schema(schema) == {
        "type": "object",
        "description": "kept",
        "properties": {},
    }


def test_references_are_inlined_and_definition_tables_dropped() -> None:
    schema = {
        "type": "object",
        "properties": {
            "where": {"$ref": "#/$defs/Point", "description": "the place"},
            "old": {"$ref": "#/definitions/Legacy"},
            "many": {"type": "array", "items": {"$ref": "#/$defs/Point"}},
        },
        "required": ["where"],
        "$defs": {
            "Point": {
                "title": "Point",
                "type": "object",
                "properties": {"x": {"type": "number", "title": "X"}},
                "required": ["x"],
            }
        },
        "definitions": {"Legacy": {"type": "string"}},
    }
    point = {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}
    assert normalize_input_schema(schema) == {
        "type": "object",
        "properties": {
            "where": {**point, "description": "the place"},
            "old": {"type": "string"},
            "many": {"type": "array", "items": point},
        },
        "required": ["where"],
    }


def test_recursive_external_and_dangling_references_become_anything() -> None:
    schema = {
        "type": "object",
        "properties": {
            "tree": {"$ref": "#/$defs/Node"},
            "remote": {"$ref": "https://example.com/schema.json", "description": "far"},
            "gone": {"$ref": "#/$defs/Missing"},
            "odd": {"$ref": 7},
        },
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
            }
        },
    }
    result = normalize_input_schema(schema)
    assert result["properties"]["tree"] == {
        "type": "object",
        "properties": {"children": {"type": "array", "items": {}}},
    }
    assert result["properties"]["remote"] == {"description": "far"}
    assert result["properties"]["gone"] == {}
    assert result["properties"]["odd"] == {}
    assert "$ref" not in repr(result)


def test_json_pointer_escapes_in_reference_names() -> None:
    schema = {
        "type": "object",
        "properties": {"v": {"$ref": "#/$defs/a~1b~0c"}},
        "$defs": {"a/b~c": {"type": "integer"}},
    }
    assert normalize_input_schema(schema)["properties"]["v"] == {"type": "integer"}


def test_single_branch_all_of_is_merged_and_const_becomes_enum() -> None:
    schema = {
        "type": "object",
        "properties": {
            "mode": {"allOf": [{"$ref": "#/$defs/Mode"}], "description": "how"},
            "kind": {"const": "fixed"},
            "both": {"allOf": [{"type": "string"}, {"minLength": 1}]},
        },
        "$defs": {"Mode": {"type": "string", "enum": ["a", "b"]}},
    }
    properties = normalize_input_schema(schema)["properties"]
    assert properties["mode"] == {"type": "string", "enum": ["a", "b"], "description": "how"}
    assert properties["kind"] == {"enum": ["fixed"]}
    assert properties["both"] == {"allOf": [{"type": "string"}, {"minLength": 1}]}


def test_boolean_subschemas_and_additional_properties() -> None:
    schema = {
        "type": "object",
        "properties": {"anything": True, "nothing": False},
        "additionalProperties": False,
    }
    assert normalize_input_schema(schema) == {
        "type": "object",
        "properties": {"anything": {}, "nothing": {"not": {}}},
        "additionalProperties": False,
    }


def test_required_keeps_only_existing_properties_once() -> None:
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
        "required": ["b", "ghost", "b", 3, "a"],
    }
    assert normalize_input_schema(schema)["required"] == ["b", "a"]
    schema["required"] = ["ghost"]
    assert "required" not in normalize_input_schema(schema)
    schema["required"] = "a"
    assert "required" not in normalize_input_schema(schema)


def test_a_property_named_like_a_keyword_survives() -> None:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}, "$id": {"type": "string"}, "const": {}},
        "required": ["title"],
    }
    assert normalize_input_schema(schema) == schema


def test_unions_formats_and_order_are_kept() -> None:
    schema = {
        "type": "object",
        "properties": {
            "z": {"anyOf": [{"type": "string", "format": "uri"}, {"type": "null"}]},
            "a": {"type": "integer", "minimum": 0, "default": 3},
        },
    }
    result = normalize_input_schema(schema)
    assert result == schema
    assert list(result["properties"]) == ["z", "a"]


def test_the_input_is_not_modified() -> None:
    schema: dict[str, Any] = {
        "type": "object",
        "title": "T",
        "properties": {"a": {"$ref": "#/$defs/A"}},
        "$defs": {"A": {"type": "string"}},
    }
    snapshot = repr(schema)
    result = normalize_input_schema(schema)
    result["properties"]["a"]["type"] = "changed"
    assert repr(schema) == snapshot


def test_very_deep_schemas_are_cut_off() -> None:
    schema: dict[str, Any] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH + 10):
        schema = {"type": "array", "items": schema}
    result = normalize_input_schema({"type": "object", "properties": {"deep": schema}})
    depth = 0
    node = result["properties"]["deep"]
    while "items" in node:
        node = node["items"]
        depth += 1
    assert node == {}
    assert depth <= MAX_SCHEMA_DEPTH


def test_a_root_with_properties_but_no_type_is_an_object() -> None:
    schema = {"properties": {"path": {"type": "string"}}, "required": ["path"]}
    assert normalize_input_schema(schema) == {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }


def test_single_branch_all_of_keeps_the_properties_of_both_sides() -> None:
    schema = {
        "type": "object",
        "properties": {"own": {"type": "string"}, "both": {"type": "integer"}},
        "required": ["own"],
        "allOf": [
            {
                "properties": {"inherited": {"type": "boolean"}, "both": {"type": "string"}},
                "required": ["inherited"],
            }
        ],
    }
    assert normalize_input_schema(schema) == {
        "type": "object",
        "properties": {
            "inherited": {"type": "boolean"},
            "both": {"type": "integer"},
            "own": {"type": "string"},
        },
        "required": ["inherited", "own"],
    }
