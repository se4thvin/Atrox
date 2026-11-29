"""Normalise an MCP tool's input schema for Chat Completions function calling.

MCP servers send whatever their framework generates: ``$ref`` into ``$defs``,
``$schema`` headers, a missing ``properties`` object, boolean sub-schemas. Local
model servers turn the function schema into a grammar and into prompt text, and
both steps are far less forgiving than a JSON Schema validator. So before a schema
is advertised it is rewritten into the plain shape every server handles:

* the root is always ``{"type": "object", "properties": {...}}`` (a root with
  ``properties`` but no ``type`` is taken as an object); a root that is not an
  object schema becomes an empty one;
* local references (``#/$defs/x``, ``#/definitions/x``) are replaced by the schema
  they point to, and the definition tables are dropped; a reference that is
  recursive, external or dangling becomes ``{}`` ("anything"), keeping its
  description;
* a single-branch ``allOf`` is merged into its parent (pydantic emits it to attach
  a description to a reference), ``properties`` and ``required`` of both combined;
* header keywords (``$schema``, ``$id``, ``$comment``, ``$anchor`` ...) are
  removed, and so is ``title``: schema generators put one on every property
  (``"title": "Path"`` next to ``path``), which costs context and tells the model
  nothing the property name and description do not;
* ``const`` becomes a one-value ``enum``;
* boolean sub-schemas become ``{}`` / ``{"not": {}}``;
* ``required`` keeps only names that exist in ``properties``, without duplicates.

Everything else (descriptions, enums, ``anyOf``, formats, bounds, ``items``,
``additionalProperties``) is kept as sent, and so is the order of the properties.
The functions are pure: the input is never modified.
"""

from collections.abc import Mapping
from typing import Any, Final

__all__ = ["MAX_SCHEMA_DEPTH", "normalize_input_schema"]

MAX_SCHEMA_DEPTH: Final[int] = 32
"""Nesting depth after which a sub-schema is replaced by ``{}``."""

_DROPPED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "$schema",
        "$id",
        "$comment",
        "$anchor",
        "$dynamicAnchor",
        "$vocabulary",
        "$defs",
        "definitions",
        "title",
    }
)
# Keywords whose value is one sub-schema / a list of sub-schemas / a map of them.
_SCHEMA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SCHEMA_LIST_KEYS: Final[frozenset[str]] = frozenset({"anyOf", "oneOf", "allOf", "prefixItems"})
_SCHEMA_MAP_KEYS: Final[frozenset[str]] = frozenset(
    {"properties", "patternProperties", "dependentSchemas"}
)
_REF_PREFIXES: Final[tuple[str, ...]] = ("#/$defs/", "#/definitions/")
# Keywords that may sit next to ``$ref`` and should survive its replacement.
_REF_SIBLINGS: Final[tuple[str, ...]] = ("description", "default")


def normalize_input_schema(schema: object) -> dict[str, Any]:
    """Return a function-calling-safe copy of an MCP tool's ``inputSchema``.

    Args:
        schema: The schema as received from the server (any JSON value).

    Returns:
        An ``object`` schema with a ``properties`` mapping; see the module
        docstring for the rewrites applied.
    """
    if not isinstance(schema, Mapping):
        return {"type": "object", "properties": {}}
    definitions: dict[str, Any] = {}
    for table in ("definitions", "$defs"):
        entries = schema.get(table)
        if isinstance(entries, Mapping):
            definitions.update({str(name): value for name, value in entries.items()})
    root = _normalize(schema, definitions, (), 0)
    if "type" not in root and isinstance(root.get("properties"), dict):
        root = {"type": "object", **root}  # an object schema that leaves `type` implied
    if root.get("type") != "object":
        # A root that is `{}`, an array, or a union: not something a function
        # call can carry. An object-typed union (`type: ["object", "null"]`) too.
        kept: dict[str, Any] = {key: root[key] for key in ("description",) if key in root}
        root = {"type": "object", "properties": {}, **kept}
    properties = root.get("properties")
    if not isinstance(properties, dict):
        root["properties"] = {}
    return root


def _normalize(
    schema: object, definitions: Mapping[str, Any], resolving: tuple[str, ...], depth: int
) -> dict[str, Any]:
    """Normalise one (sub-)schema. ``resolving`` is the chain of references being expanded."""
    if schema is False:
        return {"not": {}}
    if not isinstance(schema, Mapping) or depth > MAX_SCHEMA_DEPTH:
        return {}
    if "$ref" in schema:
        return _resolve(schema, definitions, resolving, depth)

    result: dict[str, Any] = {}
    for raw_key, value in schema.items():
        key = str(raw_key)
        if key in _DROPPED_KEYS:
            continue
        if key in _SCHEMA_KEYS:
            # `additionalProperties: false` and friends stay booleans.
            result[key] = (
                value
                if isinstance(value, bool)
                else _normalize(value, definitions, resolving, depth + 1)
            )
        elif key in _SCHEMA_LIST_KEYS and isinstance(value, list):
            result[key] = [_normalize(item, definitions, resolving, depth + 1) for item in value]
        elif key in _SCHEMA_MAP_KEYS and isinstance(value, Mapping):
            result[key] = {
                str(name): _normalize(item, definitions, resolving, depth + 1)
                for name, item in value.items()
            }
        elif key == "const":
            result.setdefault("enum", [value])
        else:
            result[key] = value

    result = _merge_single_all_of(result)
    _clean_required(result)
    return result


def _merge_single_all_of(schema: dict[str, Any]) -> dict[str, Any]:
    """Fold a one-branch ``allOf`` into ``schema``; other schemas are returned as they are."""
    branches = schema.get("allOf")
    if not isinstance(branches, list) or len(branches) != 1:
        return schema
    branch: dict[str, Any] = branches[0]
    merged = {**branch, **{key: value for key, value in schema.items() if key != "allOf"}}
    # Both sides may describe properties; neither side's may be lost.
    ours, theirs = schema.get("properties"), branch.get("properties")
    if isinstance(ours, dict) and isinstance(theirs, dict):
        merged["properties"] = {**theirs, **ours}
    required = [*_strings(branch.get("required")), *_strings(schema.get("required"))]
    if required:
        merged["required"] = required
    return merged


def _resolve(
    schema: Mapping[Any, Any],
    definitions: Mapping[str, Any],
    resolving: tuple[str, ...],
    depth: int,
) -> dict[str, Any]:
    """Replace a ``$ref`` schema by its target, keeping the annotations next to it."""
    reference = schema["$ref"]
    siblings = {key: schema[key] for key in _REF_SIBLINGS if key in schema}
    name = _definition_name(reference)
    if name is None or name not in definitions or name in resolving:
        return siblings
    target = _normalize(definitions[name], definitions, (*resolving, name), depth + 1)
    return {**target, **siblings}


def _definition_name(reference: object) -> str | None:
    if not isinstance(reference, str):
        return None
    for prefix in _REF_PREFIXES:
        if reference.startswith(prefix):
            # JSON Pointer escapes: ~1 is "/", ~0 is "~".
            return reference[len(prefix) :].replace("~1", "/").replace("~0", "~")
    return None


def _strings(value: object) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _clean_required(schema: dict[str, Any]) -> None:
    required = schema.get("required")
    if required is None:
        return
    properties = schema.get("properties")
    if not isinstance(required, list) or not isinstance(properties, dict):
        if not isinstance(required, list):
            del schema["required"]
        return
    kept: list[str] = []
    for name in required:
        if isinstance(name, str) and name in properties and name not in kept:
            kept.append(name)
    if kept:
        schema["required"] = kept
    else:
        del schema["required"]
