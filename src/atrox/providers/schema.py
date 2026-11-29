"""A small JSON Schema validator for tool-call arguments.

Tool parameter schemas use a narrow part of JSON Schema, so this module checks that
part and nothing else (no new dependency): ``type`` (also a list of types),
``properties``, ``required``, ``additionalProperties: false``, ``items``, ``enum``
and ``anyOf`` / ``oneOf``. Unknown keywords are ignored, so a richer schema never
makes a valid call fail.

Validation also *coerces* the harmless type slips local models make, and reports
each one as a repair:

* a number or boolean written as a string (``"5"`` for an integer, ``"true"``);
* a whole-number float for an integer (``5.0``);
* an array or object written as a JSON string (``"[1, 2]"``);
* a number where a string is expected (``5`` -> ``"5"``);
* ``null`` for an optional parameter (the parameter is dropped);
* an enum value in the wrong letter case.

Everything else is an error, worded for the model.

Pure functions, no state.
"""

import difflib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from atrox.providers.jsonrepair import repair_json

__all__ = ["Validation", "example_arguments", "validate_arguments"]

_INT: Final[re.Pattern[str]] = re.compile(r"[+-]?\d+")
_FLOAT: Final[re.Pattern[str]] = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_TRUE: Final[frozenset[str]] = frozenset({"true", "yes"})
_FALSE: Final[frozenset[str]] = frozenset({"false", "no"})
_PREVIEW_CHARS: Final[int] = 60
_MAX_EXAMPLE_DEPTH: Final[int] = 3


@dataclass(frozen=True, slots=True)
class Validation:
    """The result of checking arguments against a schema.

    Attributes:
        value: The arguments after coercion. Meaningful only when ``errors`` is
            empty.
        repairs: Coercions that were applied.
        errors: Problems that could not be fixed, worded for the model. Empty
            means the arguments are valid.
    """

    value: dict[str, Any]
    repairs: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether the arguments are valid (after the listed repairs)."""
        return not self.errors


class _MismatchError(Exception):
    """Internal: a value does not match one candidate type."""


@dataclass(slots=True)
class _Report:
    repairs: list[str]
    errors: list[str]


def validate_arguments(arguments: Mapping[str, Any], schema: Mapping[str, Any]) -> Validation:
    """Check ``arguments`` against a tool's parameter ``schema``.

    Args:
        arguments: The parsed arguments of a tool call.
        schema: The tool's ``parameters`` (an ``object`` JSON Schema).

    Returns:
        The coerced arguments with the repairs made and the errors found.
    """
    report = _Report([], [])
    value = _check_object(dict(arguments), schema, "", report)
    return Validation(value, tuple(report.repairs), tuple(report.errors))


def example_arguments(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Build a minimal valid-looking arguments object for ``schema``.

    Only required parameters are included. Used in the feedback sent to the model
    after a failed call.
    """
    example = _example(schema, "value", 0)
    return example if isinstance(example, dict) else {}


def _example(schema: Mapping[str, Any], name: str, depth: int) -> Any:  # noqa: PLR0911
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return enum[0]
    kind = _first_type(schema)
    if kind == "object":
        if depth >= _MAX_EXAMPLE_DEPTH:
            return {}
        properties = _properties(schema)
        return {key: _example(properties.get(key, {}), key, depth + 1) for key in _required(schema)}
    if kind == "array":
        return []
    if kind == "integer":
        return 1
    if kind == "number":
        return 1.0
    if kind == "boolean":
        return True
    if kind == "null":
        return None
    return f"<{name}>"


def _first_type(schema: Mapping[str, Any]) -> str:
    types = _types(schema)
    if types:
        return types[0]
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options and isinstance(options[0], Mapping):
            return _first_type(options[0])
    return "string"


def _types(schema: Mapping[str, Any]) -> tuple[str, ...]:
    declared = schema.get("type")
    if isinstance(declared, str):
        return (declared,)
    if isinstance(declared, list):
        return tuple(item for item in declared if isinstance(item, str))
    if "properties" in schema or "required" in schema:
        return ("object",)
    return ()


def _properties(schema: Mapping[str, Any]) -> Mapping[str, Mapping[str, Any]]:
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return {}
    return {key: value for key, value in properties.items() if isinstance(value, Mapping)}


def _required(schema: Mapping[str, Any]) -> tuple[str, ...]:
    required = schema.get("required")
    if not isinstance(required, list):
        return ()
    return tuple(item for item in required if isinstance(item, str))


def _label(path: str) -> str:
    return f"`{path}`" if path else "the arguments"


def _preview(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 3] + "..."


def _kind(value: Any) -> str:  # noqa: PLR0911 - one return per JSON type
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _check(value: Any, schema: Mapping[str, Any], path: str, report: _Report) -> Any:
    """Validate ``value`` and return it, possibly coerced; problems go to ``report``."""
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            return _check_any(value, options, path, report)
    types = _types(schema)
    if types:
        value = _check_types(value, types, schema, path, report)
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        value = _check_enum(value, enum, path, report)
    return value


def _check_any(value: Any, options: Sequence[Any], path: str, report: _Report) -> Any:
    for option in options:
        if not isinstance(option, Mapping):
            continue
        trial = _Report([], [])
        result = _check(value, option, path, trial)
        if not trial.errors:
            report.repairs.extend(trial.repairs)
            return result
    report.errors.append(f"{_label(path)} does not match any allowed form, got {_preview(value)}")
    return value


def _check_enum(value: Any, enum: Sequence[Any], path: str, report: _Report) -> Any:
    if any(type(item) is type(value) and item == value for item in enum):
        return value
    if isinstance(value, str):
        folded = [item for item in enum if isinstance(item, str) and item.lower() == value.lower()]
        if len(folded) == 1:
            report.repairs.append(f"changed {_label(path)} to the listed value {folded[0]!r}")
            return folded[0]
    allowed = ", ".join(_preview(item) for item in enum)
    report.errors.append(f"{_label(path)} must be one of {allowed}; got {_preview(value)}")
    return value


def _check_types(
    value: Any, types: Sequence[str], schema: Mapping[str, Any], path: str, report: _Report
) -> Any:
    # Exact matches first, so "5" stays a string under ["integer", "string"].
    for exact in (True, False):
        for kind in types:
            repairs: list[str] = []
            try:
                coerced = _as_type(value, kind, path, repairs, exact=exact)
            except _MismatchError:
                continue
            report.repairs.extend(repairs)
            if kind == "object":
                return _check_object(coerced, schema, path, report)
            if kind == "array":
                return _check_array(coerced, schema, path, report)
            return coerced
    expected = " or ".join(_article(kind) for kind in types)
    report.errors.append(f"{_label(path)} must be {expected}, got {_kind(value)} {_preview(value)}")
    return value


def _article(kind: str) -> str:
    return f"an {kind}" if kind[:1] in "aeiou" else f"a {kind}"


def _as_type(  # noqa: PLR0911, PLR0912 - one branch per JSON type
    value: Any, kind: str, path: str, repairs: list[str], *, exact: bool
) -> Any:
    """Return ``value`` as JSON type ``kind`` or raise ``_MismatchError``."""
    actual = _kind(value)
    if actual == kind or (kind == "number" and actual == "integer"):
        return value
    if exact:
        raise _MismatchError
    note = f"converted {_label(path)} from {actual} to {kind}"
    if kind == "integer":
        if isinstance(value, float) and value.is_integer():
            repairs.append(note)
            return int(value)
        if isinstance(value, str) and _INT.fullmatch(value.strip()):
            repairs.append(note)
            return int(value.strip())
    elif kind == "number":
        if isinstance(value, str) and _FLOAT.fullmatch(value.strip()):
            repairs.append(note)
            text = value.strip()
            return int(text) if _INT.fullmatch(text) else float(text)
    elif kind == "boolean":
        if isinstance(value, str) and value.strip().lower() in _TRUE | _FALSE:
            repairs.append(note)
            return value.strip().lower() in _TRUE
    elif kind == "string":
        if isinstance(value, int | float) and not isinstance(value, bool):
            repairs.append(note)
            return json.dumps(value)
    elif kind in ("array", "object") and isinstance(value, str):
        parsed = repair_json(value)
        wanted: type = list if kind == "array" else dict
        if parsed is not None and isinstance(parsed.value, wanted):
            repairs.append(f"parsed {_label(path)} from a JSON string")
            return parsed.value
    raise _MismatchError


def _check_array(
    value: list[Any], schema: Mapping[str, Any], path: str, report: _Report
) -> list[Any]:
    items = schema.get("items")
    if not isinstance(items, Mapping):
        return value
    return [_check(item, items, f"{path}[{index}]", report) for index, item in enumerate(value)]


def _check_object(
    value: dict[str, Any], schema: Mapping[str, Any], path: str, report: _Report
) -> dict[str, Any]:
    properties = _properties(schema)
    required = _required(schema)
    prefix = f"{path}." if path else ""
    result: dict[str, Any] = {}
    for key, item in value.items():
        child = f"{prefix}{key}"
        if key not in properties:
            if schema.get("additionalProperties") is False:
                report.errors.append(_unknown_parameter(child, key, properties))
            else:
                result[key] = item
            continue
        if item is None and key not in required and "null" not in _types(properties[key]):
            report.repairs.append(f"dropped null optional parameter `{child}`")
            continue
        result[key] = _check(item, properties[key], child, report)
    report.errors.extend(
        f"missing required parameter `{prefix}{key}`" for key in required if key not in value
    )
    return result


def _unknown_parameter(path: str, key: str, properties: Mapping[str, Any]) -> str:
    message = f"unknown parameter `{path}`"
    close = difflib.get_close_matches(key, list(properties), n=1)
    if close:
        return f"{message} (did you mean `{close[0]}`?)"
    return message
