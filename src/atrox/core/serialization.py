"""Deterministic JSON for everything that is sent to a model or stored in a session.

Local model servers cache the prompt by token prefix: if one byte of an earlier
message changes, the whole prompt is read again (``docs/ARCHITECTURE.md`` section 6,
rule 3). So the same value must always serialise to the same bytes.
:func:`canonical_json` guarantees that:

* object keys are sorted (by Unicode code point) and must be strings;
* no insignificant whitespace: separators are ``,`` and ``:``;
* non-ASCII text is written as itself (``ensure_ascii=False``), which is also what
  tokenises best; the result is always encodable as UTF-8;
* floats use Python's shortest round-trip ``repr`` (``0.1`` -> ``0.1``, ``1.0`` ->
  ``1.0``, never locale- or precision-dependent); ``-0.0`` is written as ``0.0``;
* ``NaN`` and the infinities are rejected, as are sets (no order) and any type with
  no single obvious JSON form (bytes, datetimes, paths, arbitrary objects);
* a value nested deeper than :data:`MAX_JSON_DEPTH` levels is rejected (so is a
  reference cycle, which is nested without end). The bound is checked, not left to
  the interpreter's recursion limit: hostile input (an MCP tool schema thousands of
  levels deep) must not drive the walk to that limit, because whatever else runs
  at that depth (a garbage-collector pass running finalizers, a weakref callback)
  then fails with ``RecursionError`` and its clean-up is lost.

Accepted input: ``None``, ``bool``, ``int``, ``float``, ``str``, lists and tuples,
mappings with string keys, enums (by value) and pydantic models (dumped in JSON
mode; inside a model, pydantic's own encoders apply). Dataclasses are not
accepted: a codec that owns them (the events layer) converts them to mappings
first, so field naming stays its decision.
"""

import json
import math
from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any, Final

from pydantic import BaseModel, TypeAdapter, ValidationError

from atrox.core.errors import SerializationError
from atrox.core.messages import Message

__all__ = [
    "MAX_JSON_DEPTH",
    "canonical_json",
    "dump_message",
    "dump_messages",
    "load_message",
    "load_messages",
    "nested_deeper_than",
]

MAX_JSON_DEPTH: Final[int] = 256
"""Most levels of nested arrays and objects :func:`canonical_json` accepts."""

_MESSAGE: Final[TypeAdapter[Message]] = TypeAdapter(Message)
_MESSAGES: Final[TypeAdapter[tuple[Message, ...]]] = TypeAdapter(tuple[Message, ...])


def canonical_json(obj: object) -> str:
    """Serialise ``obj`` to JSON so that equal input always gives identical output.

    Args:
        obj: A JSON-compatible value, enum or pydantic model (see module docstring).

    Returns:
        Compact JSON text with sorted keys.

    Raises:
        SerializationError: If ``obj`` contains a value with no deterministic JSON
            form: NaN or infinity, a non-string key, a set, an unsupported type,
            nesting deeper than :data:`MAX_JSON_DEPTH` levels (also a reference
            cycle), or text that cannot be encoded as UTF-8.
    """
    try:
        text = json.dumps(
            _normalize(obj, "$", 0),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SerializationError(f"text is not valid Unicode: {exc.reason}") from exc
    return text


def nested_deeper_than(value: object, limit: int) -> bool:
    """Return whether ``value`` has more than ``limit`` levels of nested containers.

    Mappings, lists and tuples count as levels. The walk is iterative, so any value
    can be checked, however deep (a reference cycle counts as deeper than any
    limit), without the stack growing. It stops at the first path past ``limit``.
    """
    pending: list[tuple[object, int]] = [(value, 0)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, Mapping):
            children: Iterable[object] = item.values()
        elif isinstance(item, list | tuple):
            children = item
        else:
            continue
        if depth >= limit:
            return True
        pending.extend((child, depth + 1) for child in children)
    return False


def _normalize(obj: object, path: str, depth: int) -> Any:  # noqa: PLR0911 - one return per JSON type
    """Return ``obj`` as plain JSON data (dict/list/str/int/float/bool/None).

    ``depth`` is the number of arrays and objects ``obj`` sits in.
    """
    if obj is None or isinstance(obj, bool | str):
        return obj
    if isinstance(obj, Enum):
        return _normalize(obj.value, path, depth)
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise SerializationError(f"{path}: {obj!r} is not representable in JSON")
        return float(obj) + 0.0  # -0.0 + 0.0 == 0.0
    if isinstance(obj, BaseModel):
        return _normalize(obj.model_dump(mode="json"), path, depth)
    if isinstance(obj, Mapping | list | tuple) and depth >= MAX_JSON_DEPTH:
        raise SerializationError(
            f"value is nested deeper than {MAX_JSON_DEPTH} levels or contains a cycle"
        )
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if not isinstance(key, str):
                raise SerializationError(f"{path}: object key {key!r} is not a string")
            out[key] = _normalize(value, f"{path}.{key}", depth + 1)
        return out
    if isinstance(obj, list | tuple):
        return [_normalize(item, f"{path}[{index}]", depth + 1) for index, item in enumerate(obj)]
    raise SerializationError(
        f"{path}: {type(obj).__name__} has no deterministic JSON representation"
    )


def dump_message(message: Message) -> str:
    """Serialise one message to canonical JSON (one line, for JSONL session logs).

    Every field is written, defaults included, so the output does not depend on how
    the message was constructed.
    """
    return canonical_json(_MESSAGE.dump_python(message, mode="json"))


def dump_messages(messages: Iterable[Message]) -> str:
    """Serialise messages to one canonical JSON array."""
    return canonical_json(_MESSAGES.dump_python(tuple(messages), mode="json"))


def load_message(data: str | bytes) -> Message:
    """Parse one message written by :func:`dump_message`.

    Raises:
        SerializationError: If ``data`` is not JSON or not a valid message.
    """
    try:
        return _MESSAGE.validate_json(data)
    except ValidationError as exc:
        raise SerializationError(f"invalid message: {_summary(exc)}") from exc


def load_messages(data: str | bytes) -> tuple[Message, ...]:
    """Parse a JSON array written by :func:`dump_messages`.

    Raises:
        SerializationError: If ``data`` is not JSON or not a list of valid messages.
    """
    try:
        return _MESSAGES.validate_json(data)
    except ValidationError as exc:
        raise SerializationError(f"invalid message list: {_summary(exc)}") from exc


def _summary(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
        for error in exc.errors(include_url=False, include_input=False)
    )
