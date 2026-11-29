r"""The JSONL codec: one envelope is one line of canonical JSON.

A line is a flat JSON object holding the envelope fields (``session_id``, ``seq``,
``ts``, ``protocol_version``) next to the event's own fields (``type`` and the
rest). It is written with ``atrox.core.canonical_json``, so the same envelope always
gives the same bytes: keys sorted, no insignificant whitespace, UTF-8 text as
itself. ``ts`` is always ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` (UTC, six fractional
digits).

Lines are separated by a single ``\n`` and never contain one. They may contain
other Unicode line separators (U+2028, U+0085) unescaped, so split a stream on
``\n`` only, not with ``str.splitlines``.

Decoding is forgiving where a newer writer may legitimately differ and strict
everywhere else:

* an unknown ``type`` decodes to :class:`~atrox.events.types.UnknownEvent`;
* a line with a ``protocol_version`` higher than ours decodes to ``UnknownEvent``
  whatever its type, because the meaning of known types may have changed;
* unknown top-level fields of a known type are ignored;
* anything else that does not fit (not JSON, not an object, a missing or mistyped
  field) raises ``ProtocolError``.
"""

import json
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any, Final, NoReturn

from pydantic import ValidationError

from atrox.core import ProtocolError, SerializationError, canonical_json
from atrox.events.types import (
    ENVELOPE_FIELDS,
    EVENT_TYPES,
    PROTOCOL_VERSION,
    Envelope,
    Event,
    UnknownEvent,
)

__all__ = ["decode", "decode_lines", "encode", "format_ts", "to_wire"]

_TS_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%S.%fZ"


def format_ts(ts: datetime) -> str:
    """Format a timezone-aware datetime the way the protocol writes ``ts``.

    Returns:
        ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` in UTC, always with six fractional digits.

    Raises:
        SerializationError: If ``ts`` has no timezone.
    """
    if ts.tzinfo is None:
        raise SerializationError("ts must be timezone-aware")
    return ts.astimezone(UTC).strftime(_TS_FORMAT)


def to_wire(envelope: Envelope) -> dict[str, Any]:
    """Return the flat JSON object for ``envelope`` (what :func:`encode` serialises).

    Raises:
        SerializationError: If an ``UnknownEvent`` carries a field named like an
            envelope field or ``type``.
    """
    event = envelope.event
    if isinstance(event, UnknownEvent):
        clash = sorted((ENVELOPE_FIELDS | {"type"}) & event.fields.keys())
        if clash:
            raise SerializationError(f"UnknownEvent fields use reserved names: {', '.join(clash)}")
        wire: dict[str, Any] = {**event.fields, "type": event.type}
    else:
        wire = event.model_dump(mode="json")
    wire["session_id"] = envelope.session_id
    wire["seq"] = envelope.seq
    wire["ts"] = format_ts(envelope.ts)
    wire["protocol_version"] = envelope.protocol_version
    return wire


def encode(envelope: Envelope) -> str:
    """Serialise ``envelope`` to one line of canonical JSON, without the newline.

    Raises:
        SerializationError: If the event holds a value with no deterministic JSON
            form (NaN, a lone surrogate, a non-JSON object in a ``dict`` field).
    """
    return canonical_json(to_wire(envelope))


def decode(line: str | bytes) -> Envelope:
    """Parse one line written by :func:`encode`.

    Args:
        line: One JSON object; surrounding whitespace is ignored. Bytes are read as
            UTF-8.

    Returns:
        The envelope. Its ``event`` is an ``UnknownEvent`` if the type is not known
        to this version or the line was written with a newer protocol version.

    Raises:
        ProtocolError: If the line is not a JSON object or a field is missing or
            invalid.
    """
    try:
        raw = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(f"event line is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProtocolError(f"event line is not a JSON object but {type(raw).__name__}")
    type_tag = raw.get("type")
    if not isinstance(type_tag, str) or not type_tag:
        raise ProtocolError("event line has no 'type' string")
    version = raw.get("protocol_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ProtocolError(f"{type_tag}: 'protocol_version' must be a positive integer")
    fields = {
        key: value for key, value in raw.items() if key not in ENVELOPE_FIELDS and key != "type"
    }
    event_class = EVENT_TYPES.get(type_tag) if version <= PROTOCOL_VERSION else None
    try:
        event: Event
        if event_class is None:
            event = UnknownEvent(type=type_tag, fields=fields)
        else:
            known = {k: v for k, v in fields.items() if k in event_class.model_fields}
            event = event_class.model_validate(known)
        return Envelope.model_validate(
            {
                "session_id": raw.get("session_id"),
                "seq": raw.get("seq"),
                "ts": raw.get("ts"),
                "protocol_version": version,
                "event": event,
            }
        )
    except ValidationError as exc:
        raise ProtocolError(f"invalid {type_tag} event: {_summary(exc)}") from exc


def decode_lines(lines: Iterable[str | bytes]) -> Iterator[Envelope]:
    """Decode a stream of lines, skipping blank ones.

    Raises:
        ProtocolError: On the first line that :func:`decode` rejects; the message
            names the line number (starting at 1).
    """
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            yield decode(line)
        except ProtocolError as exc:
            raise ProtocolError(f"line {number}: {exc}") from exc


def _reject_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def _summary(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or '<root>'}: {error['msg']}"
        for error in exc.errors(include_url=False, include_input=False)
    )
