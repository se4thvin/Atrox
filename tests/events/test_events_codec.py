import json
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import pytest
from pydantic import ValidationError

from atrox.core import (
    AssistantMessage,
    ProtocolError,
    SerializationError,
    SessionId,
    TextPart,
    ToolCallId,
    ToolCallPart,
    TurnId,
    canonical_json,
)
from atrox.events import (
    ENVELOPE_FIELDS,
    EVENT_TYPES,
    PROTOCOL_VERSION,
    Envelope,
    Event,
    ModelReasoningDelta,
    ModelResponseComplete,
    ModelTextDelta,
    ModelToolCallComplete,
    ModelToolCallDelta,
    ToolOutputChunk,
    TurnStarted,
    UnknownEvent,
    UnknownPart,
    WarningEvent,
    decode,
    decode_lines,
    encode,
    format_ts,
    to_wire,
)
from atrox.events.testing import SAMPLE_SESSION_ID, sample_envelopes, sample_events

SES = SAMPLE_SESSION_ID
TURN = TurnId("turn_1")
TS = datetime(2026, 1, 2, 3, 4, 5, 678900, tzinfo=UTC)


def envelope(event: Event, seq: int = 1) -> Envelope:
    return Envelope(session_id=SES, seq=seq, ts=TS, event=event)


def line(**overrides: Any) -> str:
    data: dict[str, Any] = {
        "type": "turn.started",
        "turn_id": "turn_1",
        "session_id": SES,
        "seq": 7,
        "ts": "2026-01-02T03:04:05.678900Z",
        "protocol_version": 1,
    }
    data.update(overrides)
    return json.dumps({k: v for k, v in data.items() if v is not ...})


# --- the type set -------------------------------------------------------------------


def test_samples_cover_every_event_type_exactly_once() -> None:
    types = [event.type for event in sample_events()]
    assert sorted(types) == sorted(EVENT_TYPES)


def test_registry_maps_tags_to_their_classes() -> None:
    for tag, cls in EVENT_TYPES.items():
        assert cls.model_fields["type"].default == tag
        assert issubclass(cls, Event)
    assert "unknown" not in EVENT_TYPES
    with pytest.raises(TypeError):
        EVENT_TYPES["x"] = TurnStarted  # type: ignore[index]


def test_no_event_field_collides_with_the_envelope() -> None:
    for cls in EVENT_TYPES.values():
        assert not ENVELOPE_FIELDS & cls.model_fields.keys(), cls.__name__


def test_events_and_envelopes_are_frozen_and_reject_unknown_fields() -> None:
    event = TurnStarted(turn_id=TURN)
    with pytest.raises(ValidationError):
        event.turn_id = TurnId("other")  # type: ignore[misc]
    with pytest.raises(ValidationError):
        TurnStarted(turn_id=TURN, extra=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        envelope(event).seq = 2  # type: ignore[misc]


def test_envelope_validates_seq_and_timestamp() -> None:
    event = TurnStarted(turn_id=TURN)
    with pytest.raises(ValidationError):
        Envelope(session_id=SES, seq=0, ts=TS, event=event)
    with pytest.raises(ValidationError):
        Envelope(session_id=SES, seq=1, ts=datetime(2026, 1, 1), event=event)
    plus_two = timezone(timedelta(hours=2))
    env = Envelope(session_id=SES, seq=1, ts=datetime(2026, 1, 1, 2, tzinfo=plus_two), event=event)
    assert env.ts == datetime(2026, 1, 1, 0, tzinfo=UTC)
    assert env.ts.utcoffset() == timedelta(0)
    assert env.type == "turn.started"
    assert env.protocol_version == PROTOCOL_VERSION


# --- round trip and determinism -----------------------------------------------------


@pytest.mark.parametrize("env", sample_envelopes(), ids=lambda env: env.type)
def test_round_trip_for_every_event_type(env: Envelope) -> None:
    text = encode(env)
    assert "\n" not in text
    decoded = decode(text)
    assert decoded == env
    assert type(decoded.event) is type(env.event)
    assert encode(decoded) == text
    assert decode(text.encode("utf-8")) == env


@pytest.mark.parametrize("env", sample_envelopes(), ids=lambda env: env.type)
def test_encoding_is_canonical(env: Envelope) -> None:
    text = encode(env)
    data = json.loads(text)
    assert text == json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert list(data) == sorted(data)
    for key in (*ENVELOPE_FIELDS, "type"):
        assert key in data
    assert encode(env) == text
    assert encode(env.model_copy(deep=True)) == text


def test_encoding_does_not_depend_on_construction_order() -> None:
    first = WarningEvent(code="c", message="m", details={"b": 1, "a": {"y": 2, "x": 1}})
    second = WarningEvent(details={"a": {"x": 1, "y": 2}, "b": 1}, message="m", code="c")
    assert encode(envelope(first)) == encode(envelope(second))


def test_exact_wire_format() -> None:
    assert encode(envelope(TurnStarted(turn_id=TURN), seq=7)) == (
        '{"continues":null,"protocol_version":1,"seq":7,'
        '"session_id":"ses_01JDV5Q8K0000000000000000A",'
        '"ts":"2026-01-02T03:04:05.678900Z","turn_id":"turn_1","type":"turn.started"}'
    )


def test_timestamp_always_has_six_fraction_digits_and_utc() -> None:
    assert format_ts(datetime(2026, 1, 1, tzinfo=UTC)) == "2026-01-01T00:00:00.000000Z"
    plus_two = timezone(timedelta(hours=2))
    assert format_ts(datetime(2026, 1, 1, 2, 0, 0, 5, tzinfo=plus_two)) == (
        "2026-01-01T00:00:00.000005Z"
    )
    with pytest.raises(SerializationError):
        format_ts(datetime(2026, 1, 1))


def test_non_ascii_and_line_separators_stay_on_one_line() -> None:
    env = envelope(ModelTextDelta(turn_id=TURN, step=1, text="héllo\n\u2028é \U0001f600"))
    text = encode(env)
    assert "\n" not in text
    assert "héllo" in text
    assert decode(text) == env


def test_unencodable_values_raise_serialization_error() -> None:
    with pytest.raises(SerializationError):
        encode(envelope(UnknownEvent(type="x", fields={"x": float("nan")})))
    with pytest.raises(SerializationError):
        encode(envelope(UnknownEvent(type="x", fields={"x": {1, 2}})))
    with pytest.raises(SerializationError):
        encode(envelope(ModelTextDelta(turn_id=TURN, step=1, text="\ud800")))


# --- forward compatibility ----------------------------------------------------------


def test_unknown_type_decodes_to_unknown_event_and_round_trips() -> None:
    text = (
        '{"answer":42,"nested":{"a":[1,2]},"protocol_version":1,"seq":3,'
        '"session_id":"ses_x","ts":"2026-01-02T03:04:05.000000Z","type":"future.thing"}'
    )
    env = decode(text)
    assert isinstance(env.event, UnknownEvent)
    assert env.type == "future.thing"
    assert env.event.fields == {"answer": 42, "nested": {"a": [1, 2]}}
    assert (env.session_id, env.seq) == (SessionId("ses_x"), 3)
    assert encode(env) == text


def test_newer_protocol_version_decodes_to_unknown_event() -> None:
    env = decode(line(protocol_version=PROTOCOL_VERSION + 1, turn_id=123))
    assert isinstance(env.event, UnknownEvent)
    assert env.type == "turn.started"
    assert env.event.fields == {"turn_id": 123}
    assert env.protocol_version == PROTOCOL_VERSION + 1
    assert json.loads(encode(env))["protocol_version"] == PROTOCOL_VERSION + 1


def test_unknown_fields_of_a_known_type_are_ignored() -> None:
    env = decode(line(added_later="x"))
    assert env.event == TurnStarted(turn_id=TURN)


def test_unknown_event_with_reserved_field_names_cannot_be_encoded() -> None:
    with pytest.raises(SerializationError, match="seq"):
        to_wire(envelope(UnknownEvent(type="x", fields={"seq": 1})))
    with pytest.raises(SerializationError, match="type"):
        to_wire(envelope(UnknownEvent(type="x", fields={"type": "y"})))


# --- invalid input ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        "[1,2]",
        '"turn.started"',
        '{"type":"turn.started"',
        line(type=...),
        line(type=5),
        line(type=""),
        line(protocol_version=...),
        line(protocol_version=0),
        line(protocol_version="1"),
        line(protocol_version=True),
        line(protocol_version=1.5),
        line(seq=...),
        line(seq=0),
        line(seq="x"),
        line(session_id=...),
        line(session_id=None),
        line(ts=...),
        line(ts="yesterday"),
        line(ts="2026-01-02T03:04:05"),
        line(turn_id=...),
        line(turn_id=5),
        line(type="turn.ended", reason="completed", steps=-1),
        line(type="approval.resolved", approval_id="a", decision="maybe", by="user"),
        '{"type":"warning","code":"c","message":"m","details":{"x":NaN},'
        '"session_id":"s","seq":1,"ts":"2026-01-02T03:04:05Z","protocol_version":1}',
        b"\xff\xfe",
    ],
)
def test_invalid_lines_raise_protocol_error(text: str | bytes) -> None:
    with pytest.raises(ProtocolError):
        decode(text)


def test_protocol_error_names_the_event_type_and_field() -> None:
    with pytest.raises(ProtocolError, match=r"invalid turn\.ended event: steps"):
        decode(line(type="turn.ended", reason="completed", steps="many"))


def test_decode_accepts_surrounding_whitespace_and_other_timestamp_forms() -> None:
    env = decode("  " + line(ts="2026-01-02T05:04:05.6789+02:00") + "\r\n")
    assert env.ts == TS


def test_decode_lines_skips_blank_lines_and_numbers_errors() -> None:
    lines = [encode(env) for env in sample_envelopes()[:3]]
    assert list(decode_lines([lines[0], "", "  \n", lines[1] + "\n", lines[2].encode()])) == list(
        sample_envelopes()[:3]
    )
    with pytest.raises(ProtocolError, match="line 3"):
        list(decode_lines([lines[0], "", "{broken"]))


# --- coalescing rules ---------------------------------------------------------------


def test_text_deltas_of_the_same_request_merge() -> None:
    first = ModelTextDelta(turn_id=TURN, step=1, text="ab")
    assert first.merged_with(ModelTextDelta(turn_id=TURN, step=1, text="cd"), max_chars=4) == (
        ModelTextDelta(turn_id=TURN, step=1, text="abcd")
    )
    assert first.merged_with(ModelTextDelta(turn_id=TURN, step=1, text="cde"), max_chars=4) is None
    assert first.merged_with(ModelTextDelta(turn_id=TURN, step=2, text="c"), max_chars=9) is None
    assert first.merged_with(ModelReasoningDelta(turn_id=TURN, step=1, text="c"), max_chars=9) is (
        None
    )


def test_reasoning_and_tool_deltas_merge_only_within_their_stream() -> None:
    reasoning = ModelReasoningDelta(turn_id=TURN, step=1, text="a")
    assert reasoning.merged_with(reasoning, max_chars=9) == reasoning.model_copy(
        update={"text": "aa"}
    )
    assert reasoning.merged_with(reasoning, max_chars=1) is None
    assert reasoning.merged_with(ModelTextDelta(turn_id=TURN, step=1, text="a"), max_chars=9) is (
        None
    )

    call = ModelToolCallDelta(turn_id=TURN, step=1, index=0, arguments_delta='{"a"')
    later = call.model_copy(
        update={"tool_call_id": "call_1", "name": "bash", "arguments_delta": ":1}"}
    )
    merged = call.merged_with(later, max_chars=99)
    assert merged is not None
    assert merged == ModelToolCallDelta(
        turn_id=TURN,
        step=1,
        index=0,
        tool_call_id=ToolCallId("call_1"),
        name="bash",
        arguments_delta='{"a":1}',
    )
    assert later.merged_with(call, max_chars=99) == merged.model_copy(
        update={"arguments_delta": ':1}{"a"'}
    )
    assert call.merged_with(call.model_copy(update={"index": 1}), max_chars=99) is None
    assert call.merged_with(later, max_chars=3) is None

    chunk = ToolOutputChunk(turn_id=TURN, tool_call_id=ToolCallId("call_1"), text="x")
    assert chunk.merged_with(chunk, max_chars=9) == chunk.model_copy(update={"text": "xx"})
    assert chunk.merged_with(chunk.model_copy(update={"stream": "stderr"}), max_chars=9) is None
    assert chunk.merged_with(chunk, max_chars=1) is None
    assert chunk.merged_with(reasoning, max_chars=9) is None


def test_lifecycle_events_never_merge() -> None:
    for event in sample_events():
        if not event.STREAM_DELTA:
            assert event.merged_with(event, max_chars=10**9) is None
    deltas = {event.type for event in sample_events() if event.STREAM_DELTA}
    assert deltas == {
        "model.text_delta",
        "model.reasoning_delta",
        "model.tool_call_delta",
        "tool.output_chunk",
    }


# --- nested forward compatibility ---------------------------------------------------


def sample_wire(tag: str) -> dict[str, Any]:
    (env,) = (env for env in sample_envelopes() if env.type == tag)
    return to_wire(env)


def sample_of(tag: str) -> Envelope:
    (env,) = (env for env in sample_envelopes() if env.type == tag)
    return env


def test_unknown_fields_of_nested_objects_are_ignored() -> None:
    wire = sample_wire("model.response_complete")
    wire["usage"]["cache_write_tokens"] = 12
    wire["timings"]["queue_ms"] = 3
    for part in wire["content"]:
        part["added_later"] = {"x": 1}
    wire["content"][2]["thought_signature"] = "abc"
    assert decode(json.dumps(wire)) == sample_of("model.response_complete")


def test_unknown_fields_of_a_nested_tool_call_are_ignored() -> None:
    wire = sample_wire("model.tool_call_complete")
    wire["call"]["thought_signature"] = "abc"
    wire["call"]["parsed"]["free_json_is_kept"] = True
    env = decode(json.dumps(wire))
    assert isinstance(env.event, ModelToolCallComplete)
    assert env.event.call.parsed == {"command": "pytest -q", "free_json_is_kept": True}
    assert "thought_signature" not in encode(env)


def test_free_json_fields_are_never_pruned() -> None:
    wire = sample_wire("approval.requested")
    wire["payload"] = {"type": "text", "anything": [{"role": "assistant", "x": 1}]}
    env = decode(json.dumps(wire))
    assert to_wire(env)["payload"] == wire["payload"]


def test_unknown_content_part_decodes_to_unknown_part_and_round_trips() -> None:
    wire = sample_wire("model.response_complete")
    image = {"type": "image", "media_type": "image/png", "data": {"ref": "blob_1"}}
    wire["content"].insert(1, image)
    text = canonical_json(wire)
    env = decode(text)
    event = env.event
    assert isinstance(event, ModelResponseComplete)
    assert event.content[1] == UnknownPart(
        type="image", fields={"media_type": "image/png", "data": {"ref": "blob_1"}}
    )
    assert [type(part).__name__ for part in event.content] == [
        "ReasoningPart",
        "UnknownPart",
        "TextPart",
        "ToolCallPart",
    ]
    assert encode(env) == text
    # The AssistantMessage view leaves the unknown part out.
    assert event.message == sample_of("model.response_complete").event.message  # type: ignore[attr-defined]
    assert len(event.message.content) == 3


def test_response_content_accepts_parts_built_in_code() -> None:
    call = ToolCallPart(id=ToolCallId("c"), name="bash", arguments="{}", parsed={})
    event = ModelResponseComplete(
        turn_id=TURN,
        step=1,
        finish_reason="stop",
        content=(TextPart(text="hi"), call, UnknownPart(type="audio", fields={"ms": 5})),
        usage=sample_of("model.response_complete").event.usage,  # type: ignore[attr-defined]
        timings=sample_of("model.response_complete").event.timings,  # type: ignore[attr-defined]
    )
    env = envelope(event)
    assert to_wire(env)["content"][2] == {"type": "audio", "ms": 5}
    assert decode(encode(env)) == env
    assert event.message == AssistantMessage(content=(TextPart(text="hi"), call))


@pytest.mark.parametrize(
    "part",
    [
        {"text": "no type"},
        {"type": 5},
        {"type": "text"},
        {"type": "tool_call", "id": "c"},
        "text",
        None,
    ],
)
def test_malformed_content_parts_are_protocol_errors(part: object) -> None:
    wire = sample_wire("model.response_complete")
    wire["content"] = [part]
    with pytest.raises(ProtocolError, match=r"model\.response_complete"):
        decode(json.dumps(wire))


@pytest.mark.parametrize(
    ("field", "value"),
    [("usage", [1]), ("usage", "x"), ("timings", None), ("content", {"type": "text"})],
)
def test_nested_objects_of_the_wrong_shape_are_protocol_errors(field: str, value: object) -> None:
    wire = sample_wire("model.response_complete")
    wire[field] = value
    with pytest.raises(ProtocolError):
        decode(json.dumps(wire))
