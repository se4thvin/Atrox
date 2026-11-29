"""The steering events, the session lineage fields and strict scalar decoding (#37)."""

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from atrox.core import FakeClock, FileLockedError, ProtocolError, SessionId, TurnId
from atrox.events import (
    EVENT_TYPES,
    EventBus,
    InterruptRequested,
    ModelRequestStarted,
    SessionStarted,
    SteeringDelivered,
    SteeringQueued,
    ToolCallCompleted,
    TurnEnded,
    decode,
    encode,
)
from atrox.events.testing import sample_envelopes
from atrox.tracing import Tracer, TracerState, read_trace

SESSION = SessionId("ses_x")
TURN = TurnId("turn_1")


def wire(event_type: str) -> dict[str, Any]:
    (envelope,) = (env for env in sample_envelopes() if env.type == event_type)
    data: dict[str, Any] = json.loads(encode(envelope))
    return data


# --- new event types ------------------------------------------------------------------


def test_steering_and_interrupt_events_are_part_of_the_protocol() -> None:
    assert EVENT_TYPES["steering.queued"] is SteeringQueued
    assert EVENT_TYPES["steering.delivered"] is SteeringDelivered
    assert EVENT_TYPES["interrupt.requested"] is InterruptRequested
    assert len(EVENT_TYPES) == 47

    bus = EventBus(SESSION, FakeClock())
    subscription = bus.subscribe()
    events = (
        SteeringQueued(mode="inject", text="use tabs", pending=1),
        SteeringQueued(mode="queue", text="then the docs", pending=2),
        SteeringDelivered(mode="inject", turn_id=TURN, text="use tabs"),
        InterruptRequested(turn_id=TURN, during="tools"),
    )
    for event in events:
        bus.publish(event)

    received = subscription.drain()
    assert tuple(envelope.event for envelope in received) == events
    assert [decode(encode(envelope)) for envelope in received] == received
    assert not SteeringQueued.STREAM_DELTA  # lifecycle events: never dropped


@pytest.mark.parametrize(
    "bad",
    [
        {"mode": "shout", "text": "x", "pending": 1},
        {"mode": "inject", "text": "x", "pending": 0},
        {"mode": "inject", "text": "x"},
    ],
)
def test_steering_queued_is_validated(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SteeringQueued(**bad)


def test_session_started_tells_fork_subagent_and_resume_apart() -> None:
    plain = SessionStarted(model="m")
    fork = SessionStarted(model="m", parent_session_id=SESSION, parent_relation="fork")
    subagent = SessionStarted(model="m", parent_session_id=SESSION, parent_relation="subagent")
    resumed = SessionStarted(model="m", resumed=True)

    assert (plain.parent_session_id, plain.parent_relation, plain.resumed) == (None, None, False)
    assert fork.parent_relation == "fork"
    assert subagent.parent_session_id == SESSION
    assert resumed.resumed
    assert resumed.parent_session_id is None
    # Lines written before these fields existed still decode.
    old = wire("session.started")
    del old["parent_relation"], old["resumed"]
    decoded = decode(json.dumps(old)).event
    assert isinstance(decoded, SessionStarted)
    assert (decoded.parent_relation, decoded.resumed) == (None, False)


def test_turn_ended_can_explain_itself() -> None:
    ended = TurnEnded(turn_id=TURN, reason="loop_guard", steps=5, detail="same call 5 times")

    assert ended.detail == "same call 5 times"
    assert TurnEnded(turn_id=TURN, reason="completed", steps=1).detail is None
    old = wire("turn.ended")
    del old["detail"]
    assert decode(json.dumps(old)).event == TurnEnded(
        turn_id=old["turn_id"], reason="completed", steps=1
    )


# --- strict scalars -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("event_type", "field", "value"),
    [
        ("turn.ended", "steps", "1"),
        ("turn.ended", "steps", 1.0),
        ("turn.ended", "steps", True),
        ("model.request_started", "step", "1"),
        ("model.request_started", "message_count", 3.5),
        ("tool.completed", "is_error", 0),
        ("tool.completed", "is_error", "false"),
        ("tool.completed", "duration_ms", "830"),
        ("tool.completed", "exit_code", "0"),
        ("tool.completed", "capped", 1),
        ("memory.written", "quarantined", "no"),
        ("error", "fatal", 1),
        ("steering.queued", "pending", "1"),
        ("session.started", "resumed", 1),
        ("turn.ended", "seq", "7"),
        ("turn.ended", "seq", 7.0),
        ("turn.ended", "protocol_version", "1"),
    ],
)
def test_integers_and_booleans_are_not_coerced(event_type: str, field: str, value: Any) -> None:
    line = wire(event_type)
    assert field in line
    line[field] = value

    with pytest.raises(ProtocolError, match=field):
        decode(json.dumps(line))


def test_strictness_holds_when_building_events_in_code() -> None:
    with pytest.raises(ValidationError):
        TurnEnded.model_validate({"turn_id": TURN, "reason": "completed", "steps": "3"})
    with pytest.raises(ValidationError):
        ToolCallCompleted.model_validate(
            {
                "turn_id": TURN,
                "tool_call_id": "c",
                "name": "bash",
                "is_error": "yes",
                "content": "",
                "duration_ms": 1,
            }
        )
    with pytest.raises(ValidationError):
        ModelRequestStarted.model_validate(
            {"turn_id": TURN, "step": True, "model": "m", "message_count": 1, "tool_count": 0}
        )


def test_every_sample_still_round_trips() -> None:
    for envelope in sample_envelopes():
        assert decode(encode(envelope)) == envelope


# --- tracer lock ----------------------------------------------------------------------


def test_two_tracers_cannot_write_the_same_session(tmp_path: Path) -> None:
    first, second = Tracer(tmp_path, SESSION), Tracer(tmp_path, SESSION)
    envelopes = sample_envelopes()[:3]

    first.open()
    with pytest.raises(FileLockedError):
        second.open()
    assert second.state is TracerState.IDLE  # refused before anything was touched
    first.record(envelopes)
    first.close()

    # Released on close: the next writer (a resumed session) gets the files.
    second.open()
    second.record(sample_envelopes()[3:5])
    second.close()
    assert [env.seq for env in read_trace(first.events_path)] == [1, 2, 3, 4, 5]
    assert (tmp_path / f"{SESSION}.jsonl.lock").exists()


def test_tracers_of_different_sessions_do_not_block_each_other(tmp_path: Path) -> None:
    one, two = Tracer(tmp_path, SessionId("ses_a")), Tracer(tmp_path, SessionId("ses_b"))

    one.open()
    two.open()
    one.close()
    two.close()


def test_a_tracer_closed_without_opening_holds_no_lock(tmp_path: Path) -> None:
    idle = Tracer(tmp_path, SESSION)
    idle.close()

    other = Tracer(tmp_path, SESSION)
    other.open()
    other.close()


def test_readers_are_not_blocked_by_the_writer(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path, SESSION)
    tracer.open()
    tracer.record(sample_envelopes()[:4])

    assert len(list(read_trace(tracer.events_path))) == 4
    tracer.close()
