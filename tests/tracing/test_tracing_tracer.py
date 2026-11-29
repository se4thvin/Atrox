import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pytest

from atrox.core import (
    FakeClock,
    IllegalTransition,
    ProtocolError,
    SessionId,
    StateMachine,
    ToolCallId,
    ToolCallPart,
    TurnId,
    Usage,
)
from atrox.core.testing import assert_transition_table
from atrox.events import (
    CompactionCompleted,
    CompactionFailed,
    CompactionStarted,
    ContextMaskApplied,
    Envelope,
    ErrorEvent,
    Event,
    EventBus,
    LoopGuardTriggered,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelTextDelta,
    ModelTimings,
    ModelToolCallComplete,
    SessionEnded,
    SessionStarted,
    SubscriberOverflowError,
    ToolCallCompleted,
    ToolCallDenied,
    ToolCallRequested,
    TraceTruncated,
    TurnEnded,
    TurnStarted,
    WarningEvent,
    encode,
)
from atrox.events.testing import SAMPLE_SESSION_ID, sample_envelopes
from atrox.tracing import (
    TRACER_TRANSITIONS,
    FsyncPolicy,
    MetricsCollector,
    SessionMetrics,
    Tracer,
    TracerState,
    TurnMetrics,
    read_trace,
)

SES = SessionId("ses_trace")
START = datetime(2026, 1, 1, tzinfo=UTC)
T1, T2 = TurnId("turn_1"), TurnId("turn_2")
CALL = ToolCallId("call_1")


def response(
    turn: TurnId,
    step: int,
    *,
    usage: Usage,
    timings: ModelTimings,
) -> ModelResponseComplete:
    return ModelResponseComplete(
        turn_id=turn,
        step=step,
        finish_reason="stop",
        usage=usage,
        timings=timings,
    )


def tool_call(status: Literal["ok", "repaired", "failed"]) -> ModelToolCallComplete:
    return ModelToolCallComplete(
        turn_id=T1,
        step=1,
        index=0,
        call=ToolCallPart(id=CALL, name="bash", arguments="{}", parsed=None),
        parse_status=status,
    )


def completed(*, is_error: bool) -> ToolCallCompleted:
    return ToolCallCompleted(
        turn_id=T1, tool_call_id=CALL, name="bash", is_error=is_error, content="", duration_ms=5
    )


def metrics_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def scripted_session(bus: EventBus, clock: FakeClock) -> list[Envelope]:
    """Publish a two-turn session; the clock moves between events."""
    out: list[Envelope] = []

    def emit(event: Event, after: float = 0.0) -> None:
        clock.advance(after)
        out.append(bus.publish(event))

    emit(SessionStarted(model="m"))
    emit(CompactionStarted(trigger="manual", tokens_before=10))  # outside any turn
    emit(CompactionFailed(reason="x", consecutive_failures=1))
    emit(TurnStarted(turn_id=T1), after=1.0)
    emit(ModelRequestStarted(turn_id=T1, step=1, model="m", message_count=2, tool_count=1))
    emit(ModelTextDelta(turn_id=T1, step=1, text="hi"), after=0.5)
    emit(tool_call("repaired"))
    emit(tool_call("failed"))
    emit(tool_call("ok"))
    emit(
        response(
            T1,
            1,
            usage=Usage(
                input_tokens=1000, output_tokens=50, cached_input_tokens=800, reasoning_tokens=10
            ),
            timings=ModelTimings(total_ms=3000, first_token_ms=500, server_generation_ms=2000),
        ),
        after=2.5,
    )
    emit(ToolCallRequested(turn_id=T1, tool_call_id=CALL, name="bash"))
    emit(completed(is_error=True))
    emit(ToolCallRequested(turn_id=T1, tool_call_id=CALL, name="bash"))
    emit(ToolCallDenied(turn_id=T1, tool_call_id=CALL, by="policy", reason="no"))
    emit(LoopGuardTriggered(turn_id=T1, kind="identical_call", count=3, action="nudge"))
    emit(ContextMaskApplied(masked_results=2, tokens_before=9, tokens_after=5))
    emit(CompactionCompleted(tokens_before=9, tokens_after=4, summary_tokens=1, duration_ms=1))
    emit(WarningEvent(code="w", message="careful"))
    emit(ModelRequestStarted(turn_id=T1, step=2, model="m", message_count=4, tool_count=1))
    emit(
        response(
            T1,
            2,
            usage=Usage(input_tokens=1000, output_tokens=150, cached_input_tokens=950),
            timings=ModelTimings(total_ms=2400, first_token_ms=400),
        ),
        after=2.4,
    )
    emit(TurnEnded(turn_id=T1, reason="completed", steps=2), after=0.1)
    emit(TurnStarted(turn_id=T2), after=10.0)
    emit(ModelRequestStarted(turn_id=T2, step=1, model="m", message_count=6, tool_count=1))
    emit(response(T2, 1, usage=Usage(), timings=ModelTimings(total_ms=100)), after=0.1)
    emit(ErrorEvent(code="e", message="boom"))
    emit(TurnEnded(turn_id=T2, reason="error", steps=1))
    emit(SessionEnded(reason="completed"))
    return out


async def run_traced(tmp_path: Path, **tracer_kwargs: Any) -> tuple[Tracer, list[Envelope]]:
    clock = FakeClock(START)
    bus = EventBus(SES, clock)
    tracer = Tracer(tmp_path, SES, **tracer_kwargs)
    task = asyncio.create_task(tracer.run(bus.subscribe(name="tracer", maxsize=4096)))
    await asyncio.sleep(0)
    published = scripted_session(bus, clock)
    bus.close()
    await task
    return tracer, published


# --- event file ---------------------------------------------------------------------


async def test_tracer_writes_the_full_event_stream(tmp_path: Path) -> None:
    tracer, published = await run_traced(tmp_path)

    assert tracer.events_path == tmp_path / "ses_trace.jsonl"
    assert tracer.metrics_path == tmp_path / "ses_trace.metrics.jsonl"
    assert tracer.state is TracerState.CLOSED
    raw = tracer.events_path.read_bytes()
    assert raw == b"".join(encode(env).encode() + b"\n" for env in published)
    assert list(read_trace(tracer.events_path)) == published
    assert [env.seq for env in published] == list(range(1, len(published) + 1))


async def test_trace_is_byte_identical_across_runs(tmp_path: Path) -> None:
    first, _ = await run_traced(tmp_path / "a")
    second, _ = await run_traced(tmp_path / "b", fsync=FsyncPolicy.ALWAYS)
    third, _ = await run_traced(tmp_path / "c", fsync=FsyncPolicy.NEVER)
    assert first.events_path.read_bytes() == second.events_path.read_bytes()
    assert first.metrics_path.read_bytes() == second.metrics_path.read_bytes()
    assert first.metrics_path.read_bytes() == third.metrics_path.read_bytes()


def test_every_event_type_can_be_traced(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path / "nested" / "dir", SAMPLE_SESSION_ID)
    tracer.open()
    tracer.record(sample_envelopes())
    tracer.close()
    assert list(read_trace(tracer.events_path)) == list(sample_envelopes())


# --- metrics ------------------------------------------------------------------------


async def test_per_turn_metrics(tmp_path: Path) -> None:
    tracer, _ = await run_traced(tmp_path)
    first, second = tracer.turns

    assert first == TurnMetrics(
        turn_id=T1,
        complete=True,
        end_reason="completed",
        duration_ms=5500,
        time_to_first_token_ms=500,
        requests=2,
        input_tokens=2000,
        output_tokens=200,
        cached_input_tokens=1750,
        reasoning_tokens=10,
        cache_hit_ratio=0.875,
        generation_ms=4000,  # 2000 reported by the server + (2400 - 400) measured
        tokens_per_second=50.0,
        tool_calls=2,
        tool_errors=1,
        tool_denials=1,
        parse_failures=1,
        parse_repairs=1,
        loop_guard_triggers=1,
        compactions=1,
        compaction_failures=0,
        masks=1,
        warnings=1,
        errors=0,
    )
    assert second.turn_id == T2
    assert (second.end_reason, second.complete, second.duration_ms) == ("error", True, 100)
    assert (second.requests, second.errors, second.input_tokens) == (1, 1, 0)
    # Nothing reported: ratios are unknown, not zero.
    assert second.cache_hit_ratio is None
    assert second.tokens_per_second is None
    assert second.time_to_first_token_ms is None
    assert second.generation_ms == 0  # neither server time nor first token reported


async def test_metrics_file_has_one_line_per_turn_and_a_session_summary(tmp_path: Path) -> None:
    tracer, published = await run_traced(tmp_path)
    records = metrics_records(tracer.metrics_path)

    assert [record["record"] for record in records] == ["turn", "turn", "session"]
    assert all(record["session_id"] == SES for record in records)
    for record, turn in zip(records[:2], tracer.turns, strict=True):
        assert {k: v for k, v in record.items() if k not in ("record", "session_id")} == (
            turn.model_dump(mode="json")
        )
    summary = tracer.session_metrics()
    assert records[2] == {"record": "session", **summary.model_dump(mode="json")}
    assert summary == SessionMetrics(
        session_id=SES,
        turns=2,
        events=len(published),
        missed_events=0,
        truncated=False,
        requests=3,
        input_tokens=2000,
        output_tokens=200,
        cached_input_tokens=1750,
        reasoning_tokens=10,
        cache_hit_ratio=0.875,
        generation_ms=4000,
        tokens_per_second=50.0,
        tool_calls=2,
        tool_errors=1,
        tool_denials=1,
        parse_failures=1,
        parse_repairs=1,
        loop_guard_triggers=1,
        compactions=1,
        compaction_failures=1,  # the one outside any turn
        masks=1,
        warnings=1,
        errors=1,
    )
    text = tracer.metrics_path.read_text(encoding="utf-8")
    assert all(json.dumps(r, sort_keys=True, separators=(",", ":")) in text for r in records)


def test_collector_counts_missed_events_and_incomplete_turns() -> None:
    collector = MetricsCollector(SES)

    def env(seq: int, event: Event, second: int = 0) -> Envelope:
        return Envelope(session_id=SES, seq=seq, ts=START.replace(second=second), event=event)

    assert collector.observe(env(5, TurnStarted(turn_id=T1))) is None
    assert collector.observe(env(9, WarningEvent(code="w", message="m"), second=3)) is None
    # A new turn while one is open closes the open one as incomplete.
    interrupted = collector.observe(env(10, TurnStarted(turn_id=T2), second=4))
    assert interrupted is not None
    assert (interrupted.turn_id, interrupted.complete, interrupted.end_reason) == (T1, False, None)
    assert (interrupted.duration_ms, interrupted.warnings) == (3000, 1)
    still_open = collector.close_open_turn()
    assert still_open is not None
    assert still_open.turn_id == T2
    assert collector.close_open_turn() is None
    assert collector.turns == (interrupted, still_open)

    summary = collector.session(truncated=True)
    assert (summary.events, summary.missed_events, summary.turns) == (3, 3, 2)
    assert summary.truncated


# --- back-pressure, shutdown, cancellation ------------------------------------------


async def test_tracer_reports_events_coalesced_by_the_bus(tmp_path: Path) -> None:
    bus = EventBus(SES, FakeClock(START))
    tracer = Tracer(tmp_path, SES)
    task = asyncio.create_task(tracer.run(bus.subscribe(name="tracer", maxsize=2)))
    await asyncio.sleep(0)
    bus.publish(TurnStarted(turn_id=T1))
    for letter in "abcdef":  # a burst with no await: the tracer cannot keep up
        bus.publish(ModelTextDelta(turn_id=T1, step=1, text=letter))
    bus.publish(TurnEnded(turn_id=T1, reason="completed", steps=1))
    bus.close()
    await task

    written = list(read_trace(tracer.events_path))
    assert [env.seq for env in written] == [1, 7, 8]
    assert written[1].event == ModelTextDelta(turn_id=T1, step=1, text="abcdef")
    assert tracer.session_metrics().missed_events == 5


async def test_tracer_stops_with_an_error_if_the_bus_disconnects_it(tmp_path: Path) -> None:
    bus = EventBus(SES, FakeClock(START))
    tracer = Tracer(tmp_path, SES)
    task = asyncio.create_task(tracer.run(bus.subscribe(name="tracer", maxsize=1, hard_limit=2)))
    await asyncio.sleep(0)
    for i in range(4):
        bus.publish(WarningEvent(code="w", message=str(i)))
    with pytest.raises(SubscriberOverflowError):
        await task
    assert tracer.state is TracerState.CLOSED
    assert [env.seq for env in read_trace(tracer.events_path)] == [1, 2]
    assert metrics_records(tracer.metrics_path)[-1]["record"] == "session"


async def test_cancelling_the_tracer_closes_the_files_and_keeps_what_was_written(
    tmp_path: Path,
) -> None:
    bus = EventBus(SES, FakeClock(START))
    tracer = Tracer(tmp_path, SES, fsync=FsyncPolicy.ALWAYS)
    task = asyncio.create_task(tracer.run(bus.subscribe()))
    await asyncio.sleep(0)
    published = [
        bus.publish(TurnStarted(turn_id=T1)),
        bus.publish(WarningEvent(code="w", message="m")),
    ]
    for _ in range(200):
        if tracer.events_path.stat().st_size and tracer.state is TracerState.WRITING:
            break
        await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert tracer.state is TracerState.CLOSED
    # The tracer unsubscribed: the bus no longer queues events for it.
    assert bus.subscriber_count == 0
    assert list(read_trace(tracer.events_path)) == published
    turn, summary = metrics_records(tracer.metrics_path)
    assert (turn["record"], turn["turn_id"], turn["complete"]) == ("turn", T1, False)
    assert (summary["record"], summary["turns"], summary["warnings"]) == ("session", 1, 1)


async def test_cancellation_during_fsync_waits_for_the_thread(tmp_path: Path) -> None:
    bus = EventBus(SES, FakeClock(START))
    tracer = Tracer(tmp_path, SES, fsync=FsyncPolicy.ALWAYS)
    task = asyncio.create_task(tracer.run(bus.subscribe()))
    await asyncio.sleep(0)
    bus.publish(TurnStarted(turn_id=T1))
    await asyncio.sleep(0)  # the tracer has written the batch and started the fsync thread
    task.cancel()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tracer.state is TracerState.CLOSED
    assert [env.seq for env in read_trace(tracer.events_path)] == [1]


# --- size cap -----------------------------------------------------------------------


def test_size_cap_writes_a_truncation_marker_and_keeps_metrics(tmp_path: Path) -> None:
    envelopes = sample_envelopes()
    lines = [encode(env).encode() + b"\n" for env in envelopes]
    cap = len(lines[0]) + len(lines[1]) + 10  # room for two events, not three
    tracer = Tracer(tmp_path, SAMPLE_SESSION_ID, max_bytes=cap)
    tracer.open()
    tracer.record(envelopes[:5])
    assert tracer.state is TracerState.TRUNCATED
    tracer.record(envelopes[5:])
    tracer.close()

    written = list(read_trace(tracer.events_path))
    assert written[:2] == list(envelopes[:2])
    assert len(written) == 3
    marker = written[2]
    assert marker.event == TraceTruncated(limit_bytes=cap)
    # The marker stands in for the first event left out.
    assert (marker.seq, marker.ts) == (envelopes[2].seq, envelopes[2].ts)

    records = metrics_records(tracer.metrics_path)
    assert records[-1]["truncated"] is True
    assert records[-1]["events"] == len(envelopes)
    assert records[0]["record"] == "turn"
    assert records[0]["requests"] == 1


def test_no_cap_and_invalid_cap(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path, SAMPLE_SESSION_ID, max_bytes=None)
    tracer.open()
    tracer.record(sample_envelopes())
    tracer.close()
    assert len(list(read_trace(tracer.events_path))) == len(sample_envelopes())
    assert tracer.session_metrics().truncated is False
    with pytest.raises(ValueError, match="max_bytes"):
        Tracer(tmp_path, SAMPLE_SESSION_ID, max_bytes=-1)


def test_cap_counts_what_is_already_in_a_resumed_file(tmp_path: Path) -> None:
    envelopes = sample_envelopes()
    first = Tracer(tmp_path, SAMPLE_SESSION_ID)
    first.open()
    first.record(envelopes[:3])
    first.close()
    size = first.events_path.stat().st_size

    second = Tracer(tmp_path, SAMPLE_SESSION_ID, max_bytes=size + 5)
    second.open()
    second.record(envelopes[3:6])
    second.close()
    written = list(read_trace(second.events_path))
    assert written[:3] == list(envelopes[:3])
    assert [env.type for env in written[3:]] == ["trace.truncated"]
    capped = second.events_path.read_bytes()

    # Further resumes, with or without a cap, never write after the marker.
    for cap in (size + 5, None, 10**9):
        again = Tracer(tmp_path, SAMPLE_SESSION_ID, max_bytes=cap)
        again.open()
        again.record(envelopes[6:9])
        assert again.session_metrics().truncated
        again.close()
        assert again.events_path.read_bytes() == capped
    assert metrics_records(second.metrics_path)[-1]["truncated"] is True


# --- crash safety -------------------------------------------------------------------


def test_lines_reach_the_file_before_close(tmp_path: Path) -> None:
    envelopes = sample_envelopes()
    tracer = Tracer(tmp_path, SAMPLE_SESSION_ID, fsync=FsyncPolicy.NEVER)
    tracer.open()
    assert tracer.record(envelopes[:4]) is False
    # Read through a second handle while the tracer still has the file open.
    assert list(read_trace(tracer.events_path)) == list(envelopes[:4])
    tracer.sync()
    tracer.close()
    tracer.sync()  # no-op once closed


def test_fsync_policy_decides_when_sync_is_due(tmp_path: Path) -> None:
    def due(policy: FsyncPolicy, event: Event) -> bool:
        tracer = Tracer(tmp_path / policy.value / event.type, SES, fsync=policy)
        tracer.open()
        try:
            return tracer.record([Envelope(session_id=SES, seq=1, ts=START, event=event)])
        finally:
            tracer.close()

    ordinary = WarningEvent(code="w", message="m")
    boundaries = [
        TurnEnded(turn_id=T1, reason="completed", steps=0),
        SessionEnded(reason="completed"),
        ErrorEvent(code="e", message="m", fatal=True),
    ]
    assert due(FsyncPolicy.ALWAYS, ordinary)
    assert not due(FsyncPolicy.TURN, ordinary)
    assert not due(FsyncPolicy.TURN, ErrorEvent(code="e", message="m"))
    assert all(due(FsyncPolicy.TURN, event) for event in boundaries)
    assert not any(due(FsyncPolicy.NEVER, event) for event in boundaries)


def test_torn_final_line_is_ignored_by_the_reader_and_removed_on_reopen(tmp_path: Path) -> None:
    envelopes = sample_envelopes()
    first = Tracer(tmp_path, SAMPLE_SESSION_ID)
    first.open()
    first.record(envelopes[:2])
    first.close()
    intact = first.events_path.read_bytes()
    # Simulate a crash in the middle of writing the third line.
    torn = encode(envelopes[2]).encode()[:40]
    first.events_path.write_bytes(intact + torn)
    first.metrics_path.write_bytes(b'{"record":"tu')

    assert list(read_trace(first.events_path)) == list(envelopes[:2])

    resumed = Tracer(tmp_path, SAMPLE_SESSION_ID)
    resumed.open()
    resumed.record(envelopes[2:4])
    resumed.close()
    assert list(read_trace(resumed.events_path)) == list(envelopes[:4])
    # The torn metrics line is gone too; the turn opened by envelopes[2] never ended.
    assert [r["record"] for r in metrics_records(resumed.metrics_path)] == ["turn", "session"]


def test_repair_handles_a_file_that_is_one_long_torn_line(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path, SAMPLE_SESSION_ID)
    tracer.events_path.write_bytes(b"x" * 200_000)
    tracer.metrics_path.write_bytes(b"")
    tracer.open()
    tracer.record(sample_envelopes()[:1])
    tracer.close()
    assert list(read_trace(tracer.events_path)) == list(sample_envelopes()[:1])

    long_line = b"y" * 150_000
    tracer.events_path.write_bytes(b"{}\n" + long_line)
    again = Tracer(tmp_path, SAMPLE_SESSION_ID)
    again.open()
    again.close()
    assert again.events_path.read_bytes() == b"{}\n"


def test_reader_rejects_a_corrupt_line_and_names_it(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    good = encode(sample_envelopes()[0]).encode()
    path.write_bytes(good + b"\n\n{nope}\n" + good + b"\n")
    with pytest.raises(ProtocolError, match=r"bad\.jsonl:3"):
        list(read_trace(path))


def test_unencodable_event_is_replaced_by_an_error_line(tmp_path: Path) -> None:
    bad = Envelope(
        session_id=SES, seq=1, ts=START, event=ModelTextDelta(turn_id=T1, step=1, text="\ud800")
    )
    tracer = Tracer(tmp_path, SES)
    tracer.open()
    tracer.record([bad])
    tracer.close()
    (written,) = read_trace(tracer.events_path)
    assert isinstance(written.event, ErrorEvent)
    assert written.seq == 1
    assert written.event.code == "trace.unencodable_event"
    assert written.event.details == {"type": "model.text_delta"}


# --- lifecycle ----------------------------------------------------------------------


def test_tracer_lifecycle(tmp_path: Path) -> None:
    tracer = Tracer(tmp_path, SES)
    assert tracer.state is TracerState.IDLE
    with pytest.raises(ValueError, match="not open"):
        tracer.record([])
    tracer.open()
    with pytest.raises(IllegalTransition):
        tracer.open()
    tracer.close()
    tracer.close()  # idempotent
    with pytest.raises(ValueError, match="not open"):
        tracer.record([])
    with pytest.raises(IllegalTransition):
        tracer.open()

    never_opened = Tracer(tmp_path / "unused", SES)
    never_opened.close()
    assert never_opened.state is TracerState.CLOSED
    assert not (tmp_path / "unused").exists()


def test_tracer_transition_table(tmp_path: Path) -> None:
    assert Tracer(tmp_path, SES).machine.table == TRACER_TRANSITIONS
    assert_transition_table(
        lambda: StateMachine(TracerState.IDLE, TRACER_TRANSITIONS, name="tracer"),
        TRACER_TRANSITIONS,
    )


def test_ratios_only_count_requests_that_report_both_numbers() -> None:
    collector = MetricsCollector(SES)
    responses = [
        # Reports everything: 800/1000 cached, 100 tokens in 2 s.
        response(
            T1,
            1,
            usage=Usage(input_tokens=1000, output_tokens=100, cached_input_tokens=800),
            timings=ModelTimings(total_ms=2500, first_token_ms=500),
        ),
        # No cached-token count and no usable timing: must not dilute either ratio.
        response(
            T1,
            2,
            usage=Usage(input_tokens=3000, output_tokens=900),
            timings=ModelTimings(total_ms=60_000),
        ),
        # Timing but no output-token count (a cancelled request).
        response(
            T1,
            3,
            usage=Usage(),
            timings=ModelTimings(total_ms=9000, first_token_ms=1000),
        ),
    ]
    for seq, event in enumerate(responses, start=1):
        collector.observe(Envelope(session_id=SES, seq=seq, ts=START, event=event))
    summary = collector.session()
    assert (summary.input_tokens, summary.output_tokens) == (4000, 1000)
    assert summary.cache_hit_ratio == 0.8
    assert summary.generation_ms == 10_000
    assert summary.tokens_per_second == 50.0
