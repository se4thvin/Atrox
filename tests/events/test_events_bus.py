import asyncio
from datetime import UTC, datetime, timedelta
from enum import Enum

import pytest

from atrox.core import (
    AtroxError,
    FakeClock,
    ObserverError,
    SessionId,
    StateMachine,
    ToolCallId,
    TurnId,
)
from atrox.core.testing import assert_transition_table
from atrox.events import (
    BUS_TRANSITIONS,
    DEFAULT_MAXSIZE,
    HARD_LIMIT_FACTOR,
    MAX_COALESCED_CHARS,
    PROTOCOL_VERSION,
    SUBSCRIPTION_TRANSITIONS,
    BusClosedError,
    BusState,
    Envelope,
    EventBus,
    ModelReasoningDelta,
    ModelTextDelta,
    ModelToolCallDelta,
    StateChanged,
    SubscriberOverflowError,
    Subscription,
    SubscriptionState,
    ToolOutputChunk,
    TurnEnded,
    TurnStarted,
    WarningEvent,
)

SES = SessionId("ses_test")
TURN = TurnId("turn_1")
START = datetime(2026, 1, 1, tzinfo=UTC)


def new_bus(clock: FakeClock | None = None, *, first_seq: int = 1) -> EventBus:
    return EventBus(SES, clock or FakeClock(START), first_seq=first_seq)


def delta(text: str, step: int = 1) -> ModelTextDelta:
    return ModelTextDelta(turn_id=TURN, step=step, text=text)


def lifecycle(n: int) -> WarningEvent:
    return WarningEvent(code="test", message=str(n))


async def collect(subscription: Subscription) -> list[Envelope]:
    return [envelope async for envelope in subscription]


# --- publishing ---------------------------------------------------------------------


async def test_publish_assigns_seq_ts_session_and_version() -> None:
    clock = FakeClock(START)
    bus = new_bus(clock)
    sub = bus.subscribe()
    first = bus.publish(TurnStarted(turn_id=TURN))
    clock.advance(1.5)
    second = bus.publish(TurnEnded(turn_id=TURN, reason="completed", steps=0))

    assert (first.seq, second.seq) == (1, 2)
    assert first.ts == START
    assert second.ts == START + timedelta(seconds=1.5)
    assert first.session_id == second.session_id == SES
    assert first.protocol_version == PROTOCOL_VERSION
    assert first.event == TurnStarted(turn_id=TURN)
    assert bus.next_seq == 3
    assert sub.drain() == [first, second]


async def test_seq_is_assigned_even_without_subscribers_and_can_resume() -> None:
    bus = new_bus(first_seq=41)
    assert bus.publish(lifecycle(0)).seq == 41
    sub = bus.subscribe()
    assert bus.publish(lifecycle(1)).seq == 42
    assert [env.seq for env in sub.drain()] == [42]
    with pytest.raises(ValueError, match="first_seq"):
        new_bus(first_seq=0)


async def test_every_subscriber_gets_every_event_in_order() -> None:
    bus = new_bus()
    subs = [bus.subscribe(name=f"s{i}") for i in range(3)]
    tasks = [asyncio.create_task(collect(sub)) for sub in subs]
    published = [bus.publish(lifecycle(i)) for i in range(50)]
    bus.close()
    for result in await asyncio.gather(*tasks):
        assert result == published
    assert [env.seq for env in published] == list(range(1, 51))


async def test_subscriber_only_sees_events_published_after_subscribing() -> None:
    bus = new_bus()
    bus.publish(lifecycle(0))
    sub = bus.subscribe()
    later = bus.publish(lifecycle(1))
    assert sub.drain() == [later]


async def test_consumer_waits_for_the_next_event() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    waiter = asyncio.create_task(anext(sub))
    await asyncio.sleep(0)
    assert not waiter.done()
    envelope = bus.publish(lifecycle(0))
    assert await waiter == envelope


async def test_cancelling_a_waiting_consumer_loses_nothing() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    waiter = asyncio.create_task(anext(sub))
    await asyncio.sleep(0)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    envelope = bus.publish(lifecycle(0))
    assert sub.state is SubscriptionState.ACTIVE
    assert await anext(sub) == envelope


async def test_state_observer_publishes_state_changed_events() -> None:
    class Light(Enum):
        OFF = "off"
        ON = "on"

    table = {Light.OFF: frozenset({Light.ON}), Light.ON: frozenset({Light.OFF})}
    bus = new_bus()
    sub = bus.subscribe()
    machine = StateMachine(Light.OFF, table, name="light")
    machine.subscribe(bus.state_observer("light"))
    machine.transition(Light.ON, reason="switch")
    machine.transition(Light.OFF)
    assert [env.event for env in sub.drain()] == [
        StateChanged(machine="light", old="off", new="on", reason="switch"),
        StateChanged(machine="light", old="on", new="off", reason=None),
    ]


# --- back-pressure ------------------------------------------------------------------


async def test_publish_never_blocks_on_a_subscriber_that_never_reads() -> None:
    bus = new_bus()
    stuck = bus.subscribe(name="stuck", maxsize=4)
    # No await between these calls: if publish could block, this would deadlock.
    for i in range(10_000):
        bus.publish(delta(str(i % 10)))
    assert stuck.pending == 4
    assert stuck.state is SubscriptionState.ACTIVE
    assert bus.next_seq == 10_001


async def test_slow_subscriber_gets_deltas_coalesced_without_losing_text() -> None:
    bus = new_bus()
    slow = bus.subscribe(name="slow", maxsize=3)
    fast = bus.subscribe(name="fast", maxsize=1000)
    published = [bus.publish(delta(chr(ord("a") + i))) for i in range(10)]

    assert fast.drain() == published
    assert (fast.coalesced, fast.dropped) == (0, 0)

    queued = slow.drain()
    assert [env.event for env in queued] == [delta("a"), delta("b"), delta("cdefghij")]
    # The merged envelope carries the seq and ts of the last delta merged into it.
    assert [env.seq for env in queued] == [1, 2, 10]
    assert (slow.coalesced, slow.dropped) == (7, 0)


async def test_deltas_that_cannot_merge_are_dropped_for_the_slow_subscriber_only() -> None:
    bus = new_bus()
    slow = bus.subscribe(name="slow", maxsize=2)
    fast = bus.subscribe(name="fast")
    bus.publish(lifecycle(0))
    bus.publish(lifecycle(1))
    # The tail is a lifecycle event, and then a delta of another stream: no merge.
    bus.publish(delta("x"))
    bus.publish(ModelReasoningDelta(turn_id=TURN, step=1, text="y"))
    chunk = ToolOutputChunk(turn_id=TURN, tool_call_id=ToolCallId("c"), text="z")
    bus.publish(chunk)

    assert [env.event for env in slow.drain()] == [lifecycle(0), lifecycle(1)]
    assert (slow.dropped, slow.coalesced) == (3, 0)
    assert len(fast.drain()) == 5
    assert fast.dropped == 0


async def test_coalesced_text_is_bounded() -> None:
    bus = new_bus()
    slow = bus.subscribe(maxsize=1)
    bus.publish(delta("a" * (MAX_COALESCED_CHARS - 1)))
    bus.publish(delta("b"))
    bus.publish(delta("c"))
    (only,) = slow.drain()
    assert isinstance(only.event, ModelTextDelta)
    assert len(only.event.text) == MAX_COALESCED_CHARS
    assert (slow.coalesced, slow.dropped) == (1, 1)


async def test_lifecycle_events_are_never_dropped_while_deltas_are() -> None:
    bus = new_bus()
    slow = bus.subscribe(maxsize=2, hard_limit=100)
    expected = []
    for i in range(20):
        bus.publish(delta(f"d{i}"))
        expected.append(bus.publish(lifecycle(i)))
    received = slow.drain()
    assert [env for env in received if not env.event.STREAM_DELTA] == expected
    assert sum(env.event.STREAM_DELTA for env in received) == 1
    assert slow.dropped == 19
    assert slow.state is SubscriptionState.ACTIVE


async def test_subscriber_recovers_after_catching_up() -> None:
    bus = new_bus()
    sub = bus.subscribe(maxsize=2)
    for i in range(5):
        bus.publish(delta(str(i)))
    assert [env.event for env in sub.drain()] == [delta("0"), delta("1234")]
    later = [bus.publish(delta("x")), bus.publish(delta("y"))]
    assert sub.drain() == later


async def test_subscriber_at_hard_limit_is_disconnected_and_told() -> None:
    bus = new_bus()
    slow = bus.subscribe(name="tui", maxsize=2, hard_limit=5)
    fast = bus.subscribe(name="fast")
    published = [bus.publish(lifecycle(i)) for i in range(8)]

    assert slow.state is SubscriptionState.OVERFLOWED
    assert bus.subscriber_count == 1
    received = [await anext(slow) for _ in range(slow.pending)]
    with pytest.raises(SubscriberOverflowError) as info:
        await anext(slow)
    # Everything queued before the disconnect is still delivered, in order.
    assert received == published[:5]
    assert (info.value.subscriber, info.value.limit) == ("tui", 5)
    assert isinstance(info.value, AtroxError)
    with pytest.raises(SubscriberOverflowError):
        await anext(slow)
    assert fast.drain() == published


async def test_overflow_wakes_a_waiting_consumer() -> None:
    bus = new_bus()
    sub = bus.subscribe(maxsize=1, hard_limit=1)
    bus.publish(lifecycle(0))
    assert len(sub.drain()) == 1
    waiter = asyncio.create_task(anext(sub))
    await asyncio.sleep(0)
    bus.publish(lifecycle(1))
    bus.publish(lifecycle(2))
    assert (await waiter).event == lifecycle(1)
    with pytest.raises(SubscriberOverflowError):
        await anext(sub)


async def test_slow_consumer_task_does_not_delay_the_publisher_or_a_fast_one() -> None:
    clock = FakeClock(START)
    bus = new_bus(clock)
    slow = bus.subscribe(name="slow", maxsize=8)
    fast = bus.subscribe(name="fast", maxsize=10_000)
    slow_seen: list[Envelope] = []

    async def slow_consumer() -> None:
        async for envelope in slow:
            slow_seen.append(envelope)
            await clock.sleep(1.0)  # one event per fake second

    slow_task = asyncio.create_task(slow_consumer())
    fast_task = asyncio.create_task(collect(fast))
    published: list[Envelope] = []
    for i in range(500):
        published.append(bus.publish(delta("x")))
        if i % 100 == 0:
            published.append(bus.publish(lifecycle(i)))
        await asyncio.sleep(0)
    bus.close()

    # The publisher finished without the clock moving at all.
    assert clock.now() == START
    assert await fast_task == published
    await clock.run_for(1000)
    await slow_task

    kept = [env for env in published if not env.event.STREAM_DELTA]
    assert [env for env in slow_seen if not env.event.STREAM_DELTA] == kept
    text = "".join(env.event.text for env in slow_seen if isinstance(env.event, ModelTextDelta))
    assert len(slow_seen) < 100
    assert slow.coalesced + slow.dropped > 0
    assert len(text) == 500 - slow.dropped
    assert [env.seq for env in slow_seen] == sorted(env.seq for env in slow_seen)


# --- subscribe / unsubscribe / shutdown ---------------------------------------------


async def test_subscribe_validates_bounds_and_defaults() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    assert (sub.maxsize, sub.hard_limit) == (DEFAULT_MAXSIZE, HARD_LIMIT_FACTOR * DEFAULT_MAXSIZE)
    assert sub.name == "subscriber"
    with pytest.raises(ValueError, match="maxsize"):
        bus.subscribe(maxsize=0)
    with pytest.raises(ValueError, match="hard_limit"):
        bus.subscribe(maxsize=10, hard_limit=9)
    assert bus.subscriber_count == 1
    assert "pending=0" in repr(sub)
    assert "subscribers=1" in repr(bus)


async def test_unsubscribe_stops_delivery_and_ends_iteration() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    bus.publish(lifecycle(0))
    waiter_sub = bus.subscribe()
    waiter = asyncio.create_task(collect(waiter_sub))
    await asyncio.sleep(0)

    sub.close()
    waiter_sub.close()
    sub.close()  # idempotent
    assert bus.subscriber_count == 0
    bus.publish(lifecycle(1))
    assert sub.pending == 0
    assert sub.state is SubscriptionState.CLOSED
    assert await collect(sub) == []
    assert await waiter == []


async def test_subscription_is_a_context_manager() -> None:
    bus = new_bus()
    with bus.subscribe() as sub:
        assert bus.subscriber_count == 1
        assert sub.state is SubscriptionState.ACTIVE
    assert bus.subscriber_count == 0
    assert sub.machine.is_terminal


async def test_close_lets_subscribers_drain_then_ends_them() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    idle = bus.subscribe()
    idle_task = asyncio.create_task(collect(idle))
    await asyncio.sleep(0)
    published = [bus.publish(lifecycle(i)) for i in range(3)]

    bus.close()
    bus.close()  # idempotent
    assert bus.state is BusState.CLOSED
    assert bus.subscriber_count == 0
    assert sub.state is SubscriptionState.FINISHED
    assert await collect(sub) == published
    assert await asyncio.wait_for(idle_task, 1) == published
    with pytest.raises(StopAsyncIteration):
        await anext(sub)
    sub.close()
    assert sub.machine.is_terminal


async def test_closed_bus_refuses_publish_and_subscribe() -> None:
    bus = new_bus()
    bus.close()
    with pytest.raises(BusClosedError, match=r"turn\.started"):
        bus.publish(TurnStarted(turn_id=TURN))
    with pytest.raises(BusClosedError):
        bus.subscribe()
    assert issubclass(BusClosedError, AtroxError)
    assert bus.next_seq == 1


async def test_buses_are_independent() -> None:
    one, two = new_bus(), EventBus(SessionId("ses_other"), FakeClock(START))
    sub_one, sub_two = one.subscribe(), two.subscribe()
    one.publish(lifecycle(0))
    one.close()
    assert two.state is BusState.OPEN
    assert two.publish(lifecycle(1)).seq == 1
    assert [env.session_id for env in sub_one.drain()] == [SES]
    assert [env.session_id for env in sub_two.drain()] == ["ses_other"]


# --- state machines -----------------------------------------------------------------


def test_bus_transition_table() -> None:
    assert_transition_table(
        lambda: StateMachine(BusState.OPEN, BUS_TRANSITIONS, name="event_bus"), BUS_TRANSITIONS
    )


def test_subscription_transition_table() -> None:
    assert_transition_table(
        lambda: Subscription(name="s", maxsize=1, hard_limit=1).machine, SUBSCRIPTION_TRANSITIONS
    )


async def test_inactive_subscription_ignores_offers() -> None:
    bus = new_bus()
    sub = bus.subscribe()
    envelope = bus.publish(lifecycle(0))
    sub.close()
    sub.offer(envelope)
    sub.finish()
    assert sub.pending == 0
    assert sub.machine.is_terminal


async def test_bus_sizes_are_constructor_parameters() -> None:
    bus = EventBus(
        SES, FakeClock(START), default_maxsize=2, hard_limit_factor=3, max_coalesced_chars=4
    )
    sub = bus.subscribe()
    assert (sub.maxsize, sub.hard_limit, sub.max_coalesced_chars) == (2, 6, 4)
    own = bus.subscribe(maxsize=5)
    assert (own.maxsize, own.hard_limit) == (5, 15)
    for letter in "abcdefg":
        bus.publish(delta(letter))
    # Two queued, then merged up to four characters, then dropped.
    assert [env.event for env in sub.drain()] == [delta("a"), delta("bcde")]
    assert (sub.coalesced, sub.dropped) == (3, 2)
    assert len(own.drain()) == 5

    for kwargs in (
        {"default_maxsize": 0},
        {"hard_limit_factor": 0},
        {"max_coalesced_chars": -1},
    ):
        with pytest.raises(ValueError, match=next(iter(kwargs))):
            EventBus(SES, FakeClock(START), **kwargs)
    with pytest.raises(ValueError, match="max_coalesced_chars"):
        Subscription(name="s", maxsize=1, hard_limit=1, max_coalesced_chars=-1)


# --- review regressions -------------------------------------------------------------


async def test_coalescing_never_splices_across_a_dropped_delta() -> None:
    bus = EventBus(SES, FakeClock(START), max_coalesced_chars=10)
    sub = bus.subscribe(maxsize=1)
    bus.publish(delta("AAAAAAAA"))
    bus.publish(delta("BBBBBB"))  # would exceed the cap: dropped
    bus.publish(delta("CC"))  # would fit, but "BBBBBB" is missing in between
    bus.publish(delta("D"))
    (only,) = sub.drain()
    assert only.event == delta("AAAAAAAA")
    assert only.seq == 1
    assert (sub.coalesced, sub.dropped) == (0, 3)

    # Once the subscriber has caught up, merging starts afresh.
    bus.publish(delta("E"))
    bus.publish(delta("F"))
    assert [env.event for env in sub.drain()] == [delta("EF")]


async def test_a_dropped_delta_of_another_stream_does_not_seal_the_tail() -> None:
    bus = new_bus()
    sub = bus.subscribe(maxsize=1)
    bus.publish(delta("a"))
    bus.publish(ModelReasoningDelta(turn_id=TURN, step=1, text="thinking"))  # dropped
    bus.publish(delta("b"))  # the text stream itself has no hole
    assert [env.event for env in sub.drain()] == [delta("ab")]
    assert (sub.coalesced, sub.dropped) == (1, 1)


async def test_sealing_is_per_tail_for_every_delta_kind() -> None:
    bus = EventBus(SES, FakeClock(START), max_coalesced_chars=4)
    sub = bus.subscribe(maxsize=1)
    call = ModelToolCallDelta(turn_id=TURN, step=1, index=0, arguments_delta="abc")
    chunk = ToolOutputChunk(turn_id=TURN, tool_call_id=ToolCallId("c"), text="abc")
    for event in (call, chunk):
        bus.publish(event)
        bus.publish(event)  # too long to merge: dropped, tail sealed
        bus.publish(event.model_copy(update={"arguments_delta": "d", "text": "d"}))
        assert [env.event for env in sub.drain()] == [event]


async def test_event_published_during_fan_out_is_delivered_after_the_current_one() -> None:
    bus = new_bus()
    first = bus.subscribe(name="first")
    slow = bus.subscribe(name="slow", maxsize=1, hard_limit=1)
    last = bus.subscribe(name="last")
    # The documented way to turn a machine into events: publishes from inside publish().
    slow.machine.subscribe(bus.state_observer("subscription:slow"))

    for i in range(4):
        bus.publish(lifecycle(i))

    assert slow.state is SubscriptionState.OVERFLOWED
    expected = [1, 2, 3, 4, 5]  # seq 3 is the state.changed published during seq 2
    for sub in (first, last):
        envelopes = sub.drain()
        assert [env.seq for env in envelopes] == expected
        assert [env.type for env in envelopes] == [
            "warning",
            "warning",
            "state.changed",
            "warning",
            "warning",
        ]
    assert bus.next_seq == 6


async def test_nested_publishes_keep_seq_strictly_increasing_for_everyone() -> None:
    bus = new_bus()
    subs = [bus.subscribe(name=f"s{i}", maxsize=2, hard_limit=3 + i) for i in range(4)]
    watcher = bus.subscribe(name="watcher", maxsize=10_000)
    for sub in subs:
        sub.machine.subscribe(bus.state_observer(f"subscription:{sub.name}"))
    for i in range(20):
        bus.publish(lifecycle(i))

    seen = [env.seq for env in watcher.drain()]
    assert seen == list(range(1, bus.next_seq))
    assert len(seen) == 24  # 20 warnings and one state.changed per overflowed subscriber
    for sub in subs:
        seqs = [env.seq for env in sub.drain()]
        assert seqs == sorted(set(seqs))


async def test_failing_subscription_observer_does_not_stop_delivery() -> None:
    bus = new_bus()
    slow = bus.subscribe(name="slow", maxsize=1, hard_limit=1)
    last = bus.subscribe(name="last")

    def boom(old: SubscriptionState, new: SubscriptionState, reason: str | None) -> None:
        raise RuntimeError("observer failed")

    slow.machine.subscribe(boom)
    bus.publish(lifecycle(0))
    with pytest.raises(ObserverError):
        bus.publish(lifecycle(1))
    # The event still reached the subscriber after the failing one, and the bus works.
    assert [env.seq for env in last.drain()] == [1, 2]
    assert bus.publish(lifecycle(2)).seq == 3
    assert [env.seq for env in last.drain()] == [3]
