"""The in-process event bus: one per session, publish/subscribe, never blocks.

The composition root creates one :class:`EventBus` per session and passes it down;
there is no global bus. Emitters call :meth:`EventBus.publish` with an event; the bus
wraps it in an :class:`~atrox.events.types.Envelope` (this is the only place where
``seq`` and ``ts`` are assigned) and hands it to every subscription. Consumers
iterate their :class:`Subscription`::

    bus = EventBus(session_id, clock)
    subscription = bus.subscribe(name="tui")
    bus.publish(TurnStarted(turn_id=turn_id))
    async for envelope in subscription:
        render(envelope)

Back-pressure policy
--------------------

**The engine never waits for a subscriber.** ``publish`` is a plain synchronous
call that neither blocks nor awaits, so a slow or stuck front end cannot slow down
or stall the agent loop (and state-machine observers, which are synchronous, can
publish directly). Each subscription has its own bounded queue, and what happens
when a subscriber falls behind depends on the kind of event:

1. While fewer than ``maxsize`` events are queued, every event is queued.
2. At ``maxsize`` or above, a **stream delta** (``model.text_delta``,
   ``model.reasoning_delta``, ``model.tool_call_delta``, ``tool.output_chunk``) is
   **coalesced** into the newest queued event if that is the previous delta of the
   same stream (the texts are joined; the merged envelope keeps the later ``seq``
   and ``ts``), up to ``max_coalesced_chars`` characters per merged event.
   Otherwise the delta is **dropped** for this subscriber. Only *adjacent* deltas
   are ever joined: once a delta of a stream has been dropped, nothing more is
   merged into the queued delta before it, so a merged text never has a hole.
3. **Lifecycle events** (everything else) are **never dropped**: they are queued
   even above ``maxsize``. Only if the queue reaches ``hard_limit`` is the
   subscriber disconnected: it still receives everything queued so far, and then
   its iterator raises ``SubscriberOverflowError``. It is told, it is never
   silently short of a lifecycle event.

Dropping deltas loses no information, only granularity: ``model.response_complete``
carries the whole message and ``tool.completed`` the result. A subscriber can tell
that deltas were merged or dropped from a gap in ``seq`` and from
:attr:`Subscription.dropped` / :attr:`Subscription.coalesced`. Memory per
subscriber is bounded by ``hard_limit`` events.

The three sizes are parameters with defaults: the bus constructor takes
``default_maxsize`` (``DEFAULT_MAXSIZE``, 1024 events), ``hard_limit_factor``
(``HARD_LIMIT_FACTOR``, 4: the hard limit as a multiple of ``maxsize``) and
``max_coalesced_chars`` (``MAX_COALESCED_CHARS``, 65 536), and ``subscribe`` can
override ``maxsize`` and ``hard_limit`` per subscriber.

Each subscriber is independent: a slow one never affects what a fast one receives.

Concurrency
-----------

The bus belongs to one event loop and is not thread-safe. ``publish``, ``subscribe``
and ``close`` are synchronous; the only await point is a consumer waiting for the
next event, and cancelling that wait loses nothing (an event is only removed from
the queue in the same step that returns it).
"""

import asyncio
from collections import deque
from collections.abc import Callable, Mapping
from enum import Enum
from types import TracebackType
from typing import Final

from atrox.core import (
    BusClosedError,
    Clock,
    ObserverError,
    SessionId,
    StateMachine,
    SubscriberOverflowError,
)
from atrox.events.types import PROTOCOL_VERSION, Envelope, Event, StateChanged

__all__ = [
    "BUS_TRANSITIONS",
    "DEFAULT_MAXSIZE",
    "HARD_LIMIT_FACTOR",
    "MAX_COALESCED_CHARS",
    "SUBSCRIPTION_TRANSITIONS",
    "BusState",
    "EventBus",
    "Subscription",
    "SubscriptionState",
]

DEFAULT_MAXSIZE: Final[int] = 1024
"""Default of ``EventBus(default_maxsize=...)``: soft queue bound, in events."""

HARD_LIMIT_FACTOR: Final[int] = 4
"""Default of ``EventBus(hard_limit_factor=...)``: hard limit per ``maxsize``."""

MAX_COALESCED_CHARS: Final[int] = 65_536
"""Default of ``EventBus(max_coalesced_chars=...)``: longest coalesced delta text."""


class BusState(Enum):
    """Lifecycle of an :class:`EventBus`."""

    OPEN = "open"
    CLOSED = "closed"


BUS_TRANSITIONS: Final[Mapping[BusState, frozenset[BusState]]] = {
    BusState.OPEN: frozenset({BusState.CLOSED}),
    BusState.CLOSED: frozenset(),
}


class SubscriptionState(Enum):
    """Lifecycle of a :class:`Subscription`.

    ``ACTIVE`` receives events. ``FINISHED`` (the bus closed) and ``OVERFLOWED``
    (disconnected for falling too far behind) receive nothing new but still deliver
    what is queued. ``CLOSED`` (the consumer unsubscribed) delivers nothing.
    """

    ACTIVE = "active"
    FINISHED = "finished"
    OVERFLOWED = "overflowed"
    CLOSED = "closed"


SUBSCRIPTION_TRANSITIONS: Final[Mapping[SubscriptionState, frozenset[SubscriptionState]]] = {
    SubscriptionState.ACTIVE: frozenset(
        {SubscriptionState.FINISHED, SubscriptionState.OVERFLOWED, SubscriptionState.CLOSED}
    ),
    SubscriptionState.FINISHED: frozenset({SubscriptionState.CLOSED}),
    SubscriptionState.OVERFLOWED: frozenset({SubscriptionState.CLOSED}),
    SubscriptionState.CLOSED: frozenset(),
}


class Subscription:
    """One consumer's bounded queue of envelopes; an async iterator.

    Created by :meth:`EventBus.subscribe`. Iterate it with ``async for``; the loop
    ends when the bus is closed and the queue is empty, or when :meth:`close` is
    called. Meant for a single consumer task.

    Attributes:
        name: Label used in error messages.
        maxsize: Soft bound: above it stream deltas are coalesced or dropped.
        hard_limit: Hard bound: reaching it disconnects the subscriber.
        max_coalesced_chars: Longest text a coalesced stream delta may grow to.
    """

    def __init__(
        self,
        *,
        name: str,
        maxsize: int,
        hard_limit: int,
        max_coalesced_chars: int = MAX_COALESCED_CHARS,
    ) -> None:
        """Create a subscription. Use :meth:`EventBus.subscribe` instead.

        Raises:
            ValueError: If ``maxsize`` is below 1, ``hard_limit`` below ``maxsize``
                or ``max_coalesced_chars`` negative.
        """
        if max_coalesced_chars < 0:
            raise ValueError(f"max_coalesced_chars must not be negative, got {max_coalesced_chars}")
        if maxsize < 1:
            raise ValueError(f"maxsize must be at least 1, got {maxsize}")
        if hard_limit < maxsize:
            raise ValueError(f"hard_limit ({hard_limit}) must not be below maxsize ({maxsize})")
        self.name: Final[str] = name
        self.maxsize: Final[int] = maxsize
        self.hard_limit: Final[int] = hard_limit
        self.max_coalesced_chars: Final[int] = max_coalesced_chars
        self._queue: Final[deque[Envelope]] = deque()
        self._wakeup: Final[asyncio.Event] = asyncio.Event()
        self._machine: Final[StateMachine[SubscriptionState]] = StateMachine(
            SubscriptionState.ACTIVE, SUBSCRIPTION_TRANSITIONS, name=f"subscription:{name}"
        )
        self._dropped = 0
        # seq of the queued tail delta that must not be merged into any more.
        self._sealed_seq: int | None = None
        self._coalesced = 0

    @property
    def state(self) -> SubscriptionState:
        """The current lifecycle state."""
        return self._machine.state

    @property
    def machine(self) -> StateMachine[SubscriptionState]:
        """The lifecycle state machine (for observers and transition tests)."""
        return self._machine

    @property
    def pending(self) -> int:
        """Number of envelopes queued and not yet consumed."""
        return len(self._queue)

    @property
    def dropped(self) -> int:
        """Stream deltas dropped for this subscriber because it fell behind."""
        return self._dropped

    @property
    def coalesced(self) -> int:
        """Stream deltas merged into the previous queued delta because it fell behind."""
        return self._coalesced

    def offer(self, envelope: Envelope) -> None:
        """Queue ``envelope`` according to the back-pressure policy. Called by the bus.

        Never blocks. Ignored unless the subscription is active.

        Raises:
            ObserverError: If an observer of this subscription's state machine
                raised when the subscription overflowed.
        """
        if self._machine.state is not SubscriptionState.ACTIVE:
            return
        queue = self._queue
        if len(queue) >= self.maxsize and envelope.event.STREAM_DELTA:
            tail = queue[-1]
            merged = (
                None
                if tail.seq == self._sealed_seq
                else tail.event.merged_with(envelope.event, max_chars=self.max_coalesced_chars)
            )
            if merged is None:
                self._dropped += 1
                if tail.event.stream_key() == envelope.event.stream_key():
                    # A piece of the tail's stream is now missing right after it:
                    # merging a later piece into it would hide the hole.
                    self._sealed_seq = tail.seq
            else:
                queue[-1] = envelope.model_copy(update={"event": merged})
                self._coalesced += 1
            return
        if len(queue) >= self.hard_limit:
            self._machine.transition(SubscriptionState.OVERFLOWED, reason="hard limit reached")
            self._wakeup.set()
            return
        queue.append(envelope)
        self._wakeup.set()

    def finish(self) -> None:
        """Stop accepting events; what is queued is still delivered. Called by the bus."""
        if self._machine.state is SubscriptionState.ACTIVE:
            self._machine.transition(SubscriptionState.FINISHED, reason="bus closed")
            self._wakeup.set()

    def close(self) -> None:
        """Unsubscribe: discard what is queued and end the iteration. Idempotent."""
        if self._machine.state is not SubscriptionState.CLOSED:
            self._machine.transition(SubscriptionState.CLOSED, reason="unsubscribed")
        self._queue.clear()
        self._wakeup.set()

    def drain(self) -> list[Envelope]:
        """Return and remove everything queued right now, without waiting."""
        items = list(self._queue)
        self._queue.clear()
        return items

    def __aiter__(self) -> "Subscription":
        """Return the subscription itself."""
        return self

    async def __anext__(self) -> Envelope:
        """Return the next envelope, waiting for one if the queue is empty.

        Raises:
            StopAsyncIteration: When the bus was closed and the queue is empty, or
                the subscription was closed.
            SubscriberOverflowError: When the bus disconnected this subscriber, after
                everything queued before that has been returned.
        """
        while True:
            if self._queue:
                return self._queue.popleft()
            state = self._machine.state
            if state is SubscriptionState.OVERFLOWED:
                raise SubscriberOverflowError(self.name, self.hard_limit)
            if state is not SubscriptionState.ACTIVE:
                raise StopAsyncIteration
            self._wakeup.clear()
            await self._wakeup.wait()

    def __enter__(self) -> "Subscription":
        """Return the subscription; leaving the ``with`` block unsubscribes."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Unsubscribe."""
        self.close()

    def __repr__(self) -> str:
        """Return ``<Subscription name state=NAME pending=N>``."""
        return f"<Subscription {self.name} state={self.state.name} pending={self.pending}>"


class EventBus:
    """Publish/subscribe for the events of one session.

    Attributes:
        session_id: The session every envelope of this bus is stamped with.
    """

    def __init__(  # noqa: PLR0913 - keyword-only tuning parameters
        self,
        session_id: SessionId,
        clock: Clock,
        *,
        first_seq: int = 1,
        default_maxsize: int = DEFAULT_MAXSIZE,
        hard_limit_factor: int = HARD_LIMIT_FACTOR,
        max_coalesced_chars: int = MAX_COALESCED_CHARS,
    ) -> None:
        """Create an open bus.

        Args:
            session_id: The session this bus belongs to.
            clock: Source of the ``ts`` of every envelope.
            first_seq: Sequence number of the first event. A resumed session passes
                the last ``seq`` of its log plus one, so ``seq`` stays monotonic.
            default_maxsize: Soft queue bound of a subscription that does not
                choose its own ``maxsize`` (default 1024 events).
            hard_limit_factor: Hard queue limit of a subscription that does not
                choose its own ``hard_limit``, as a multiple of its ``maxsize``
                (default 4).
            max_coalesced_chars: Longest text a coalesced stream delta may grow
                to (default 65 536 characters).

        Raises:
            ValueError: If ``first_seq``, ``default_maxsize`` or
                ``hard_limit_factor`` is below 1, or ``max_coalesced_chars`` is
                negative.
        """
        if first_seq < 1:
            raise ValueError(f"first_seq must be at least 1, got {first_seq}")
        if default_maxsize < 1:
            raise ValueError(f"default_maxsize must be at least 1, got {default_maxsize}")
        if hard_limit_factor < 1:
            raise ValueError(f"hard_limit_factor must be at least 1, got {hard_limit_factor}")
        if max_coalesced_chars < 0:
            raise ValueError(f"max_coalesced_chars must not be negative, got {max_coalesced_chars}")
        self._default_maxsize: Final[int] = default_maxsize
        self._hard_limit_factor: Final[int] = hard_limit_factor
        self._max_coalesced_chars: Final[int] = max_coalesced_chars
        self.session_id: Final[SessionId] = session_id
        self._clock: Final[Clock] = clock
        self._next_seq = first_seq
        self._subscriptions: dict[int, Subscription] = {}
        self._undelivered: Final[deque[Envelope]] = deque()
        self._next_token = 0
        self._machine: Final[StateMachine[BusState]] = StateMachine(
            BusState.OPEN, BUS_TRANSITIONS, name="event_bus"
        )

    @property
    def state(self) -> BusState:
        """The current lifecycle state."""
        return self._machine.state

    @property
    def next_seq(self) -> int:
        """The sequence number the next published event will get."""
        return self._next_seq

    @property
    def subscriber_count(self) -> int:
        """Number of subscriptions that still receive events."""
        return len(self._subscriptions)

    def publish(self, event: Event) -> Envelope:
        """Stamp ``event`` with ``seq`` and ``ts`` and hand it to every subscriber.

        Synchronous: it never blocks or awaits, whatever the subscribers do (see the
        back-pressure policy in the module docstring).

        Args:
            event: The event to publish.

        Returns:
            The envelope that was delivered.

        Re-entrant: an event published while another is being delivered (by a
        state-machine observer, for example) gets the next ``seq`` and is
        delivered after the current one has reached every subscriber.

        Raises:
            BusClosedError: If the bus is closed.
            ObserverError: If an observer of a subscription's state machine
                raised. The event has still been offered to every subscriber.
        """
        if self._machine.state is not BusState.OPEN:
            raise BusClosedError(f"cannot publish {event.type}: the event bus is closed")
        envelope = Envelope(
            session_id=self.session_id,
            seq=self._next_seq,
            ts=self._clock.now(),
            protocol_version=PROTOCOL_VERSION,
            event=event,
        )
        self._next_seq += 1
        self._undelivered.append(envelope)
        if len(self._undelivered) > 1:
            # Called from inside a delivery (an observer published): the loop
            # below, further up the stack, delivers this event after the one it
            # is working on, so every subscriber sees events in seq order.
            return envelope
        errors: list[ObserverError] = []
        try:
            while self._undelivered:
                current = self._undelivered[0]
                for subscription in tuple(self._subscriptions.values()):
                    try:
                        subscription.offer(current)
                    except ObserverError as exc:
                        errors.append(exc)
                self._undelivered.popleft()
        finally:
            # Only non-empty if a BaseException cut delivery short.
            self._undelivered.clear()
        if errors:
            raise errors[0]
        return envelope

    def subscribe(
        self,
        *,
        name: str = "subscriber",
        maxsize: int | None = None,
        hard_limit: int | None = None,
    ) -> Subscription:
        """Add a subscriber; it receives every event published from now on.

        Args:
            name: Label for error messages.
            maxsize: Soft bound of the queue: above it stream deltas are coalesced
                or dropped for this subscriber. Defaults to the bus's
                ``default_maxsize``.
            hard_limit: Hard bound of the queue: reaching it disconnects the
                subscriber. Defaults to ``maxsize`` times the bus's
                ``hard_limit_factor``.

        Raises:
            BusClosedError: If the bus is closed.
            ValueError: If ``maxsize`` is below 1 or ``hard_limit`` below ``maxsize``.
        """
        if self._machine.state is not BusState.OPEN:
            raise BusClosedError("cannot subscribe: the event bus is closed")
        size = self._default_maxsize if maxsize is None else maxsize
        subscription = Subscription(
            name=name,
            maxsize=size,
            hard_limit=self._hard_limit_factor * size if hard_limit is None else hard_limit,
            max_coalesced_chars=self._max_coalesced_chars,
        )
        token = self._next_token
        self._next_token += 1
        self._subscriptions[token] = subscription

        def forget(old: SubscriptionState, new: SubscriptionState, reason: str | None) -> None:
            # Any move out of ACTIVE means the subscription takes no more events.
            self._subscriptions.pop(token, None)

        subscription.machine.subscribe(forget)
        return subscription

    def close(self) -> None:
        """Close the bus. Idempotent.

        Subscribers keep what is already queued for them and their iteration ends
        once they have consumed it; awaiting the consumer tasks after ``close`` is
        therefore a clean, lossless shutdown. Publishing afterwards raises
        ``BusClosedError``.
        """
        if self._machine.state is BusState.CLOSED:
            return
        self._machine.transition(BusState.CLOSED, reason="closed")
        for subscription in tuple(self._subscriptions.values()):
            subscription.finish()

    def state_observer(self, machine: str) -> Callable[[Enum, Enum, str | None], None]:
        """Return a ``StateMachine`` observer that publishes ``state.changed`` events.

        Usage: ``loop_machine.subscribe(bus.state_observer("agent_loop"))``. States
        are written as ``str(state.value)``.

        Args:
            machine: Name of the state machine, as it should appear in the events.
        """

        def observe(old: Enum, new: Enum, reason: str | None) -> None:
            self.publish(
                StateChanged(machine=machine, old=str(old.value), new=str(new.value), reason=reason)
            )

        return observe

    def __repr__(self) -> str:
        """Return ``<EventBus session state=NAME next_seq=N subscribers=N>``."""
        return (
            f"<EventBus {self.session_id} state={self.state.name} "
            f"next_seq={self._next_seq} subscribers={self.subscriber_count}>"
        )
