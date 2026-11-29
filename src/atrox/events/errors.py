"""Exceptions raised by the event bus.

Both subclass :class:`atrox.core.AtroxError`. A line that cannot be decoded raises
``atrox.core.ProtocolError`` and a value that cannot be encoded raises
``atrox.core.SerializationError``; those live in ``core``.
"""

from atrox.core import AtroxError

__all__ = ["BusClosedError", "SubscriberOverflowError"]


class BusClosedError(AtroxError):
    """An event was published, or a subscription requested, on a closed bus."""


class SubscriberOverflowError(AtroxError):
    """A subscriber fell so far behind that the bus disconnected it.

    Raised from the subscription's iterator after the events that were already
    queued have been delivered, so the consumer knows the stream is incomplete from
    that point on instead of silently missing lifecycle events.

    Attributes:
        subscriber: Name the subscription was created with.
        limit: The hard queue limit that was reached.
    """

    def __init__(self, subscriber: str, limit: int) -> None:
        """Build the error for ``subscriber`` reaching ``limit`` queued events."""
        super().__init__(
            f"subscriber {subscriber!r} was disconnected: {limit} events queued and not consumed"
        )
        self.subscriber = subscriber
        self.limit = limit
