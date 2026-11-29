"""The lifecycle of one MCP server connection as an explicit state machine.

::

    DISCONNECTED --> CONNECTING --> READY <--> DEGRADED
                       ^    |         |           |
                       |    v         v           v
                       +-- RECONNECTING <---------+
                       |        |
                       |        v
                       +---- FAILED

    every state except CLOSED --> CLOSED (terminal)

* ``DISCONNECTED``: created, not started.
* ``CONNECTING``: starting the process / opening the HTTP connection, negotiating
  the protocol version and listing the tools.
* ``READY``: connected; calls are served.
* ``DEGRADED``: still connected, but the last call timed out or a tool-list
  refresh failed. Calls are still served; the next success returns to ``READY``,
  repeated timeouts lead to ``RECONNECTING``.
* ``RECONNECTING``: the connection was lost or could not be made; waiting out the
  backoff delay before the next attempt.
* ``FAILED``: the restart budget is used up. Nothing happens until a manual
  ``restart()``.
* ``CLOSED``: shut down for good; the child process is gone.

:class:`BackoffPolicy` gives the delay before each reconnect attempt. It is
deterministic (no jitter): one harness talks to a handful of servers, so there is
no thundering herd to spread out, and tests can assert exact delays.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Final

from atrox.core.statemachine import StateMachine

__all__ = [
    "CONNECTION_TRANSITIONS",
    "BackoffPolicy",
    "ConnectionState",
    "new_connection_machine",
]


class ConnectionState(Enum):
    """Where one MCP server connection is in its lifecycle."""

    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    READY = "ready"
    DEGRADED = "degraded"
    RECONNECTING = "reconnecting"
    FAILED = "failed"
    CLOSED = "closed"


CONNECTION_TRANSITIONS: Final[Mapping[ConnectionState, frozenset[ConnectionState]]] = {
    ConnectionState.DISCONNECTED: frozenset({ConnectionState.CONNECTING, ConnectionState.CLOSED}),
    ConnectionState.CONNECTING: frozenset(
        {ConnectionState.READY, ConnectionState.RECONNECTING, ConnectionState.CLOSED}
    ),
    ConnectionState.READY: frozenset(
        {ConnectionState.DEGRADED, ConnectionState.RECONNECTING, ConnectionState.CLOSED}
    ),
    ConnectionState.DEGRADED: frozenset(
        {ConnectionState.READY, ConnectionState.RECONNECTING, ConnectionState.CLOSED}
    ),
    ConnectionState.RECONNECTING: frozenset(
        {ConnectionState.CONNECTING, ConnectionState.FAILED, ConnectionState.CLOSED}
    ),
    ConnectionState.FAILED: frozenset({ConnectionState.CONNECTING, ConnectionState.CLOSED}),
    ConnectionState.CLOSED: frozenset(),
}


def new_connection_machine(server: str) -> StateMachine[ConnectionState]:
    """Return a connection state machine in ``DISCONNECTED``, named ``mcp:<server>``."""
    return StateMachine(ConnectionState.DISCONNECTED, CONNECTION_TRANSITIONS, name=f"mcp:{server}")


@dataclass(frozen=True, slots=True)
class BackoffPolicy:
    """How long to wait before reconnecting, and when to give up.

    The delay before attempt *n* (1-based, counting consecutive failures) is
    ``initial_s * factor ** (n - 1)``, capped at ``max_s``.

    Attributes:
        initial_s: Delay before the first reconnect attempt.
        factor: Multiplier applied for each further consecutive failure.
        max_s: Largest delay.
        max_restarts: Consecutive failures after which the connection is ``FAILED``
            instead of retried.
        stable_after_s: A connection that stayed up this long counts as healthy:
            the failure count starts again from zero when it drops. A server that
            connects and dies at once keeps its count, so it cannot loop forever.
    """

    initial_s: float = 1.0
    factor: float = 2.0
    max_s: float = 60.0
    max_restarts: int = 5
    stable_after_s: float = 30.0

    def __post_init__(self) -> None:
        """Reject values that would make the delays negative, shrinking or unbounded."""
        if self.initial_s < 0 or self.max_s < self.initial_s:
            raise ValueError("backoff needs 0 <= initial_s <= max_s")
        if self.factor < 1:
            raise ValueError("backoff factor must be at least 1")
        if self.max_restarts < 0 or self.stable_after_s < 0:
            raise ValueError("max_restarts and stable_after_s must not be negative")

    def delay(self, failures: int) -> float:
        """Return the delay in seconds before the attempt that follows ``failures`` failures.

        Args:
            failures: Consecutive failures so far (at least 1).
        """
        if failures < 1:
            raise ValueError("failures must be at least 1")
        # Capped exponent: `factor ** n` overflows a float long before n matters.
        exponent = min(failures - 1, 64)
        return float(min(self.max_s, self.initial_s * self.factor**exponent))

    def exhausted(self, failures: int) -> bool:
        """Return whether ``failures`` consecutive failures use up the restart budget."""
        return failures > self.max_restarts
