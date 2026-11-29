"""The ATROX exception hierarchy.

Library code raises only exceptions defined here; all of them subclass
:class:`AtroxError` (``docs/ARCHITECTURE.md`` section 7). Failures the *model* should
see (a failing tool, a denied action, an unparseable tool call) are not exceptions:
they travel as values, ``ToolResult(is_error=True, ...)``. The classes below are for
failures the *harness* has to handle.

::

    AtroxError
    ├── ConfigError
    ├── SerializationError
    ├── ProtocolError
    ├── IllegalTransition
    ├── ObserverError
    ├── BusClosedError
    ├── SubscriberOverflowError
    ├── FileLockedError
    ├── SessionError
    ├── CompactionError
    ├── ProviderError
    │   ├── ContextLengthExceeded
    │   ├── RateLimited
    │   └── ProviderUnavailable
    ├── SandboxError
    ├── ToolError
    ├── PolicyDenied
    └── SafetyError
        ├── LockTimeout
        ├── AuditError
        └── SnapshotError
            ├── SnapshotNotFound
            └── NothingToUndo
"""

from collections.abc import Sequence
from enum import Enum

__all__ = [
    "AtroxError",
    "AuditError",
    "BusClosedError",
    "CompactionError",
    "ConfigError",
    "ContextLengthExceeded",
    "FileLockedError",
    "IllegalTransition",
    "LockTimeout",
    "NothingToUndo",
    "ObserverError",
    "PluginError",
    "PolicyDenied",
    "ProtocolError",
    "ProviderError",
    "ProviderUnavailable",
    "RateLimited",
    "SafetyError",
    "SandboxError",
    "SerializationError",
    "SessionError",
    "SnapshotError",
    "SnapshotNotFound",
    "SubscriberOverflowError",
    "ToolError",
]


class AtroxError(Exception):
    """Base class of every exception raised by ATROX library code."""


class ConfigError(AtroxError):
    """Configuration could not be read, parsed or validated."""


class SerializationError(AtroxError):
    """A value could not be serialised deterministically, or stored data is malformed."""


class ProtocolError(AtroxError):
    """A peer broke a wire protocol (event stream, provider response, MCP)."""


class IllegalTransition(AtroxError):  # noqa: N818 - name fixed by docs/ARCHITECTURE.md
    """A state machine was asked to make a transition its table does not allow.

    Attributes:
        machine: Name of the state machine.
        from_state: The state the machine was in (and stays in).
        to_state: The state that was requested.
    """

    def __init__(self, machine: str, from_state: Enum, to_state: Enum) -> None:
        """Build the error for ``machine`` refusing ``from_state -> to_state``."""
        super().__init__(f"{machine}: illegal transition {from_state.name} -> {to_state.name}")
        self.machine = machine
        self.from_state = from_state
        self.to_state = to_state


class ObserverError(AtroxError):
    """One or more state-machine observers raised while being notified.

    The transition itself succeeded and every observer was called. The error is
    raised from an ``ExceptionGroup`` of the same exceptions, so a traceback shows
    each of them.

    Attributes:
        machine: Name of the state machine.
        exceptions: Everything the observers raised, in the order it happened.
    """

    def __init__(self, machine: str, exceptions: Sequence[Exception]) -> None:
        """Build the error for ``machine`` from the observers' ``exceptions``."""
        summary = "; ".join(f"{type(exc).__name__}: {exc}" for exc in exceptions)
        super().__init__(f"{machine}: {len(exceptions)} observer error(s): {summary}")
        self.machine = machine
        self.exceptions: tuple[Exception, ...] = tuple(exceptions)


class BusClosedError(AtroxError):
    """An event was published, or a subscription requested, on a closed event bus."""


class SubscriberOverflowError(AtroxError):
    """An event-bus subscriber fell so far behind that the bus disconnected it.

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


class FileLockedError(AtroxError):
    """A file that allows one writer is already locked by another writer.

    Attributes:
        path: The lock file that is held.
    """

    def __init__(self, path: str) -> None:
        """Build the error for the lock file at ``path``."""
        super().__init__(f"{path} is locked by another writer")
        self.path = path


class SessionError(AtroxError):
    """A stored session is missing, unreadable or cannot be used as requested."""


class CompactionError(AtroxError):
    """The history could not be compacted; it is unchanged."""


class ProviderError(AtroxError):
    """A model provider call failed.

    Attributes:
        status_code: HTTP status of the failed call, when there was one.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        """Build the error, optionally recording the HTTP ``status_code``."""
        super().__init__(message)
        self.status_code = status_code


class ContextLengthExceeded(ProviderError):  # noqa: N818 - reads as a condition
    """The request did not fit the model's context window; compact and retry."""


class RateLimited(ProviderError):  # noqa: N818 - reads as a condition
    """The provider asked the client to slow down.

    Attributes:
        retry_after: Seconds the provider asked the client to wait, if it said.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        """Build the error, optionally recording the provider's ``retry_after`` hint."""
        super().__init__(message, status_code=status_code)
        self.retry_after = retry_after


class ProviderUnavailable(ProviderError):  # noqa: N818 - reads as a condition
    """The provider could not be reached or failed on its side (retryable).

    Attributes:
        sent: Whether the request may have reached the server. ``False`` only when
            it provably did not (the connection was refused, the name did not
            resolve, connecting timed out): such a request cost nothing. A read
            timeout or a 5xx comes after the server may have read the prompt.
    """

    def __init__(self, message: str, *, status_code: int | None = None, sent: bool = True) -> None:
        """Build the error; ``sent=False`` says the request never left this machine."""
        super().__init__(message, status_code=status_code)
        self.sent = sent


class SandboxError(AtroxError):
    """The sandbox backend failed (container missing, exec failed to start, timeout)."""


class PluginError(AtroxError):
    """A plugin, its manifest or a marketplace cannot be used, fetched or installed.

    The message is fit to show the user. A *component* of a plugin that cannot be
    used is not this: it is reported as a problem and the rest of the plugin loads.
    """


class ToolError(AtroxError):
    """A tool is broken or misused by the harness (unknown tool, invalid spec).

    A tool that *runs* and fails is not this: it returns ``ToolResult(is_error=True)``.
    """


class PolicyDenied(AtroxError):  # noqa: N818 - reads as a condition
    """The policy engine refused an action outside the model-visible tool path.

    Attributes:
        rule: Identifier of the rule that denied the action, if known.
    """

    def __init__(self, message: str, *, rule: str | None = None) -> None:
        """Build the error, optionally recording the denying ``rule``."""
        super().__init__(message)
        self.rule = rule


class SafetyError(AtroxError):
    """Base class of the failures of the harness's recovery tools (snapshots, audit log)."""


class LockTimeout(SafetyError):  # noqa: N818 - reads as a condition
    """Another process held a store's lock for longer than the configured wait."""


class SnapshotError(SafetyError):
    """The snapshot store could not complete an operation (git failed or timed out)."""


class SnapshotNotFound(SnapshotError):  # noqa: N818 - reads as a condition
    """A snapshot id does not exist (never created, or removed by retention)."""


class NothingToUndo(SnapshotError):  # noqa: N818 - reads as a condition
    """There are fewer undoable write steps than were asked for.

    Attributes:
        available: How many steps could be undone.
    """

    def __init__(self, message: str, *, available: int = 0) -> None:
        """Build the error; ``available`` is the number of steps that can be undone."""
        super().__init__(message)
        self.available = available


class AuditError(SafetyError):
    """The audit log could not be written or read."""
