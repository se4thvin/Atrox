"""Exceptions raised by the safety layer.

All subclass :class:`atrox.core.errors.AtroxError`, so callers can catch the whole
family at a task boundary. They describe failures of the *harness's* recovery tools
(snapshot store, audit log); they are never shown to the model as tool output.
"""

from atrox.core.errors import AtroxError

__all__ = [
    "AuditError",
    "LockTimeout",
    "NothingToUndo",
    "SafetyError",
    "SnapshotError",
    "SnapshotNotFound",
]


class SafetyError(AtroxError):
    """Base class of the safety layer's failures."""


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
        """Create the error; ``available`` is the number of steps that can be undone."""
        super().__init__(message)
        self.available = available


class AuditError(SafetyError):
    """The audit log could not be written or read."""
