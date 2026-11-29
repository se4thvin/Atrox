"""The exceptions of the goal layer (all subclass ``AtroxError``)."""

from atrox.core.errors import AtroxError

__all__ = [
    "GoalBusyError",
    "GoalError",
    "GoalFileError",
    "GoalNotFoundError",
    "WorkspaceBusyError",
]


class GoalError(AtroxError):
    """A goal operation could not be carried out (the message says why)."""


class GoalFileError(GoalError):
    """A goal file (``goal.md``, ``verify.sh`` or the state file) is missing or invalid."""


class GoalNotFoundError(GoalError):
    """No goal with the given id (or id prefix) exists in the workspace."""


class GoalBusyError(GoalError):
    """Another supervisor is already running the goal (its run lock is held)."""


class WorkspaceBusyError(GoalBusyError):
    """A supervisor runs another goal of the same workspace (one active goal at a time)."""
