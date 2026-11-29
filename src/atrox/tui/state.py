"""The lifecycle of the terminal UI as a state machine.

What a key does depends on where the UI is: Enter sends a message when the agent is
idle and steers it while it works; the first Esc asks the engine to stop the turn
and the second one cancels it at once. That is a lifecycle, so it is an explicit
machine (``docs/ARCHITECTURE.md`` section 3) and not a set of flags::

    IDLE --send--> RUNNING --Esc--> STOPPING --Esc--> CANCELLING
      ^             |    ^              |                  |
      +-------------|----|--------------+------------------+   (the turn ended)
      |             v    | (server back: the turn carries on)
      +---Esc---- WAITING                                       (``atrox.tui.waiting``)

A turn that ended because the model server did not answer leads to ``WAITING``: the
UI waits for the server (with a countdown, Ctrl+R checks at once) and carries the
turn on when it is back; Esc stops waiting.

``CLOSED`` is reached from every state when the application exits.
"""

from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType
from typing import Final

from atrox.core import StateMachine

__all__ = ["BUSY_STATES", "UI_MACHINE_NAME", "UI_TRANSITIONS", "UiState", "new_ui_machine"]

UI_MACHINE_NAME: Final[str] = "tui"


class UiState(Enum):
    """Where the UI is in its life."""

    IDLE = "idle"
    """No turn is running: Enter starts one."""
    RUNNING = "running"
    """A turn is running: Enter steers, Tab queues, Esc interrupts."""
    STOPPING = "stopping"
    """The engine was asked to stop the turn; another Esc cancels it at once."""
    CANCELLING = "cancelling"
    """The turn's task was cancelled; waiting for its clean-up."""
    WAITING = "waiting"
    """The model server did not answer: waiting for it to carry the turn on.

    Not busy: slash commands that need no model work, typed messages are queued.
    """
    CLOSED = "closed"
    """The application is exiting."""


UI_TRANSITIONS: Final[Mapping[UiState, frozenset[UiState]]] = MappingProxyType(
    {
        UiState.IDLE: frozenset({UiState.RUNNING, UiState.CLOSED}),
        UiState.RUNNING: frozenset(
            {UiState.IDLE, UiState.STOPPING, UiState.WAITING, UiState.CLOSED}
        ),
        UiState.STOPPING: frozenset({UiState.IDLE, UiState.CANCELLING, UiState.CLOSED}),
        UiState.CANCELLING: frozenset({UiState.IDLE, UiState.CLOSED}),
        UiState.WAITING: frozenset({UiState.RUNNING, UiState.IDLE, UiState.CLOSED}),
        UiState.CLOSED: frozenset(),
    }
)

BUSY_STATES: Final[frozenset[UiState]] = frozenset(
    {UiState.RUNNING, UiState.STOPPING, UiState.CANCELLING}
)
"""The states in which a turn is running (or being stopped)."""


def new_ui_machine() -> StateMachine[UiState]:
    """Return the UI's state machine in its initial state, ``IDLE``."""
    return StateMachine(UiState.IDLE, UI_TRANSITIONS, name=UI_MACHINE_NAME)
