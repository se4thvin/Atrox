"""The state machines of the engine: agent loop, tool call, a turn's compactions.

All follow ``docs/ARCHITECTURE.md`` section 3: an enum, a literal transition table
next to it and a factory. ``tests/engine/test_engine_states.py`` walks every legal
transition and checks that every other one raises.

Agent loop
----------

::

    idle ──► awaiting_model ◄──────────────┐
                │   ▲                      │
                ▼   │ tool results         │ new turn / resume
           running_tools ◄─► awaiting_approval
                │
                ▼
      done · failed · interrupted ──► closed

* ``IDLE``: the session exists and no turn has run in this process yet.
* ``AWAITING_MODEL``: a request is being sent or its response streamed. Recovery
  nudges (an empty or cut-off response) stay in this state.
* ``RUNNING_TOOLS``: the tool calls of the last response are being run.
* ``AWAITING_APPROVAL``: a tool call waits for a person to allow or deny it.
* ``COMPACTING``: the history is being compacted (on the threshold, or because
  the request did not fit the window).
* ``DONE``: the last turn ended because the model replied without a tool call.
* ``FAILED``: the last turn was stopped by an error or by the loop guard.
* ``INTERRUPTED``: the last turn was stopped from outside (the user, a cap, a
  model server that went away) and can be continued.
* ``CLOSED``: the session is over; nothing leaves this state.

``DONE``, ``FAILED`` and ``INTERRUPTED`` are resting states, not terminal ones: the
next user message (or a resume) starts a new turn from any of them.

Tool call
---------

::

    requested ──► awaiting_approval ──► approved ──► running ──► completed
        │                │                 │            │
        │                ├──► denied       │            ├──► failed
        ├──► approved    │                 │            │
        ├──► denied      └──► cancelled ◄──┴────────────┘
        ├──► failed          (also from requested)
        └──► cancelled

``FAILED`` straight from ``REQUESTED`` is a call that cannot run at all (the
arguments could not be parsed, the tool does not exist); ``FAILED`` from
``APPROVED`` (not drawn) is a routed call whose tool was removed or redefined while
the approval was pending, so it is not run after all. ``COMPLETED`` means the
tool ran and returned a result that is not an error; ``FAILED`` after ``RUNNING``
that it ran and failed, timed out or raised. ``CANCELLED`` is an interrupt.
Whatever the final state, the call gets a result in the history.

Compaction retries of a turn
----------------------------
::

    clear ──► failing ──► held_back
      ▲          │            │
      └──────────┴────────────┘     (a compaction that succeeds)

``clear`` goes straight to ``held_back`` only with a limit of one failure.

* ``CLEAR``: no compaction of this turn has failed since the last one that
  succeeded. After a compaction for a request that did not fit, this is what
  says the request may be sent again.
* ``FAILING``: the last compactions failed, fewer than the limit in a row.
* ``HELD_BACK``: the limit was reached: the history is not compacted on the
  threshold any more this turn. A request that does not fit is still compacted
  for (the alternative is ending the turn), and a success clears the machine.

Each turn has its own machine. It publishes no ``state.changed`` events: every
failure is a ``compaction.failed`` event with the count in a row already
(``docs/ARCHITECTURE.md`` section 3).
"""

from collections.abc import Mapping
from enum import Enum
from typing import Final

from atrox.core import StateMachine

__all__ = [
    "LOOP_MACHINE_NAME",
    "LOOP_TRANSITIONS",
    "TOOL_CALL_MACHINE_NAME",
    "TOOL_CALL_TRANSITIONS",
    "TURN_COMPACTION_MACHINE_NAME",
    "TURN_COMPACTION_TRANSITIONS",
    "LoopState",
    "ToolCallState",
    "TurnCompaction",
    "new_loop_machine",
    "new_tool_call_machine",
    "new_turn_compaction_machine",
]

LOOP_MACHINE_NAME: Final[str] = "agent_loop"
"""Name of the loop machine in ``state.changed`` events."""

TOOL_CALL_MACHINE_NAME: Final[str] = "tool_call"
"""Name of a tool-call machine in error messages."""

TURN_COMPACTION_MACHINE_NAME: Final[str] = "turn_compaction"
"""Name of a turn's compaction-retry machine in error messages."""


class LoopState(Enum):
    """Lifecycle of the agent loop (see the module docstring)."""

    IDLE = "idle"
    AWAITING_MODEL = "awaiting_model"
    RUNNING_TOOLS = "running_tools"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPACTING = "compacting"
    DONE = "done"
    FAILED = "failed"
    INTERRUPTED = "interrupted"
    CLOSED = "closed"


LOOP_TRANSITIONS: Final[Mapping[LoopState, frozenset[LoopState]]] = {
    LoopState.IDLE: frozenset({LoopState.AWAITING_MODEL, LoopState.CLOSED}),
    LoopState.AWAITING_MODEL: frozenset(
        {
            LoopState.RUNNING_TOOLS,
            LoopState.COMPACTING,
            LoopState.DONE,
            LoopState.FAILED,
            LoopState.INTERRUPTED,
        }
    ),
    LoopState.RUNNING_TOOLS: frozenset(
        {
            LoopState.AWAITING_APPROVAL,
            LoopState.AWAITING_MODEL,
            LoopState.FAILED,
            LoopState.INTERRUPTED,
        }
    ),
    LoopState.AWAITING_APPROVAL: frozenset(
        {LoopState.RUNNING_TOOLS, LoopState.FAILED, LoopState.INTERRUPTED}
    ),
    LoopState.COMPACTING: frozenset(
        {LoopState.AWAITING_MODEL, LoopState.FAILED, LoopState.INTERRUPTED}
    ),
    LoopState.DONE: frozenset({LoopState.AWAITING_MODEL, LoopState.CLOSED}),
    LoopState.FAILED: frozenset({LoopState.AWAITING_MODEL, LoopState.CLOSED}),
    LoopState.INTERRUPTED: frozenset({LoopState.AWAITING_MODEL, LoopState.CLOSED}),
    LoopState.CLOSED: frozenset(),
}
"""Legal moves of the agent loop."""


class ToolCallState(Enum):
    """Lifecycle of one tool call (see the module docstring)."""

    REQUESTED = "requested"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    DENIED = "denied"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


TOOL_CALL_TRANSITIONS: Final[Mapping[ToolCallState, frozenset[ToolCallState]]] = {
    ToolCallState.REQUESTED: frozenset(
        {
            ToolCallState.AWAITING_APPROVAL,
            ToolCallState.APPROVED,
            ToolCallState.DENIED,
            ToolCallState.FAILED,
            ToolCallState.CANCELLED,
        }
    ),
    ToolCallState.AWAITING_APPROVAL: frozenset(
        {ToolCallState.APPROVED, ToolCallState.DENIED, ToolCallState.CANCELLED}
    ),
    ToolCallState.APPROVED: frozenset(
        {ToolCallState.RUNNING, ToolCallState.FAILED, ToolCallState.CANCELLED}
    ),
    ToolCallState.DENIED: frozenset(),
    ToolCallState.RUNNING: frozenset(
        {ToolCallState.COMPLETED, ToolCallState.FAILED, ToolCallState.CANCELLED}
    ),
    ToolCallState.COMPLETED: frozenset(),
    ToolCallState.FAILED: frozenset(),
    ToolCallState.CANCELLED: frozenset(),
}
"""Legal moves of one tool call."""


class TurnCompaction(Enum):
    """How the compactions of the turn in progress went (see the module docstring)."""

    CLEAR = "clear"
    FAILING = "failing"
    HELD_BACK = "held_back"


TURN_COMPACTION_TRANSITIONS: Final[Mapping[TurnCompaction, frozenset[TurnCompaction]]] = {
    TurnCompaction.CLEAR: frozenset({TurnCompaction.FAILING, TurnCompaction.HELD_BACK}),
    TurnCompaction.FAILING: frozenset({TurnCompaction.CLEAR, TurnCompaction.HELD_BACK}),
    TurnCompaction.HELD_BACK: frozenset({TurnCompaction.CLEAR}),
}
"""Legal moves of a turn's compaction retries. A failure in ``FAILING`` that stays
under the limit, or in ``HELD_BACK``, is no move."""


def new_loop_machine() -> StateMachine[LoopState]:
    """Return a new agent-loop machine in ``IDLE``."""
    return StateMachine(LoopState.IDLE, LOOP_TRANSITIONS, name=LOOP_MACHINE_NAME)


def new_tool_call_machine() -> StateMachine[ToolCallState]:
    """Return a new tool-call machine in ``REQUESTED``."""
    return StateMachine(ToolCallState.REQUESTED, TOOL_CALL_TRANSITIONS, name=TOOL_CALL_MACHINE_NAME)


def new_turn_compaction_machine() -> StateMachine[TurnCompaction]:
    """Return a new compaction-retry machine for a turn, in ``CLEAR``."""
    return StateMachine(
        TurnCompaction.CLEAR, TURN_COMPACTION_TRANSITIONS, name=TURN_COMPACTION_MACHINE_NAME
    )
