"""The goal lifecycle: states and the literal transition table.

::

    DRAFT ──approve──▶ ACTIVE ──▶ WORKING ──claim──▶ VERIFYING ──pass──▶ COMPLETED
                         ▲          │  ▲  │            │
                         │          │  │  └─sleep/job─▶ SLEEPING / WAITING_ON_JOB
                         └──────────┘  └──────wake──────┘
                     (session ended,        │
                      verifier failed) ◀────┘ fail

plus ``BLOCKED`` (the agent needs the user, or sessions stopped making progress),
``PAUSED`` (the user paused it), ``FAILED`` (a budget ran out) and ``CANCELLED``.

``ACTIVE`` is the checkpoint between two work sessions: budgets and the
no-progress counter are checked there, and a goal found in ``ACTIVE`` after a crash
simply starts its next session. ``WORKING`` means a work session is (or was, if
the process died) running; ``VERIFYING`` that the pristine ``verify.sh`` is (or
was) running. Both are re-entered safely on resume: a cut-off session counts as
used and the next one starts fresh; an interrupted verification runs again.

``FAILED -> ACTIVE`` is the one way back from a failure, and only for a goal that
ran out of a budget: the user raises the budget (``atrox goal extend``); the move is
explicit and audited. Other failures stay final (``GoalControl.extend`` refuses).

``PAUSED`` is a state rather than a flag (``docs/ARCHITECTURE.md`` section 3), so
a paused goal survives a restart as paused. ``BLOCKED -> COMPLETED`` is the one way
a goal without a verifier completes: a person confirms it (``atrox goal confirm``).
"""

from collections.abc import Mapping
from enum import Enum
from types import MappingProxyType
from typing import Final

from atrox.core.statemachine import StateMachine

__all__ = [
    "ENDED_STATES",
    "GOAL_MACHINE_NAME",
    "GOAL_TRANSITIONS",
    "RUNNABLE_STATES",
    "GoalState",
    "new_goal_machine",
]

GOAL_MACHINE_NAME: Final[str] = "goal"


class GoalState(Enum):
    """Where a goal is in its life (persisted by value in the state file)."""

    DRAFT = "draft"
    ACTIVE = "active"
    WORKING = "working"
    SLEEPING = "sleeping"
    WAITING_ON_JOB = "waiting_on_job"
    VERIFYING = "verifying"
    PAUSED = "paused"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


_S = GoalState

GOAL_TRANSITIONS: Final[Mapping[GoalState, frozenset[GoalState]]] = MappingProxyType(
    {
        _S.DRAFT: frozenset({_S.ACTIVE, _S.CANCELLED}),
        _S.ACTIVE: frozenset({_S.WORKING, _S.PAUSED, _S.BLOCKED, _S.FAILED, _S.CANCELLED}),
        _S.WORKING: frozenset(
            {
                _S.ACTIVE,
                _S.VERIFYING,
                _S.SLEEPING,
                _S.WAITING_ON_JOB,
                _S.BLOCKED,
                _S.PAUSED,
                _S.FAILED,
                _S.CANCELLED,
            }
        ),
        _S.SLEEPING: frozenset({_S.WORKING, _S.PAUSED, _S.FAILED, _S.CANCELLED}),
        _S.WAITING_ON_JOB: frozenset({_S.WORKING, _S.PAUSED, _S.FAILED, _S.CANCELLED}),
        # FAILED: the wall-clock budget ran out while the verifier could not run.
        _S.VERIFYING: frozenset({_S.COMPLETED, _S.ACTIVE, _S.BLOCKED, _S.FAILED, _S.CANCELLED}),
        _S.PAUSED: frozenset({_S.ACTIVE, _S.CANCELLED}),
        _S.BLOCKED: frozenset({_S.ACTIVE, _S.COMPLETED, _S.CANCELLED}),
        _S.COMPLETED: frozenset(),
        # Only `atrox goal extend`, for a goal that failed on a budget (GoalControl).
        _S.FAILED: frozenset({_S.ACTIVE}),
        _S.CANCELLED: frozenset(),
    }
)
"""Legal moves of a goal (see the module docstring)."""

RUNNABLE_STATES: Final[frozenset[GoalState]] = frozenset(
    {_S.ACTIVE, _S.WORKING, _S.SLEEPING, _S.WAITING_ON_JOB, _S.VERIFYING}
)
"""States a supervisor carries on from; the others wait for a person or are final."""

ENDED_STATES: Final[frozenset[GoalState]] = frozenset({_S.COMPLETED, _S.FAILED, _S.CANCELLED})
"""States in which the goal's work is over (``FAILED`` can only be reopened by
``atrox goal extend`` after a budget ran out)."""


def new_goal_machine(initial: GoalState = GoalState.DRAFT) -> StateMachine[GoalState]:
    """Return a goal machine in ``initial`` (the persisted state when resuming)."""
    return StateMachine(initial, GOAL_TRANSITIONS, name=GOAL_MACHINE_NAME)
