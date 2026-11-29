"""The goal state machine: the exhaustive transition-table test."""

from atrox.core.testing import assert_transition_table
from atrox.goals import (
    ENDED_STATES,
    GOAL_TRANSITIONS,
    RUNNABLE_STATES,
    GoalState,
    new_goal_machine,
)


def test_goal_transitions() -> None:
    assert_transition_table(new_goal_machine, GOAL_TRANSITIONS)


def test_final_states_and_the_one_way_back_from_failure() -> None:
    terminal = {s for s, targets in GOAL_TRANSITIONS.items() if not targets}
    assert terminal == {GoalState.COMPLETED, GoalState.CANCELLED}
    # A failed goal can only be reopened (by `atrox goal extend`), never resumed into work.
    assert GOAL_TRANSITIONS[GoalState.FAILED] == frozenset({GoalState.ACTIVE})
    assert {GoalState.COMPLETED, GoalState.FAILED, GoalState.CANCELLED} == ENDED_STATES
    assert not RUNNABLE_STATES & ENDED_STATES
    assert GoalState.PAUSED not in RUNNABLE_STATES
    assert GoalState.BLOCKED not in RUNNABLE_STATES


def test_completion_only_through_the_verifier_or_a_person() -> None:
    reaching = {s for s, targets in GOAL_TRANSITIONS.items() if GoalState.COMPLETED in targets}
    assert reaching == {GoalState.VERIFYING, GoalState.BLOCKED}


def test_every_state_that_has_not_ended_can_be_cancelled() -> None:
    for state, targets in GOAL_TRANSITIONS.items():
        if state not in ENDED_STATES:
            assert GoalState.CANCELLED in targets, state


def test_a_machine_restored_from_a_persisted_state() -> None:
    machine = new_goal_machine(GoalState.VERIFYING)
    assert machine.state is GoalState.VERIFYING
    assert machine.can(GoalState.COMPLETED)
    assert not machine.can(GoalState.PAUSED)
