"""The goal state machine: the exhaustive transition-table test."""

from atrox.core.testing import assert_transition_table
from atrox.goals import GOAL_TRANSITIONS, RUNNABLE_STATES, GoalState, new_goal_machine


def test_goal_transitions() -> None:
    assert_transition_table(new_goal_machine, GOAL_TRANSITIONS)


def test_final_states_are_terminal_and_runnable_ones_are_not() -> None:
    finals = {GoalState.COMPLETED, GoalState.FAILED, GoalState.CANCELLED}
    assert {s for s, targets in GOAL_TRANSITIONS.items() if not targets} == finals
    assert not RUNNABLE_STATES & finals
    assert GoalState.PAUSED not in RUNNABLE_STATES
    assert GoalState.BLOCKED not in RUNNABLE_STATES


def test_completion_only_through_the_verifier_or_a_person() -> None:
    reaching = {s for s, targets in GOAL_TRANSITIONS.items() if GoalState.COMPLETED in targets}
    assert reaching == {GoalState.VERIFYING, GoalState.BLOCKED}


def test_every_non_final_state_can_be_cancelled() -> None:
    for state, targets in GOAL_TRANSITIONS.items():
        if targets:
            assert GoalState.CANCELLED in targets, state


def test_a_machine_restored_from_a_persisted_state() -> None:
    machine = new_goal_machine(GoalState.VERIFYING)
    assert machine.state is GoalState.VERIFYING
    assert machine.can(GoalState.COMPLETED)
    assert not machine.can(GoalState.PAUSED)
