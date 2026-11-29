"""The two state machines of the engine: every legal move works, every other one raises."""

from atrox.core.testing import assert_transition_table
from atrox.engine import (
    LOOP_MACHINE_NAME,
    LOOP_TRANSITIONS,
    TOOL_CALL_TRANSITIONS,
    LoopState,
    ToolCallState,
    new_loop_machine,
    new_tool_call_machine,
)


def test_loop_transition_table() -> None:
    assert_transition_table(new_loop_machine, LOOP_TRANSITIONS)


def test_tool_call_transition_table() -> None:
    assert_transition_table(new_tool_call_machine, TOOL_CALL_TRANSITIONS)


def test_loop_machine_starts_idle_and_only_closed_is_final() -> None:
    machine = new_loop_machine()

    assert machine.state is LoopState.IDLE
    assert machine.name == LOOP_MACHINE_NAME == "agent_loop"
    assert [state for state in LoopState if not LOOP_TRANSITIONS[state]] == [LoopState.CLOSED]
    # A turn can start from every resting state, and a running turn cannot be closed.
    for resting in (LoopState.IDLE, LoopState.DONE, LoopState.FAILED, LoopState.INTERRUPTED):
        assert LOOP_TRANSITIONS[resting] >= {LoopState.AWAITING_MODEL, LoopState.CLOSED}
    for busy in (
        LoopState.AWAITING_MODEL,
        LoopState.RUNNING_TOOLS,
        LoopState.AWAITING_APPROVAL,
        LoopState.COMPACTING,
    ):
        assert LoopState.CLOSED not in LOOP_TRANSITIONS[busy]
        assert LOOP_TRANSITIONS[busy] >= {LoopState.FAILED, LoopState.INTERRUPTED}


def test_tool_call_machine_ends_in_exactly_one_of_four_states() -> None:
    machine = new_tool_call_machine()

    assert machine.state is ToolCallState.REQUESTED
    final = {state for state in ToolCallState if not TOOL_CALL_TRANSITIONS[state]}
    assert final == {
        ToolCallState.DENIED,
        ToolCallState.COMPLETED,
        ToolCallState.FAILED,
        ToolCallState.CANCELLED,
    }
    # A call can be cancelled at any point before it has ended.
    for state in ToolCallState:
        if state not in final:
            assert ToolCallState.CANCELLED in TOOL_CALL_TRANSITIONS[state]
    # Nothing runs without having been approved.
    sources = [s for s in ToolCallState if ToolCallState.RUNNING in TOOL_CALL_TRANSITIONS[s]]
    assert sources == [ToolCallState.APPROVED]
