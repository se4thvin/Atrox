"""The state machines of the engine: every legal move works, every other one raises."""

from atrox.core import TurnId
from atrox.core.testing import assert_transition_table
from atrox.engine import (
    LOOP_MACHINE_NAME,
    LOOP_TRANSITIONS,
    TOOL_CALL_TRANSITIONS,
    TURN_COMPACTION_TRANSITIONS,
    LoopState,
    ToolCallState,
    TurnCompaction,
    TurnLimits,
    new_loop_machine,
    new_tool_call_machine,
    new_turn_compaction_machine,
)
from atrox.engine.loop import _compaction_failed, _compaction_succeeded, _Turn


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


def test_turn_compaction_transition_table() -> None:
    assert_transition_table(new_turn_compaction_machine, TURN_COMPACTION_TRANSITIONS)
    assert new_turn_compaction_machine().state is TurnCompaction.CLEAR
    # Nothing is final: a compaction that succeeds clears the machine from anywhere.
    for state in (TurnCompaction.FAILING, TurnCompaction.HELD_BACK):
        assert TurnCompaction.CLEAR in TURN_COMPACTION_TRANSITIONS[state]


def test_a_turns_compaction_failures_move_its_machine() -> None:
    # The loop's helpers, as `Agent._compact` calls them (the limit is two).
    turn = _Turn(turn_id=TurnId("trn_1"), started=0.0, limits=TurnLimits(1, 1, 1.0))
    seen: list[tuple[TurnCompaction, int]] = []

    for step in (_compaction_failed, _compaction_failed, _compaction_failed):
        step(turn)
        seen.append((turn.compaction.state, turn.compaction_failures))
    _compaction_succeeded(turn)
    seen.append((turn.compaction.state, turn.compaction_failures))
    _compaction_failed(turn)
    _compaction_succeeded(turn)
    seen.append((turn.compaction.state, turn.compaction_failures))

    assert seen == [
        (TurnCompaction.FAILING, 1),
        (TurnCompaction.HELD_BACK, 2),
        (TurnCompaction.HELD_BACK, 3),
        (TurnCompaction.CLEAR, 0),
        (TurnCompaction.CLEAR, 0),
    ]
