"""The state machines of the streaming content filters."""

from atrox.core.testing import assert_transition_table
from atrox.providers.contentfilter import (
    HOLD_TRANSITIONS,
    THINK_TRANSITIONS,
    new_hold_machine,
    new_think_machine,
)


def test_think_splitter_transitions() -> None:
    assert_transition_table(new_think_machine, THINK_TRANSITIONS)


def test_holdback_transitions() -> None:
    assert_transition_table(new_hold_machine, HOLD_TRANSITIONS)
