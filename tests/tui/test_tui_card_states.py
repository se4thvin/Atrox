"""The state machines of the trust card and the approval card."""

from pathlib import Path

from tui_fixtures import call, running

from atrox.core.testing import assert_transition_table
from atrox.providers.fake import response
from atrox.safety import ApprovalChoice
from atrox.tui.approval import (
    APPROVAL_CARD_TRANSITIONS,
    ApprovalCard,
    ApprovalCardState,
    new_approval_card_machine,
)
from atrox.tui.trust import TRUST_CARD_TRANSITIONS, TrustCardState, new_trust_card_machine


def test_trust_card_transitions() -> None:
    assert_transition_table(new_trust_card_machine, TRUST_CARD_TRANSITIONS)


def test_trust_card_starts_offered_and_ends_decided() -> None:
    machine = new_trust_card_machine()
    assert machine.state is TrustCardState.OFFERED
    assert TRUST_CARD_TRANSITIONS[TrustCardState.DECIDED] == frozenset()


def test_approval_card_transitions() -> None:
    assert_transition_table(new_approval_card_machine, APPROVAL_CARD_TRANSITIONS)


def test_approval_card_starts_choosing_and_ends_answered() -> None:
    machine = new_approval_card_machine()
    assert machine.state is ApprovalCardState.CHOOSING
    assert APPROVAL_CARD_TRANSITIONS[ApprovalCardState.ANSWERED] == frozenset()


def state_of(card: ApprovalCard) -> ApprovalCardState:
    """Read the state through a call, so that mypy does not narrow it between keys."""
    return card.state


async def test_an_approval_card_walks_its_states(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        assert state_of(card) is ApprovalCardState.CHOOSING
        await ui.pilot.press("2")
        await ui.pilot.pause()
        assert state_of(card) is ApprovalCardState.CONFIRMING
        await ui.pilot.press("x")  # not the confirmation: back to choosing, x is typing
        await ui.pilot.pause()
        assert state_of(card) is ApprovalCardState.CHOOSING
        assert card.pending is None
        card.focus()
        await ui.pilot.press("4")
        await ui.pilot.pause()
        assert state_of(card) is ApprovalCardState.FEEDBACK
        await ui.pilot.press("escape")
        await ui.pilot.pause()
        assert state_of(card) is ApprovalCardState.CHOOSING
        await ui.pilot.press("3")
        await ui.settle()
        assert state_of(card) is ApprovalCardState.ANSWERED
        assert card.answer.result().choice is ApprovalChoice.DENY
