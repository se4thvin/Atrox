from collections.abc import Mapping
from enum import Enum
from typing import Any, Final

import pytest

from atrox.core import IllegalTransition, StateMachine
from atrox.core.testing import assert_transition_table


class Door(Enum):
    OPEN = "open"
    CLOSED = "closed"
    LOCKED = "locked"
    BRICKED_UP = "bricked_up"


class Other(Enum):
    X = "x"


DOOR: Final[Mapping[Door, frozenset[Door]]] = {
    Door.OPEN: frozenset({Door.CLOSED}),
    Door.CLOSED: frozenset({Door.OPEN, Door.LOCKED, Door.BRICKED_UP}),
    Door.LOCKED: frozenset({Door.CLOSED, Door.LOCKED}),
    Door.BRICKED_UP: frozenset(),
}

Change = tuple[Door, Door, str | None]


def new_door() -> StateMachine[Door]:
    return StateMachine(Door.CLOSED, DOOR, name="door")


# --- construction ------------------------------------------------------------------


def test_starts_in_initial_state() -> None:
    door = new_door()
    assert door.state is Door.CLOSED
    assert door.name == "door"
    assert repr(door) == "<StateMachine door state=CLOSED>"


def test_name_defaults_to_enum_name() -> None:
    assert StateMachine(Door.OPEN, DOOR).name == "Door"


def test_table_must_have_a_row_for_every_state() -> None:
    incomplete: dict[Door, frozenset[Door]] = {
        k: v for k, v in DOOR.items() if k is not Door.BRICKED_UP
    }
    with pytest.raises(ValueError, match=r"no row for BRICKED_UP.*empty frozenset"):
        StateMachine(Door.OPEN, incomplete)


def test_table_rejects_foreign_targets() -> None:
    bad: dict[Any, Any] = {**DOOR, Door.OPEN: frozenset({Other.X})}
    with pytest.raises(ValueError, match="not Door members"):
        StateMachine(Door.OPEN, bad)


def test_table_rejects_foreign_keys() -> None:
    bad: dict[Any, Any] = {**DOOR, Other.X: frozenset()}
    with pytest.raises(ValueError, match="not Door members"):
        StateMachine(Door.OPEN, bad)


def test_table_is_copied_and_read_only() -> None:
    source = dict(DOOR)
    door = StateMachine(Door.CLOSED, source)
    source[Door.BRICKED_UP] = frozenset({Door.OPEN})
    assert door.table == DOOR
    assert list(door.table) == list(Door)
    with pytest.raises(TypeError):
        door.table[Door.OPEN] = frozenset()  # type: ignore[index]


# --- transitions -------------------------------------------------------------------


def test_legal_transition_changes_state() -> None:
    door = new_door()
    assert door.can(Door.OPEN)
    assert door.allowed == DOOR[Door.CLOSED]
    door.transition(Door.OPEN)
    assert door.state is Door.OPEN
    assert door.allowed == frozenset({Door.CLOSED})


def test_illegal_transition_raises_and_keeps_state() -> None:
    door = new_door()
    door.transition(Door.OPEN)
    assert not door.can(Door.LOCKED)
    with pytest.raises(IllegalTransition, match=r"door: illegal transition OPEN -> LOCKED") as info:
        door.transition(Door.LOCKED)
    assert door.state is Door.OPEN
    assert info.value.machine == "door"
    assert info.value.from_state is Door.OPEN
    assert info.value.to_state is Door.LOCKED


def test_self_transition_only_when_in_table() -> None:
    door = new_door()
    assert not door.can(Door.CLOSED)
    with pytest.raises(IllegalTransition):
        door.transition(Door.CLOSED)
    door.transition(Door.LOCKED)
    door.transition(Door.LOCKED)
    assert door.state is Door.LOCKED


def test_terminal_state() -> None:
    assert not new_door().is_terminal
    door = new_door()
    door.transition(Door.BRICKED_UP)
    assert door.is_terminal
    assert door.allowed == frozenset()
    for state in Door:
        assert not door.can(state)
        with pytest.raises(IllegalTransition):
            door.transition(state)


# --- observers ---------------------------------------------------------------------


def test_observers_get_old_new_reason_in_subscription_order() -> None:
    calls: list[tuple[str, Change]] = []
    door = StateMachine(
        Door.CLOSED,
        DOOR,
        observers=[lambda old, new, reason: calls.append(("ctor", (old, new, reason)))],
    )
    door.subscribe(lambda old, new, reason: calls.append(("sub", (old, new, reason))))
    door.transition(Door.OPEN, reason="knock")
    door.transition(Door.CLOSED)
    assert calls == [
        ("ctor", (Door.CLOSED, Door.OPEN, "knock")),
        ("sub", (Door.CLOSED, Door.OPEN, "knock")),
        ("ctor", (Door.OPEN, Door.CLOSED, None)),
        ("sub", (Door.OPEN, Door.CLOSED, None)),
    ]


def test_observer_sees_the_new_state() -> None:
    door = new_door()
    seen: list[Door] = []
    door.subscribe(lambda old, new, reason: seen.append(door.state))
    door.transition(Door.OPEN)
    assert seen == [Door.OPEN]


def test_observers_not_called_on_illegal_transition() -> None:
    door = new_door()
    calls: list[Change] = []
    door.subscribe(lambda *change: calls.append(change))
    with pytest.raises(IllegalTransition):
        door.transition(Door.CLOSED)
    assert calls == []


def test_unsubscribe() -> None:
    door = new_door()
    calls: list[Change] = []
    unsubscribe = door.subscribe(lambda *change: calls.append(change))
    door.transition(Door.OPEN)
    unsubscribe()
    unsubscribe()  # harmless
    door.transition(Door.CLOSED)
    assert calls == [(Door.CLOSED, Door.OPEN, None)]


def test_observers_are_per_instance() -> None:
    first, second = new_door(), new_door()
    calls: list[Change] = []
    first.subscribe(lambda *change: calls.append(change))
    second.transition(Door.OPEN)
    assert calls == []


def test_transition_from_inside_an_observer_is_delivered_in_order() -> None:
    door = new_door()
    log: list[tuple[str, Door, Door]] = []

    def auto_close(old: Door, new: Door, reason: str | None) -> None:
        log.append(("first", old, new))
        if new is Door.OPEN:
            door.transition(Door.CLOSED, reason="auto")
            assert door.state is Door.CLOSED  # takes effect immediately

    door.subscribe(auto_close)
    door.subscribe(lambda old, new, reason: log.append(("second", old, new)))
    door.transition(Door.OPEN)
    assert door.state is Door.CLOSED
    assert log == [
        ("first", Door.CLOSED, Door.OPEN),
        ("second", Door.CLOSED, Door.OPEN),
        ("first", Door.OPEN, Door.CLOSED),
        ("second", Door.OPEN, Door.CLOSED),
    ]


def test_observer_exception_propagates_and_state_change_stands() -> None:
    door = new_door()
    calls: list[Change] = []

    def boom(old: Door, new: Door, reason: str | None) -> None:
        if new is Door.OPEN:
            raise RuntimeError("observer failed")

    door.subscribe(boom)
    door.subscribe(lambda *change: calls.append(change))
    with pytest.raises(RuntimeError, match="observer failed"):
        door.transition(Door.OPEN)
    assert door.state is Door.OPEN
    # The machine still works and delivers later changes normally.
    door.transition(Door.CLOSED)
    assert calls == [(Door.OPEN, Door.CLOSED, None)]


def test_observer_unsubscribing_during_delivery_does_not_skip_others() -> None:
    door = new_door()
    calls: list[str] = []

    def once(old: Door, new: Door, reason: str | None) -> None:
        calls.append("once")
        unsubscribe()

    unsubscribe = door.subscribe(once)
    door.subscribe(lambda *change: calls.append("always"))
    door.transition(Door.OPEN)
    door.transition(Door.CLOSED)
    assert calls == ["once", "always", "always"]


# --- the testing helper --------------------------------------------------------------


def test_helper_accepts_a_correct_machine() -> None:
    assert_transition_table(new_door, DOOR)


def test_helper_rejects_a_different_expected_table() -> None:
    expected = {**DOOR, Door.OPEN: frozenset({Door.CLOSED, Door.LOCKED})}
    with pytest.raises(AssertionError, match="differs from the expected table"):
        assert_transition_table(new_door, expected)


def test_helper_rejects_an_expected_table_with_a_missing_row() -> None:
    expected: dict[Door, frozenset[Door]] = {
        k: v for k, v in DOOR.items() if k is not Door.BRICKED_UP
    }
    with pytest.raises(AssertionError, match="differs from the expected table"):
        assert_transition_table(new_door, expected)


def test_helper_rejects_unreachable_states() -> None:
    table: dict[Door, frozenset[Door]] = {
        Door.OPEN: frozenset({Door.CLOSED}),
        Door.CLOSED: frozenset({Door.OPEN}),
        Door.LOCKED: frozenset({Door.CLOSED}),
        Door.BRICKED_UP: frozenset(),
    }
    with pytest.raises(AssertionError, match=r"unreachable from OPEN: LOCKED, BRICKED_UP"):
        assert_transition_table(lambda: StateMachine(Door.OPEN, table), table)


class _Lenient(StateMachine[Door]):
    """Broken on purpose: allows OPEN -> LOCKED although the table does not."""

    def can(self, to: Door) -> bool:
        return super().can(to) or (self.state is Door.OPEN and to is Door.LOCKED)

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        if self.state is Door.OPEN and to is Door.LOCKED:
            return
        super().transition(to, reason=reason)


class _Stuck(StateMachine[Door]):
    """Broken on purpose: refuses the legal CLOSED -> LOCKED."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        if to is Door.LOCKED:
            raise IllegalTransition(self.name, self.state, to)
        super().transition(to, reason=reason)


class _Silent(StateMachine[Door]):
    """Broken on purpose: changes state without telling observers."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        super().transition(to)


class _NoRaise(StateMachine[Door]):
    """Broken on purpose: silently ignores illegal moves."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        if super().can(to):
            super().transition(to, reason=reason)


class _Blind(StateMachine[Door]):
    """Broken on purpose: can() always says no."""

    def can(self, to: Door) -> bool:
        return False


class _NeverTerminal(StateMachine[Door]):
    """Broken on purpose: is_terminal is always False."""

    @property
    def is_terminal(self) -> bool:
        return False


class _WrongError(StateMachine[Door]):
    """Broken on purpose: IllegalTransition names the wrong states."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        if not super().can(to):
            raise IllegalTransition(self.name, to, self.state)
        super().transition(to, reason=reason)


class _Teleport(StateMachine[Door]):
    """Broken on purpose: a refused move still changes the state."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        try:
            super().transition(to, reason=reason)
        except IllegalTransition:
            self._state = Door.CLOSED if self.state is Door.OPEN else self.state
            raise


class _Liar(StateMachine[Door]):
    """Broken on purpose: reports a state it is not in."""

    @property
    def state(self) -> Door:
        return Door.CLOSED


class _Noisy(StateMachine[Door]):
    """Broken on purpose: notifies observers about refused moves."""

    def transition(self, to: Door, *, reason: str | None = None) -> None:
        try:
            super().transition(to, reason=reason)
        except IllegalTransition:
            for observer in self._observers:
                observer(self.state, to, reason)
            raise


@pytest.mark.parametrize(
    ("broken", "message"),
    [
        (_Lenient, r"OPEN -> LOCKED: illegal, but can\(\) is True"),
        (_Stuck, r"CLOSED -> LOCKED: legal, but transition\(\) raised"),
        (_Silent, r"observer saw"),
        (_NoRaise, r"illegal, but transition\(\) did not raise"),
        (_Blind, r"legal, but can\(\) is False"),
        (_NeverTerminal, r"is_terminal is wrong in BRICKED_UP"),
        (_WrongError, r"IllegalTransition names the wrong states"),
        (_Teleport, r"state changed to CLOSED on a refused move"),
        (_Liar, r"could not drive the machine to OPEN"),
        (_Noisy, r"observer was notified of a refused move"),
    ],
)
def test_helper_catches_broken_machines(broken: type[StateMachine[Door]], message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        assert_transition_table(lambda: broken(Door.CLOSED, DOOR, name="door"), DOOR)


def test_helper_reports_wrong_landing_state() -> None:
    class Detour(StateMachine[Door]):
        def transition(self, to: Door, *, reason: str | None = None) -> None:
            super().transition(to, reason=reason)
            if to is Door.LOCKED and reason == "assert_transition_table":
                self._state = Door.CLOSED

    with pytest.raises(AssertionError, match=r"state is CLOSED after the transition"):
        assert_transition_table(lambda: Detour(Door.CLOSED, DOOR, name="door"), DOOR)
