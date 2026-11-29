"""A small explicit state machine: enum states and a literal transition table.

Every multi-step lifecycle in ATROX (agent loop, compaction, tool call, MCP
connection, goal, sandbox container) is one of these, never a set of boolean flags
(``docs/ARCHITECTURE.md`` section 3). The pattern is always the same: an enum, a
literal table next to it, and a factory::

    class Door(Enum):
        OPEN = "open"
        CLOSED = "closed"
        BRICKED_UP = "bricked_up"

    DOOR_TRANSITIONS: Final[Mapping[Door, frozenset[Door]]] = {
        Door.OPEN: frozenset({Door.CLOSED}),
        Door.CLOSED: frozenset({Door.OPEN, Door.BRICKED_UP}),
        Door.BRICKED_UP: frozenset(),            # terminal: nothing leaves it
    }

    def new_door() -> StateMachine[Door]:
        return StateMachine(Door.CLOSED, DOOR_TRANSITIONS, name="door")

    door = new_door()
    door.subscribe(lambda old, new, reason: emit(StateChanged(old, new, reason)))
    door.transition(Door.OPEN, reason="knock")
    door.transition(Door.BRICKED_UP)             # raises IllegalTransition

and one test per machine, which walks every legal transition and checks that every
other one raises::

    def test_door_transitions() -> None:
        assert_transition_table(new_door, DOOR_TRANSITIONS)   # atrox.core.testing

The table is validated when the machine is built: every member of the enum must be
a key (a terminal state maps to an empty set), so a state added to the enum without
a row fails at start-up, not at the first transition.

Observers are how the layers above turn transitions into events. They are plain
synchronous callables held by the machine instance (no globals), called in
subscription order after the state has changed. A transition requested from inside
an observer takes effect immediately and its notification is delivered after the one
in progress, so every observer sees every change in the order it happened.

A failing observer cannot hide a change from the others: the state is committed
first, every observer is called for every pending change, and only then, if any of
them raised, ``transition`` raises one ``ObserverError`` carrying all the exceptions.
The state change stands.
"""

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from types import MappingProxyType
from typing import Final, Generic, TypeAlias, TypeVar

from atrox.core.errors import IllegalTransition, ObserverError

__all__ = ["StateMachine", "TransitionObserver", "TransitionTable"]

S = TypeVar("S", bound=Enum)

TransitionTable: TypeAlias = Mapping[S, frozenset[S]]
"""For each state, the set of states it may move to (empty for a terminal state)."""

TransitionObserver: TypeAlias = Callable[[S, S, str | None], None]
"""Called as ``observer(old, new, reason)`` after each transition."""


class StateMachine(Generic[S]):
    """Tracks the current state of one lifecycle and refuses illegal moves.

    Attributes:
        name: Label used in error messages (defaults to the enum's class name).
    """

    def __init__(
        self,
        initial: S,
        transitions: Mapping[S, frozenset[S]],
        *,
        name: str | None = None,
        observers: Iterable[Callable[[S, S, str | None], None]] = (),
    ) -> None:
        """Create a machine in state ``initial``.

        Args:
            initial: The starting state.
            transitions: The complete transition table: one key per enum member.
            name: Label for error messages. Defaults to the enum's class name.
            observers: Callables subscribed from the start, as with ``subscribe``.

        Raises:
            ValueError: If the table does not have exactly one row per member of the
                enum, or a row contains something that is not a member of it.
        """
        states = type(initial)
        self.name: Final[str] = name if name is not None else states.__name__
        members = set(states)
        missing = members - set(transitions)
        if missing:
            raise ValueError(
                f"{self.name}: transition table has no row for {_names(missing)}; "
                "terminal states need an empty frozenset"
            )
        foreign = [s for s in transitions if s not in members]
        foreign += [t for targets in transitions.values() for t in targets if t not in members]
        if foreign:
            raise ValueError(
                f"{self.name}: transition table contains values that are not "
                f"{states.__name__} members: {foreign!r}"
            )
        self._table: Final[Mapping[S, frozenset[S]]] = MappingProxyType(
            {state: frozenset(transitions[state]) for state in states}
        )
        self._state: S = initial
        # Keyed by a per-subscription token so that the same callable can be
        # subscribed twice and each subscription removed on its own.
        self._observers: dict[int, Callable[[S, S, str | None], None]] = {}
        self._next_token = 0
        for observer in observers:
            self.subscribe(observer)
        self._undelivered: Final[deque[tuple[S, S, str | None]]] = deque()

    @property
    def state(self) -> S:
        """The current state."""
        return self._state

    @property
    def table(self) -> Mapping[S, frozenset[S]]:
        """The transition table (read-only view, in enum definition order)."""
        return self._table

    @property
    def allowed(self) -> frozenset[S]:
        """The states the machine may move to from the current one."""
        return self._table[self._state]

    @property
    def is_terminal(self) -> bool:
        """Whether the current state has no outgoing transitions."""
        return not self._table[self._state]

    def can(self, to: S) -> bool:
        """Return whether ``transition(to)`` would be legal right now."""
        return to in self._table[self._state]

    def transition(self, to: S, *, reason: str | None = None) -> None:
        """Move to state ``to`` and notify the observers.

        Args:
            to: The state to move to.
            reason: Optional human-readable cause, passed on to the observers.

        Raises:
            IllegalTransition: If the table does not allow the move. The state is
                unchanged and no observer is called.
            ObserverError: If one or more observers raised. The state has changed and
                every observer has been called.
        """
        old = self._state
        if to not in self._table[old]:
            raise IllegalTransition(self.name, old, to)
        self._state = to
        self._undelivered.append((old, to, reason))
        if len(self._undelivered) > 1:
            # Called from inside an observer: the delivery loop below, further up the
            # stack, sends this change after the one it is working on.
            return
        errors: list[Exception] = []
        try:
            while self._undelivered:
                change = self._undelivered[0]
                for observer in tuple(self._observers.values()):
                    try:
                        observer(*change)
                    except Exception as exc:  # collected and re-raised below
                        errors.append(exc)
                self._undelivered.popleft()
        finally:
            # Only non-empty if a BaseException (cancellation, Ctrl-C) cut delivery short.
            self._undelivered.clear()
        if errors:
            raise ObserverError(self.name, errors) from ExceptionGroup(
                f"{self.name}: observer errors", errors
            )

    def subscribe(self, observer: Callable[[S, S, str | None], None]) -> Callable[[], None]:
        """Register ``observer`` to be called as ``observer(old, new, reason)``.

        Args:
            observer: Synchronous callable; it runs inside ``transition``.

        Returns:
            A function that removes this subscription (calling it twice is harmless).
        """
        token = self._next_token
        self._next_token += 1
        self._observers[token] = observer

        def unsubscribe() -> None:
            self._observers.pop(token, None)

        return unsubscribe

    def __repr__(self) -> str:
        """Return ``<StateMachine name state=NAME>``."""
        return f"<StateMachine {self.name} state={self._state.name}>"


def _names(states: Iterable[Enum]) -> str:
    return ", ".join(sorted(state.name for state in states))
