"""Test helpers for code built on ``atrox.core``.

Importable from tests of any layer. Failures are raised as ``AssertionError`` with
explicit ``raise`` statements, so the helpers keep working under ``python -O``.
"""

import asyncio
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from types import TracebackType
from typing import Any, Final, TypeVar

from atrox.core.errors import IllegalTransition
from atrox.core.statemachine import StateMachine

__all__ = ["FsyncCall", "FsyncProbe", "assert_transition_table"]

S = TypeVar("S", bound=Enum)


def assert_transition_table(
    machine_factory: Callable[[], StateMachine[S]],
    table: Mapping[S, frozenset[S]],
) -> None:
    """Check that a state machine implements exactly the transitions in ``table``.

    Starting from a fresh machine each time, the helper drives the machine to every
    state and then tries to move to every member of the enum:

    * a move listed in ``table`` must be reported by ``can``, succeed, land in the
      target state and notify observers with ``(old, new, reason)``;
    * every other move must be refused by ``can``, raise ``IllegalTransition``, leave
      the state unchanged and notify nobody.

    It also checks that the machine's own table equals ``table``, that ``is_terminal``
    is true exactly for the states with no way out, and that every state can be
    reached from the initial one (an unreachable state is a table bug).

    Args:
        machine_factory: Returns a new machine in its initial state on every call.
        table: The expected transition table, normally the module-level literal the
            machine is built from.

    Raises:
        AssertionError: On the first difference found.
    """
    probe = machine_factory()
    name = probe.name
    states = list(type(probe.state))
    if dict(probe.table) != {state: frozenset(targets) for state, targets in table.items()}:
        raise AssertionError(f"{name}: machine table differs from the expected table")

    paths = _shortest_paths(probe.state, table)
    unreachable = [state.name for state in states if state not in paths]
    if unreachable:
        raise AssertionError(
            f"{name}: unreachable from {probe.state.name}: {', '.join(unreachable)}"
        )

    for source in states:
        for target in states:
            machine = machine_factory()
            for step in paths[source]:
                machine.transition(step)
            if machine.state is not source:
                raise AssertionError(f"{name}: could not drive the machine to {source.name}")
            if machine.is_terminal != (not table[source]):
                raise AssertionError(f"{name}: is_terminal is wrong in {source.name}")
            seen: list[tuple[S, S, str | None]] = []
            machine.subscribe(_recorder(seen))
            move = f"{name}: {source.name} -> {target.name}"
            if target in table[source]:
                _assert_legal(machine, source, target, seen, move)
            else:
                _assert_illegal(machine, source, target, seen, move)


def _recorder(seen: list[tuple[S, S, str | None]]) -> Callable[[S, S, str | None], None]:
    def record(old: S, new: S, reason: str | None) -> None:
        seen.append((old, new, reason))

    return record


def _shortest_paths(initial: S, table: Mapping[S, frozenset[S]]) -> dict[S, tuple[S, ...]]:
    """Return, for each reachable state, the transitions that lead to it from ``initial``."""
    paths: dict[S, tuple[S, ...]] = {initial: ()}
    queue = deque([initial])
    while queue:
        state = queue.popleft()
        # Sorted by name so the walk is the same on every run.
        for target in sorted(table[state], key=lambda s: s.name):
            if target not in paths:
                paths[target] = (*paths[state], target)
                queue.append(target)
    return paths


def _assert_legal(
    machine: StateMachine[S],
    source: S,
    target: S,
    seen: list[tuple[S, S, str | None]],
    move: str,
) -> None:
    if not machine.can(target):
        raise AssertionError(f"{move}: legal, but can() is False")
    try:
        machine.transition(target, reason="assert_transition_table")
    except IllegalTransition as exc:
        raise AssertionError(f"{move}: legal, but transition() raised") from exc
    if machine.state is not target:
        raise AssertionError(f"{move}: state is {machine.state.name} after the transition")
    if seen != [(source, target, "assert_transition_table")]:
        raise AssertionError(f"{move}: observer saw {seen!r}")


def _assert_illegal(
    machine: StateMachine[S],
    source: S,
    target: S,
    seen: list[tuple[S, S, str | None]],
    move: str,
) -> None:
    if machine.can(target):
        raise AssertionError(f"{move}: illegal, but can() is True")
    try:
        machine.transition(target)
    except IllegalTransition as exc:
        if exc.from_state is not source or exc.to_state is not target:
            raise AssertionError(f"{move}: IllegalTransition names the wrong states") from exc
    else:
        raise AssertionError(f"{move}: illegal, but transition() did not raise")
    if machine.state is not source:
        raise AssertionError(f"{move}: state changed to {machine.state.name} on a refused move")
    if seen:
        raise AssertionError(f"{move}: observer was notified of a refused move")


@dataclass(frozen=True)
class FsyncCall:
    """One ``os.fsync`` seen by :class:`FsyncProbe`.

    Attributes:
        seconds: How long it took (the probe's delay included).
        on_loop: Whether it ran on a thread that runs an asyncio event loop, i.e.
            whether it blocked that loop.
    """

    seconds: float
    on_loop: bool


class FsyncProbe:
    """Count and time every ``os.fsync`` while active; optionally make each one slow.

    A test hook for the durability work (issue #107): it replaces ``os.fsync``
    for as long as the ``with`` block runs, records each call (:class:`FsyncCall`),
    and sleeps ``delay_s`` after the real ``fsync``, in the calling thread, as a
    slow disk would. An ``fsync`` on the event loop's thread then stalls the loop
    for ``delay_s``; one in a worker thread does not.

    ``during``, if given, is called in the calling thread after that sleep, while
    the ``fsync`` is still in progress for its caller: a test can wait there for
    proof that the event loop kept running (a heartbeat's next ticks) instead of
    judging a stall by the wall clock.

    Example::

        with FsyncProbe(delay_s=0.5) as probe:
            ...
        assert probe.on_loop == ()
    """

    def __init__(self, delay_s: float = 0.0, *, during: Callable[[], None] | None = None) -> None:
        """Create the probe; nothing is replaced until it is entered."""
        self.delay_s: Final[float] = delay_s
        self._during: Final[Callable[[], None] | None] = during
        self._calls: Final[list[FsyncCall]] = []
        self._lock: Final[threading.Lock] = threading.Lock()
        self._real: Callable[..., None] | None = None

    @property
    def calls(self) -> tuple[FsyncCall, ...]:
        """Every call so far, in order."""
        with self._lock:
            return tuple(self._calls)

    @property
    def on_loop(self) -> tuple[FsyncCall, ...]:
        """The calls that ran on an event loop's thread."""
        return tuple(call for call in self.calls if call.on_loop)

    @property
    def seconds(self) -> float:
        """The time spent in ``fsync`` in total."""
        return sum(call.seconds for call in self.calls)

    def _fsync(self, fd: Any) -> None:
        real = self._real
        if real is None:  # pragma: no cover - only installed while entered
            raise AssertionError("the probe is not active")
        on_loop = _loop_running()
        started = time.perf_counter()
        try:
            real(fd)
        finally:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if self._during is not None:
                self._during()
            with self._lock:
                self._calls.append(FsyncCall(time.perf_counter() - started, on_loop))

    def __enter__(self) -> "FsyncProbe":
        """Replace ``os.fsync`` by the probe."""
        if self._real is not None:
            raise AssertionError("the probe is active already")
        self._real = os.fsync
        os.fsync = self._fsync
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Put the real ``os.fsync`` back."""
        real, self._real = self._real, None
        if real is not None:
            os.fsync = real


def _loop_running() -> bool:
    """Whether the calling thread is running an asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True
