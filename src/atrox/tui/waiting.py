"""Waiting for the model server in the terminal UI, like goals and ``atrox -p`` do.

A turn that ends because the model server did not answer (``provider_unavailable``)
is not the end of the work: the UI waits for the server with the model-server
watchdog (``atrox.goals.watchdog``, wired by ``atrox.app.watchdogctl``) and carries
the turn on (``Session.resume_turn``) once it answers. The user's message is already
in the history, which only grows, so nothing is lost or written twice.

While it waits, the status line and one notice in the conversation say so, with a
countdown to the next check (:class:`ServerWait`, the watchdog's ``wait``):

* **Ctrl+R** checks at once (the wait returns early, the watchdog checks);
* **Esc** stops waiting (the turn stays resumable: ``/continue``);
* slash commands that need no model keep working, typed messages are queued.

A person is watching, so the UI paces itself tighter than an unattended goal
(:func:`interactive_settings`): at most :data:`FIRST_WAIT_CAP_S` before the first
check and :data:`MAX_WAIT_CAP_S` between two. The user's restart command
(``[watchdog] restart_command``) runs as it would for a goal, audited.

Nothing here blocks the UI loop: the countdown is an ``asyncio`` wait that wakes once
a second (or at a key), and the health check is the watchdog's own asynchronous one.
"""

import asyncio
import contextlib
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Final

from atrox.app import Session, Wiring
from atrox.app.safetyctl import audit_log
from atrox.app.watchdogctl import InfrastructureCheck, restarter_for, watchdog_settings
from atrox.core import AtroxConfig, Clock, StateMachine, SystemClock
from atrox.engine import TurnLimits, TurnResult
from atrox.goals.watchdog import Notify, Watchdog, WatchdogSettings

__all__ = [
    "FIRST_WAIT_CAP_S",
    "MAX_WAIT_CAP_S",
    "STOPPED_WAITING",
    "UNAVAILABLE",
    "WAIT_MACHINE_NAME",
    "WAIT_TRANSITIONS",
    "ServerWait",
    "TurnOutages",
    "WaitState",
    "WatchdogFactory",
    "interactive_settings",
    "session_watchdog",
    "ui_watchdog",
]

UNAVAILABLE: Final[str] = "provider_unavailable"
"""The turn-end reason after which the UI waits for the server."""

FIRST_WAIT_CAP_S: Final[float] = 5.0
"""The longest wait before the first check in the UI (``first_wait_s`` caps at it)."""

MAX_WAIT_CAP_S: Final[float] = 60.0
"""The longest wait between two checks in the UI (``max_wait_s`` caps at it)."""

WAIT_MACHINE_NAME: Final[str] = "server_wait"

STOPPED_WAITING: Final[str] = "stopped waiting for the model server"
"""How the wait notice ends when the user (or the UI closing) stopped it."""

WatchdogFactory = Callable[[Session, Notify], Watchdog]
"""Builds the watchdog the UI waits with (tests hand in one over a fake health check)."""


def interactive_settings(settings: WatchdogSettings) -> WatchdogSettings:
    """``settings`` paced for a person watching: shorter waits, the rest unchanged."""
    return replace(
        settings,
        first_wait_s=min(settings.first_wait_s, FIRST_WAIT_CAP_S),
        max_wait_s=min(settings.max_wait_s, MAX_WAIT_CAP_S),
    )


def ui_watchdog(
    config: AtroxConfig,
    *,
    env: Mapping[str, str],
    wiring: Wiring | None,
    workspace: Path,
    notify: Notify,
) -> Watchdog:
    """The watchdog over the configured model server (and Docker), paced for the UI."""
    given = wiring.clock if wiring is not None else None
    clock: Clock = given if given is not None else SystemClock()
    return Watchdog(
        InfrastructureCheck(config, env, wiring),
        clock,
        restarter=restarter_for(
            config,
            clock,
            runner=wiring.runner if wiring is not None else None,
            # Every run of the restart command is audited, as from a goal or -p.
            audit=audit_log(config, workspace=workspace, clock=clock),
        ),
        settings=interactive_settings(watchdog_settings(config)),
        notify=notify,
    )


def session_watchdog(session: Session, notify: Notify) -> Watchdog:
    """The watchdog over ``session``'s model server (the default ``WatchdogFactory``)."""
    options = session.options
    return ui_watchdog(
        session.config,
        env=options.env,
        wiring=options.wiring,
        workspace=session.workspace,
        notify=notify,
    )


@dataclass(slots=True)
class TurnOutages:
    """What the waits for the model server of one turn share.

    One back-off: an outage that follows another in the same turn (the server
    answers the health check but refuses the chat request: busy, 429, 5xx, a model
    that is not loaded) starts where the last one left off, twice its last wait,
    instead of at ``first_wait_s`` again. One cap: the waits of a turn add up to at
    most ``cap_s``. One budget: the turn carries on with what is left of its steps,
    tokens and seconds (:meth:`left`), not with fresh ones.

    Attributes:
        limits: The turn's whole budget (``[engine]``).
        cap_s: The longest the turn waits in all (``watchdog.tui_wait_s``).
        waited_s: Seconds waited so far.
        last_wait_s: The latest wait the watchdog announced (``WAITING``).
        next_wait_s: The first wait of the next outage; 0 for the watchdog's own.
        outages: Outages so far.
        steps: Model requests the turn has made.
        tokens: Tokens the turn has used.
        seconds: Seconds the turn has run (waits not counted).
    """

    limits: TurnLimits
    cap_s: float
    waited_s: float = 0.0
    last_wait_s: float = 0.0
    next_wait_s: float = 0.0
    outages: int = 0
    steps: int = 0
    tokens: int = 0
    seconds: float = 0.0

    @classmethod
    def of(cls, config: AtroxConfig) -> "TurnOutages":
        """The shared state of a new turn under ``config``."""
        engine = config.engine
        limits = TurnLimits(engine.max_steps, engine.max_turn_tokens, engine.max_turn_seconds)
        return cls(limits, config.watchdog.tui_wait_s)

    def spent(self, result: TurnResult) -> None:
        """Count what a part of the turn (up to an outage, or to its end) used."""
        self.steps += result.steps
        self.tokens += result.input_tokens + result.output_tokens
        self.seconds += result.seconds

    def left(self) -> TurnLimits:
        """What is left of the turn's budgets, for the part after an outage."""
        limits = self.limits
        return TurnLimits(
            max(0, limits.max_steps - self.steps),
            max(0, limits.max_tokens - self.tokens),
            max(0.0, limits.max_seconds - self.seconds),
        )

    def waited(self, seconds: float, max_wait_s: float) -> None:
        """Count one outage's wait and carry its back-off on to the next."""
        self.waited_s += max(0.0, seconds)
        if self.last_wait_s > 0:
            self.next_wait_s = min(self.last_wait_s * 2, max_wait_s)


class WaitState(Enum):
    """Where one wait for the model server is (``ServerWait.state``)."""

    CHECKING = "checking"
    """No countdown runs: the watchdog checks the server (or is about to)."""
    COUNTING = "counting"
    """Counting down to the next check; Ctrl+R cuts it short."""
    STOPPED = "stopped"
    """The user stopped waiting (final): the watchdog gives up."""


WAIT_TRANSITIONS: Final[Mapping[WaitState, frozenset[WaitState]]] = MappingProxyType(
    {
        WaitState.CHECKING: frozenset({WaitState.COUNTING, WaitState.STOPPED}),
        WaitState.COUNTING: frozenset({WaitState.CHECKING, WaitState.STOPPED}),
        WaitState.STOPPED: frozenset(),
    }
)


class ServerWait:
    """The UI's side of one wait for the model server: a countdown, retry now, stop.

    :meth:`wait` is the watchdog's ``wait``: it returns ``True`` when the time is up
    or :meth:`retry_now` was called (the watchdog then checks), ``False`` once
    :meth:`stop` was called (the watchdog gives up at once). The phases are a
    :class:`~atrox.core.StateMachine` over :class:`WaitState`.

    Attributes:
        problem: What the latest check found missing.
        attempt: The number of the next check (1 for the first).
        outage: Which outage of the turn this is (1 for the first).
    """

    def __init__(
        self,
        on_change: Callable[[], None],
        *,
        tick_s: float = 1.0,
        now: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create the wait.

        Args:
            on_change: Called whenever what is shown changes (once a second).
            tick_s: How often the countdown is drawn again.
            now: Monotonic seconds.
        """
        self._on_change: Final = on_change
        self._tick_s: Final[float] = tick_s
        self._now: Final = now
        self.machine: Final[StateMachine[WaitState]] = StateMachine(
            WaitState.CHECKING, WAIT_TRANSITIONS, name=WAIT_MACHINE_NAME
        )
        # Wakes the countdown at a key; what happened is the machine's state.
        self._wake: Final[asyncio.Event] = asyncio.Event()
        self._until = 0.0
        self.problem: str = ""
        self.attempt: int = 1
        self.outage: int = 1

    @property
    def state(self) -> WaitState:
        """Where the wait is."""
        return self.machine.state

    @property
    def stopped(self) -> bool:
        """Whether :meth:`stop` was called."""
        return self.state is WaitState.STOPPED

    @property
    def checking(self) -> bool:
        """Whether no countdown runs and the watchdog checks."""
        return self.state is WaitState.CHECKING

    @property
    def remaining_s(self) -> int | None:
        """Whole seconds until the next check; ``None`` while none is counted down."""
        if self.state is not WaitState.COUNTING:
            return None
        return max(0, math.ceil(self._until - self._now()))

    def retry_now(self) -> None:
        """Check at once instead of waiting out the countdown."""
        if self.state is WaitState.COUNTING:
            self.machine.transition(WaitState.CHECKING, reason="retry now")
            self._wake.set()

    def stop(self) -> None:
        """Stop waiting: the watchdog gives up and the turn stays where it is."""
        if self.state is not WaitState.STOPPED:
            self.machine.transition(WaitState.STOPPED, reason="stop")
            self._wake.set()

    async def wait(self, seconds: float) -> bool:
        """Count down ``seconds`` (the watchdog's ``wait``); see the class docstring."""
        if self.stopped:
            return False
        self._wake.clear()
        self._until = self._now() + seconds
        self.machine.transition(WaitState.COUNTING, reason="wait")
        try:
            while self.remaining_s is not None:
                left = self._until - self._now()
                if left <= 0:
                    self.machine.transition(WaitState.CHECKING, reason="time is up")
                    break
                self._on_change()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wake.wait(), timeout=min(self._tick_s, left))
        finally:
            if self.state is WaitState.COUNTING:  # cancelled (the UI closes)
                self.machine.transition(WaitState.CHECKING, reason="cancelled")
            self._on_change()
        return not self.stopped
