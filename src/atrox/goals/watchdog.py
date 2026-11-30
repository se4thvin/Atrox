"""The model-server watchdog: wait with back-off, and restart the server if allowed.

When the model server (or the sandbox) is not there, nothing is gained by failing:
the work simply waits until it is back. :class:`Watchdog` does the waiting for the
goal supervisor and for front ends (a headless run that is told to wait):

1. wait ``first_wait_s``, then ask the :class:`~atrox.goals.ports.HealthCheck`;
2. while it still reports a problem, wait twice as long as before (at most
   ``max_wait_s``, never past the caller's deadline) and ask again;
3. if a :class:`Restarter` is given and the problem is the **model server's**
   (:func:`is_model_problem`), it is asked to restart the server after
   ``restart_after`` failed checks in a row, at most ``max_restarts`` times per
   outage, and the next check comes ``restart_grace_s`` after it. A restarter may
   decline (another process restarted the server a moment ago); that is not a
   failure.

Every step is told to ``notify`` as a :class:`WatchdogNotice` (the supervisor turns
them into ``warning`` events of the goal's stream, ``atrox -p`` into warnings of the
session), so a person watching sees *why* nothing happens. Everything waits through
the ``wait`` callable the caller passes (the supervisor's stops early on a pause or
cancel request), and time comes from the :class:`~atrox.core.Clock`, so tests drive
days of outage with a ``FakeClock``.

The watchdog never runs anything itself; the restart command is the user's own and
is run by ``atrox.app`` (``atrox.app.watchdogctl``), never by default.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Final, Protocol

from atrox.core import Clock
from atrox.goals.ports import HealthCheck

__all__ = [
    "MODEL_DOWN",
    "NoticeKind",
    "RestartOutcome",
    "RestartResult",
    "Restarter",
    "Watchdog",
    "WatchdogNotice",
    "WatchdogSettings",
    "is_model_problem",
]

MODEL_DOWN: Final[str] = "the model server does not answer"
"""How a :class:`~atrox.goals.ports.HealthCheck` starts a problem of the model server."""


def is_model_problem(problem: str) -> bool:
    """Whether ``problem`` (a health check's answer) is the model server's."""
    return problem.startswith(MODEL_DOWN)


class NoticeKind(Enum):
    """What the watchdog is doing (``WatchdogNotice.kind``)."""

    WAITING = "waiting"
    RESTARTING = "restarting"
    RESTARTED = "restarted"
    RESTART_FAILED = "restart_failed"
    RESTART_SKIPPED = "restart_skipped"
    BACK = "back"
    GAVE_UP = "gave_up"


@dataclass(frozen=True, slots=True)
class WatchdogNotice:
    """One step of the watchdog, for a person to see.

    Attributes:
        kind: What happens.
        message: One line saying it.
        attempt: The health check this is about (1 for the first).
        problem: What is not there (the latest answer).
        wait_s: How long the watchdog waits now (``WAITING``).
    """

    kind: NoticeKind
    message: str
    attempt: int
    problem: str
    wait_s: float = 0.0


@dataclass(frozen=True, slots=True)
class RestartResult:
    """What came of asking for a restart.

    Attributes:
        outcome: The command ran and succeeded, ran and failed, or was declined.
        detail: One line: the exit code and the end of the output, or why not.
    """

    outcome: "RestartOutcome"
    detail: str

    @property
    def ran(self) -> bool:
        """Whether the command ran (``False``: it was declined, see ``detail``)."""
        return self.outcome is not RestartOutcome.DECLINED

    @property
    def ok(self) -> bool:
        """Whether it ran and succeeded (exit code 0)."""
        return self.outcome is RestartOutcome.RESTARTED


class RestartOutcome(Enum):
    """How a restart request ended (``RestartResult.outcome``)."""

    RESTARTED = "restarted"
    FAILED = "failed"
    DECLINED = "declined"
    """Not run: another process restarts the server, or did a moment ago."""


class Restarter(Protocol):
    """Restarts the model server (the user's own command, run by ``atrox.app``)."""

    async def restart(self, problem: str) -> RestartResult:
        """Restart the server; never raises for a failure of the command."""
        ...


@dataclass(frozen=True, slots=True)
class WatchdogSettings:
    """How the watchdog paces itself (``[watchdog]`` in the configuration).

    Attributes:
        first_wait_s: The first wait before checking again (then doubled).
        max_wait_s: The longest wait between two checks.
        restart_after: Failed checks in a row before a restart is asked for.
        max_restarts: Restarts asked for per outage.
        restart_grace_s: The wait after a restart before the next check.
    """

    first_wait_s: float = 30.0
    max_wait_s: float = 600.0
    restart_after: int = 2
    max_restarts: int = 3
    restart_grace_s: float = 30.0


Wait = Callable[[float], Awaitable[bool]]
"""Waits the given seconds; returns ``False`` if the wait was cut short (a request)."""
Notify = Callable[[WatchdogNotice], None]
"""Is told every step."""
Remaining = Callable[[], float]
"""Seconds left until the caller's deadline (``inf`` for none)."""


def _no_notice(notice: WatchdogNotice) -> None:
    del notice


class Watchdog:
    """Waits for the model server and the sandbox to come back; see the module docstring."""

    def __init__(
        self,
        health: HealthCheck | None,
        clock: Clock,
        *,
        restarter: Restarter | None = None,
        settings: WatchdogSettings | None = None,
        notify: Notify = _no_notice,
    ) -> None:
        """Create the watchdog.

        Args:
            health: Asks whether everything is back; ``None`` takes it as back after
                each wait.
            clock: Time and sleep (for the default ``wait``).
            restarter: Restarts the model server; ``None`` only waits.
            settings: Pacing.
            notify: Told every step.
        """
        self._health: Final[HealthCheck | None] = health
        self._clock: Final[Clock] = clock
        self._restarter: Final[Restarter | None] = restarter
        self._settings: Final[WatchdogSettings] = (
            settings if settings is not None else WatchdogSettings()
        )
        self._notify: Final[Notify] = notify

    @property
    def settings(self) -> WatchdogSettings:
        """The pacing."""
        return self._settings

    async def _sleep(self, seconds: float) -> bool:
        await self._clock.sleep(seconds)
        return True

    async def recover(  # noqa: PLR0913 - keyword options of one wait
        self,
        problem: str,
        *,
        model: bool = True,
        remaining: Remaining | None = None,
        wait: Wait | None = None,
        checked: Callable[[str | None], None] | None = None,
        first_wait_s: float | None = None,
    ) -> str | None:
        """Wait until the health check says everything is back.

        Args:
            problem: What was found missing (the first line shown).
            model: Whether the model server is needed (``False``: only the sandbox,
                for a verifier); no restart is asked for then.
            remaining: Seconds left until the caller must stop waiting; ``None``
                waits for ever.
            wait: Waits (default: the clock's sleep); returning ``False`` ends the
                recovery at once.
            checked: Told every health check's answer (``None`` = back), so the
                caller can persist it.
            first_wait_s: The first wait instead of ``settings.first_wait_s``: a caller
                whose work failed again right after the server came back carries its
                back-off on instead of starting over (the terminal UI, per turn; the
                supervisor, for a verifier that keeps failing to run).

        Returns:
            ``None`` once everything answers, else the latest problem (the wait was
            cut short or the deadline came).
        """
        settings = self._settings
        pause = wait if wait is not None else self._sleep
        left = remaining if remaining is not None else _forever
        attempt = 0
        failed_in_row = 0
        restarts = 0
        delay = settings.first_wait_s if first_wait_s is None else first_wait_s
        while True:
            budget = left()
            if budget <= 0:
                self._tell(NoticeKind.GAVE_UP, f"stopped waiting: {problem}", attempt, problem)
                return problem
            wait_s = min(delay, settings.max_wait_s, budget)
            self._tell(
                NoticeKind.WAITING,
                f"{problem}; checking again in {_seconds_text(wait_s)}",
                attempt + 1,
                problem,
                wait_s=wait_s,
            )
            if not await pause(wait_s):
                return problem
            attempt += 1
            answer = await self._health.check(model=model) if self._health is not None else None
            if checked is not None:
                checked(answer)
            if answer is None:
                self._tell(NoticeKind.BACK, f"back after {attempt} check(s)", attempt, problem)
                return None
            problem = answer
            failed_in_row += 1
            delay = min(delay * 2, settings.max_wait_s)
            if (
                model
                and self._restarter is not None
                and is_model_problem(answer)
                and failed_in_row >= settings.restart_after
                and restarts < settings.max_restarts
            ):
                failed_in_row = 0
                if await self._restart(answer, attempt):
                    # Only a command that ran counts: a declined one (another goal
                    # restarted the shared server) must not use up this outage's share.
                    restarts += 1
                    if settings.restart_grace_s > 0:
                        delay = settings.restart_grace_s

    async def _restart(self, problem: str, attempt: int) -> bool:
        """Ask for a restart; return whether the command ran."""
        restarter = self._restarter
        if restarter is None:
            return False
        self._tell(NoticeKind.RESTARTING, "restarting the model server", attempt, problem)
        result = await restarter.restart(problem)
        if not result.ran:
            self._tell(NoticeKind.RESTART_SKIPPED, f"no restart: {result.detail}", attempt, problem)
            return False
        if result.ok:
            self._tell(
                NoticeKind.RESTARTED, f"the restart command ran: {result.detail}", attempt, problem
            )
        else:
            self._tell(
                NoticeKind.RESTART_FAILED,
                f"the restart command failed: {result.detail}",
                attempt,
                problem,
            )
        return True

    def _tell(
        self, kind: NoticeKind, message: str, attempt: int, problem: str, *, wait_s: float = 0.0
    ) -> None:
        self._notify(WatchdogNotice(kind, message, attempt, problem, wait_s))


def _seconds_text(seconds: float) -> str:
    """A wait for a person: whole seconds (``13s``, not ``12.9312s``; #131)."""
    if seconds >= 1:
        return f"{round(seconds)}s"
    return f"{seconds:.1g}s"


def _forever() -> float:
    return float("inf")
