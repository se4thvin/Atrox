"""What one turn's waits for the model server share, in every front end.

A turn that ends because the model server did not answer (``provider_unavailable``)
can be carried on (``Session.resume_turn``) once the server answers again. The
terminal UI always waits (``[watchdog] tui_wait_s``), a headless run (``atrox -p``)
when ``[watchdog] interactive_wait_s`` is above 0. Both keep one :class:`TurnOutages`
per turn, so they behave the same:

* **one back-off**: an outage that follows another in the same turn (the server
  answers the health check but refuses the chat request: busy, 429, 5xx, a model
  that is not loaded) starts at twice the last wait instead of at ``first_wait_s``
  again, so such a server is not asked every few seconds;
* **one wait cap**: the waits of a turn add up to at most ``cap_s``; the time the
  turn runs between two outages does not count;
* **one budget**: the turn carries on with what is left of its step, token and time
  budgets (:meth:`TurnOutages.left`), not with fresh ones; waiting does not count.

When the cap is reached the turn stays ended as ``provider_unavailable``:
interrupted, and resumable later.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

from atrox.core import AtroxConfig
from atrox.engine import TurnLimits, TurnResult
from atrox.goals.watchdog import NoticeKind, Wait, Watchdog, WatchdogNotice

__all__ = ["UNAVAILABLE", "TurnOutages"]

UNAVAILABLE: Final[str] = "provider_unavailable"
"""The turn-end reason after which a front end waits for the server."""

CAP_SLACK_S: Final[float] = 0.001
"""Less than this left of the cap is none: no wait that short is worth a request.

The waits are measured as differences of a monotonic clock, so a cap used up to
the last wait can come out a rounding error short (about 1e-13 s); without the
slack that sliver would count as time left, the watchdog would "wait" for it, find
the server and carry the turn on past its cap.
"""


@dataclass(slots=True)
class TurnOutages:
    """What the waits for the model server of one turn share (see the module docstring).

    Attributes:
        limits: The turn's whole budget (``[engine]``).
        cap_s: The longest the turn waits in all.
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
    def of(cls, config: AtroxConfig, *, cap_s: float) -> "TurnOutages":
        """The shared state of a new turn under ``config``, waiting at most ``cap_s``."""
        engine = config.engine
        limits = TurnLimits(engine.max_steps, engine.max_turn_tokens, engine.max_turn_seconds)
        return cls(limits, cap_s)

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

    def observe(self, step: WatchdogNotice) -> None:
        """Note a step of the watchdog (pass it on from its ``notify``)."""
        if step.kind is NoticeKind.WAITING:
            self.last_wait_s = step.wait_s

    def waited(self, seconds: float, max_wait_s: float) -> None:
        """Count one outage's wait and carry its back-off on to the next."""
        self.waited_s += max(0.0, seconds)
        if self.last_wait_s > 0:
            self.next_wait_s = min(self.last_wait_s * 2, max_wait_s)

    async def recover(
        self,
        watchdog: Watchdog,
        problem: str,
        *,
        monotonic: Callable[[], float],
        wait: Wait | None = None,
    ) -> str | None:
        """Wait for the server through one outage, within the turn's cap and back-off.

        Args:
            watchdog: The turn's watchdog; its ``notify`` must pass every step on to
                :meth:`observe`, which carries the back-off over.
            problem: What was found missing.
            monotonic: The clock the waits are measured with.
            wait: The watchdog's ``wait`` (default: its clock's sleep).

        Returns:
            ``None`` once the server answers, else the latest problem (the wait was
            cut short, or the turn's waits reached ``cap_s``).
        """
        self.outages += 1
        started = monotonic()
        try:
            return await watchdog.recover(
                problem,
                wait=wait,
                remaining=lambda: self._left_of_cap(monotonic() - started),
                first_wait_s=self.next_wait_s or None,
            )
        finally:
            self.waited(monotonic() - started, watchdog.settings.max_wait_s)

    def _left_of_cap(self, waiting_s: float) -> float:
        """Seconds left of the cap after ``waiting_s`` of this outage (0 below the slack)."""
        left = self.cap_s - self.waited_s - waiting_s
        return left if left >= CAP_SLACK_S else 0.0
