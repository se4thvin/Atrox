"""Wake conditions of a sleeping or waiting goal: the protocol issue #30 builds on.

A goal in ``SLEEPING`` or ``WAITING_ON_JOB`` holds a :class:`~atrox.goals.record.
WakeRecord` (persisted, so a restart keeps sleeping). The supervisor asks its
:class:`WakeSource` for the condition of that record and awaits it; no tokens are
spent while it waits. When the condition returns, the goal goes back to
``WORKING`` with the returned text as the reason (and in the next prompt).

This module ships the timer and a stub for jobs: :class:`ClockWakes` wakes a timer
at its time through the :class:`~atrox.core.Clock` (testable with ``FakeClock``),
and wakes a job wait at once, because watching background jobs is issue #30. That
issue replaces the source (and adds the ``sleep`` and ``wait_for_job`` tools that
put a :class:`WakeRecord` into the session's report); the supervisor stays as it is.
"""

from datetime import datetime
from typing import Final, Protocol

from atrox.core import Clock
from atrox.goals.record import WakeRecord

__all__ = ["JOB_WAKE", "TIMER_WAKE", "ClockWakes", "WakeCondition", "WakeSource"]

TIMER_WAKE: Final[str] = "timer"
JOB_WAKE: Final[str] = "job"


class WakeCondition(Protocol):
    """Something a sleeping goal waits for."""

    async def wait(self) -> str:
        """Return when it is time to wake, with a line saying why.

        Must be cancellation-safe: a pause or cancel of the goal cancels it.
        """
        ...


class WakeSource(Protocol):
    """Turns a persisted wake record into a condition to await."""

    def condition(self, wake: WakeRecord) -> WakeCondition:
        """Return the condition for ``wake``."""
        ...


class _Timer:
    def __init__(self, clock: Clock, at: datetime | None, reason: str) -> None:
        self._clock: Final[Clock] = clock
        self._at: Final[datetime | None] = at
        self._reason: Final[str] = reason

    async def wait(self) -> str:
        if self._at is not None:
            remaining = (self._at - self._clock.now()).total_seconds()
            if remaining > 0:
                await self._clock.sleep(remaining)
        return f"woke up after sleeping ({self._reason})" if self._reason else "woke up"


class _Immediately:
    def __init__(self, text: str) -> None:
        self._text: Final[str] = text

    async def wait(self) -> str:
        return self._text


class ClockWakes:
    """Timers through the clock; job waits end at once (job watching is issue #30)."""

    def __init__(self, clock: Clock) -> None:
        """Create the source."""
        self._clock: Final[Clock] = clock

    def condition(self, wake: WakeRecord) -> WakeCondition:
        """Return the condition for ``wake``."""
        if wake.kind == TIMER_WAKE:
            at = datetime.fromisoformat(wake.at.replace("Z", "+00:00")) if wake.at else None
            return _Timer(self._clock, at, wake.reason)
        return _Immediately(
            f"job {wake.job_id or '?'}: watching background jobs is not available yet; "
            "check on it yourself"
        )
