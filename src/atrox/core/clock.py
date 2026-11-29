"""Time and sleep behind one protocol, so time-dependent logic is testable.

Everything that reads the time or sleeps (retries, timeouts, goal sleep/wake) takes a
:class:`Clock` through its constructor. Production code gets a :class:`SystemClock`;
tests get a :class:`FakeClock` and move time by hand::

    clock = FakeClock()
    task = asyncio.create_task(retry_with_backoff(clock))
    await clock.run_for(30)        # wakes every sleeper due in the next 30 seconds
    assert task.done()
"""

import asyncio
import heapq
import time
from datetime import UTC, datetime, timedelta
from typing import Final, Protocol, runtime_checkable

__all__ = ["Clock", "FakeClock", "SystemClock"]

_DEFAULT_START: Final[datetime] = datetime(2026, 1, 1, tzinfo=UTC)
# Event-loop passes run_for() gives woken tasks to run and go back to sleep.
_SETTLE_PASSES: Final[int] = 10


@runtime_checkable
class Clock(Protocol):
    """Source of wall-clock time, monotonic time and sleep."""

    def now(self) -> datetime:
        """Return the current wall-clock time as a timezone-aware UTC datetime."""
        ...

    def monotonic(self) -> float:
        """Return seconds from a clock that never goes backwards (for durations)."""
        ...

    async def sleep(self, seconds: float) -> None:
        """Suspend the calling task for ``seconds`` (zero or less only yields)."""
        ...


class SystemClock:
    """The real clock: ``datetime.now(UTC)``, ``time.monotonic`` and ``asyncio.sleep``."""

    def now(self) -> datetime:
        """Return the current wall-clock time as a timezone-aware UTC datetime."""
        return datetime.now(UTC)

    def monotonic(self) -> float:
        """Return ``time.monotonic()``."""
        return time.monotonic()

    async def sleep(self, seconds: float) -> None:
        """Suspend the calling task for ``seconds`` (zero or less only yields)."""
        await asyncio.sleep(max(seconds, 0.0))


class FakeClock:
    """A clock that only moves when the test moves it.

    ``sleep`` never waits for real time: the sleeping task is parked until
    :meth:`advance` or :meth:`run_for` moves the clock past its deadline. Sleepers wake
    in deadline order, ties in the order they went to sleep.
    """

    def __init__(self, start: datetime = _DEFAULT_START, *, monotonic_start: float = 0.0) -> None:
        """Create a clock stopped at ``start``.

        Args:
            start: Initial wall-clock time. Must be timezone-aware; stored as UTC.
            monotonic_start: Initial value of :meth:`monotonic`.

        Raises:
            ValueError: If ``start`` is a naive datetime.
        """
        if start.tzinfo is None:
            raise ValueError("FakeClock start must be timezone-aware")
        self._start: Final[datetime] = start.astimezone(UTC)
        self._monotonic_start: Final[float] = monotonic_start
        self._elapsed = 0.0
        self._seq = 0
        self._sleepers: list[tuple[float, int, asyncio.Future[None]]] = []

    def now(self) -> datetime:
        """Return the fake wall-clock time (UTC)."""
        return self._start + timedelta(seconds=self._elapsed)

    def monotonic(self) -> float:
        """Return the fake monotonic time in seconds."""
        return self._monotonic_start + self._elapsed

    @property
    def pending_sleepers(self) -> int:
        """Number of tasks currently parked in :meth:`sleep`."""
        return sum(1 for _, _, future in self._sleepers if not future.done())

    @property
    def next_deadline(self) -> float | None:
        """Seconds until the earliest parked sleeper is due, or ``None`` if none."""
        self._drop_cancelled()
        if not self._sleepers:
            return None
        return self._sleepers[0][0] - self._elapsed

    async def sleep(self, seconds: float) -> None:
        """Park the calling task until the clock has advanced by ``seconds``.

        Zero or less yields to the event loop once and returns.
        """
        if seconds <= 0:
            await asyncio.sleep(0)
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._seq += 1
        heapq.heappush(self._sleepers, (self._elapsed + seconds, self._seq, future))
        await future

    def advance(self, seconds: float) -> None:
        """Move time forward and release every sleeper that is now due.

        Released tasks resume the next time the caller yields to the event loop; a
        sleep they start then is measured from the *new* time. Use :meth:`run_for`
        when woken tasks should run (and sleep again) inside the window.

        Args:
            seconds: How far to move the clock. Must not be negative.

        Raises:
            ValueError: If ``seconds`` is negative.
        """
        if seconds < 0:
            raise ValueError("cannot move a clock backwards")
        self._advance_to(self._elapsed + seconds)

    async def run_for(self, seconds: float) -> None:
        """Advance by ``seconds`` one deadline at a time, letting woken tasks run.

        The clock stops at each due deadline, the event loop runs so the woken tasks
        can observe that exact time and start new sleeps, and only then does time
        move on. A retry loop sleeping 1, 2 and 4 seconds completes in one
        ``await clock.run_for(7)``.

        Args:
            seconds: How far to move the clock. Must not be negative.

        Raises:
            ValueError: If ``seconds`` is negative.
        """
        if seconds < 0:
            raise ValueError("cannot move a clock backwards")
        end = self._elapsed + seconds
        await _settle()
        while True:
            self._drop_cancelled()
            if not self._sleepers or self._sleepers[0][0] > end:
                break
            self._advance_to(self._sleepers[0][0])
            await _settle()
        self._advance_to(end)
        await _settle()

    def _advance_to(self, elapsed: float) -> None:
        self._elapsed = elapsed
        while self._sleepers and self._sleepers[0][0] <= self._elapsed:
            _, _, future = heapq.heappop(self._sleepers)
            if not future.done():
                future.set_result(None)

    def _drop_cancelled(self) -> None:
        while self._sleepers and self._sleepers[0][2].done():
            heapq.heappop(self._sleepers)


async def _settle() -> None:
    for _ in range(_SETTLE_PASSES):
        await asyncio.sleep(0)
