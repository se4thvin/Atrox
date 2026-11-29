"""Cancellation and deadline helpers for the engine.

``docs/ARCHITECTURE.md`` section 4: cancellation is how the engine is interrupted,
every await point must be cancellation-safe, and every external call has a
timeout measured on the injected ``Clock`` (so tests drive time with a
``FakeClock``; ``asyncio.timeout`` would use the event loop's own clock).
"""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from atrox.core import AtroxError, Clock

__all__ = ["Alarm", "ChildInterrupted", "DeadlineExceeded", "run_with_deadline", "settle"]

T = TypeVar("T")


class DeadlineExceeded(AtroxError):  # noqa: N818 - reads as a condition
    """The awaited work did not finish in time and was cancelled."""


class ChildInterrupted(AtroxError):  # noqa: N818 - reads as a condition
    """The awaited work was cancelled by someone other than its awaiter."""


async def settle(task: "asyncio.Future[Any]") -> bool:
    """Wait until ``task`` (already told to cancel) has really finished.

    A task does not stop at ``cancel()``; it stops when its clean-up has run.
    Waiting for that keeps the caller's own clean-up from racing with it. The
    task's result or exception is retrieved and dropped.

    Returns:
        Whether the *caller* was cancelled while waiting. The wait is not cut
        short by that; the caller should re-raise ``CancelledError`` afterwards.
    """
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if not task.cancelled():
        task.exception()  # mark as retrieved
    return cancelled


async def run_with_deadline(
    clock: Clock,
    work: Coroutine[Any, Any, T],
    seconds: float,
    *,
    started: Callable[["asyncio.Task[T]"], None] | None = None,
) -> T:
    """Run ``work`` as a task and return its result, giving up after ``seconds``.

    Args:
        clock: Measures the deadline.
        work: The coroutine to run.
        seconds: Time allowed; zero or less gives up at once.
        started: Called with the task before waiting, for a caller that wants to
            be able to cancel it from elsewhere (an interrupt).

    Returns:
        What ``work`` returned.

    Raises:
        DeadlineExceeded: Time ran out. The task was cancelled and has finished.
        ChildInterrupted: The task was cancelled from elsewhere (through the
            handle given to ``started``) and has finished.
        asyncio.CancelledError: The caller was cancelled. The task was cancelled
            too and has finished.
        Exception: Whatever ``work`` raised.
    """
    task: asyncio.Task[T] = asyncio.ensure_future(work)
    if started is not None:
        started(task)
    timer = asyncio.ensure_future(clock.sleep(max(seconds, 0.0)))
    try:
        await asyncio.wait({task, timer}, return_when=asyncio.FIRST_COMPLETED)
    except asyncio.CancelledError:
        task.cancel()
        await settle(task)
        raise
    finally:
        # No await here: the caller may be cancelled at any await point, and a
        # cancellation that lands during clean-up must not be lost. The timer
        # finishes on its own in the next loop iteration.
        timer.cancel()
        timer.add_done_callback(_retrieve)
    if not task.done():
        task.cancel()
        if await settle(task):
            raise asyncio.CancelledError
        if task.cancelled():
            raise DeadlineExceeded(f"no result within {seconds:g} s")
    if task.cancelled():
        raise ChildInterrupted("the work was cancelled")
    return task.result()


class Alarm:
    """Cancels the task that set it when time runs out (``asyncio.timeout`` on a Clock).

    The engine uses it to stop a model response that reasons for too long while
    the stream is being read in the current task: :meth:`set` arms it, a
    ``CancelledError`` arrives at the task's next await point once the time has
    passed, and the ``except`` block asks :meth:`absorb` whether that was the
    alarm alone. If someone else cancelled the task as well (an interrupt), the
    cancellation is not absorbed and must go on.

    Set and clear it inside the ``try`` whose ``except`` absorbs it, with no
    await in between, so that the cancellation can only land in that block.

    Args:
        clock: Measures the time.
    """

    def __init__(self, clock: Clock) -> None:
        """Create an alarm that is not set."""
        self._clock = clock
        self._timer: asyncio.Task[None] | None = None
        self._owner: asyncio.Task[Any] | None = None

    def set(self, seconds: float) -> None:
        """Arm the alarm for the current task, ``seconds`` from now (replaces any earlier one).

        Raises:
            RuntimeError: Called outside a task.
        """
        owner = asyncio.current_task()
        if owner is None:
            raise RuntimeError("Alarm.set must be called from a task")
        self.clear()
        self._owner = owner
        self._timer = asyncio.ensure_future(self._ring(owner, max(seconds, 0.0)))

    def clear(self) -> None:
        """Disarm the alarm if it has not rung yet; a rung alarm stays rung."""
        timer = self._timer
        if timer is not None and not timer.done():
            timer.cancel()
            timer.add_done_callback(_retrieve)
            self._timer = None

    @property
    def rang(self) -> bool:
        """Whether the alarm went off and cancelled its task."""
        timer = self._timer
        return timer is not None and timer.done() and not timer.cancelled()

    def absorb(self) -> bool:
        """In the task's ``except CancelledError``: whether the alarm was the only cause.

        If it was, the cancellation is withdrawn (``Task.uncancel``) and the task
        may carry on; otherwise the caller must re-raise.
        """
        owner = self._owner
        if not self.rang or owner is None:
            return False
        return owner.uncancel() == 0

    async def _ring(self, owner: "asyncio.Task[Any]", seconds: float) -> None:
        await self._clock.sleep(seconds)
        owner.cancel()


def _retrieve(timer: "asyncio.Future[None]") -> None:
    """Mark a finished timer's outcome as seen, so nothing is logged about it."""
    if not timer.cancelled():
        timer.exception()
