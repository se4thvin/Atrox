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

__all__ = ["ChildInterrupted", "DeadlineExceeded", "run_with_deadline", "settle"]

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


def _retrieve(timer: "asyncio.Future[None]") -> None:
    """Mark a finished timer's outcome as seen, so nothing is logged about it."""
    if not timer.cancelled():
        timer.exception()
