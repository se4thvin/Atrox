"""Retry and timeout rules shared by the HTTP model clients.

A call is retried only while nothing has been yielded: once the model's output
has started to reach the caller, a failure is raised (the output cannot be taken
back, and a second attempt would produce different text). Retryable failures are
``RateLimited`` and ``ProviderUnavailable``; the wait is exponential backoff with
jitter, raised to the server's ``Retry-After`` when it sent one, and is slept on
the injected ``Clock``. An attempt that used up the total time limit
(:class:`TotalTimeoutError`) is never retried: the budget is spent.
"""

from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import Final

from atrox.core.clock import Clock
from atrox.core.errors import ProviderError, ProviderUnavailable, RateLimited
from atrox.providers.base import StreamItem

__all__ = [
    "BACKOFF_BASE_S",
    "BACKOFF_CAP_S",
    "MAX_RETRY_AFTER_S",
    "TotalTimeoutError",
    "backoff_delay",
    "check_deadline",
    "stream_with_retries",
]

BACKOFF_BASE_S: Final[float] = 0.5
"""Backoff before the first retry, before jitter; doubles with every retry."""
BACKOFF_CAP_S: Final[float] = 30.0
"""Largest backoff, before jitter."""
MAX_RETRY_AFTER_S: Final[float] = 120.0
"""Longest wait a server's ``Retry-After`` can impose."""


class TotalTimeoutError(ProviderUnavailable):
    """The whole-call time limit passed; never retried (the budget is spent)."""


def backoff_delay(attempt: int, error: ProviderError, jitter: float) -> float:
    """Seconds to wait before retry number ``attempt`` (0-based).

    Args:
        attempt: How many retries were made before this one.
        error: The failure being retried; a ``RateLimited`` may carry the
            server's ``retry_after``.
        jitter: A number in ``[0, 1)``; the delay is between half the ceiling and
            the ceiling.
    """
    ceiling = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2.0**attempt)
    delay = ceiling * (0.5 + 0.5 * jitter)
    if isinstance(error, RateLimited) and error.retry_after is not None:
        delay = max(delay, min(error.retry_after, MAX_RETRY_AFTER_S))
    return delay


def check_deadline(clock: Clock, deadline: float, total_s: float) -> None:
    """Raise if the whole-call time limit has passed.

    Args:
        clock: The time source.
        deadline: The ``clock.monotonic()`` value at which the attempt is over.
        total_s: The limit, for the message.

    Raises:
        TotalTimeoutError: ``deadline`` has passed.
    """
    if clock.monotonic() > deadline:
        raise TotalTimeoutError(f"model call exceeded the total timeout of {total_s:g} s")


async def stream_with_retries(
    attempt: Callable[[], AsyncGenerator[StreamItem, None]],
    *,
    clock: Clock,
    max_retries: int,
    jitter: Callable[[], float],
) -> AsyncGenerator[StreamItem, None]:
    """Yield the items of one call, making it again after a retryable failure.

    Args:
        attempt: Makes one request and yields its items; called once per try.
        clock: Sleeps the backoff.
        max_retries: Retries allowed after the first try.
        jitter: Returns a number in ``[0, 1)`` for the backoff.

    Raises:
        ProviderError: The failure of the last try, or of a try that had already
            yielded output.
    """
    tries = 0
    sent = False  # whether any try may have reached the server
    while True:
        started = False
        try:
            # aclosing: when the caller closes this generator early, the inner
            # one (which holds the HTTP response) must be closed with it, now.
            async with aclosing(attempt()) as items:
                async for item in items:
                    started = True
                    yield item
            return
        except (RateLimited, ProviderUnavailable) as exc:
            out_of_time = isinstance(exc, TotalTimeoutError)
            if isinstance(exc, ProviderUnavailable):
                # The call cost nothing only if no try ever reached the server.
                sent = sent or exc.sent
                exc.sent = sent
            if started or out_of_time or tries >= max_retries:
                raise
            delay = backoff_delay(tries, exc, jitter())
        tries += 1
        await clock.sleep(delay)
