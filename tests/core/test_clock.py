import asyncio
import math
from datetime import UTC, datetime, timedelta, timezone

import pytest

from atrox.core import Clock, FakeClock, SystemClock


async def _yield() -> None:
    for _ in range(3):
        await asyncio.sleep(0)


def test_both_clocks_satisfy_the_protocol() -> None:
    clocks: list[Clock] = [SystemClock(), FakeClock()]
    for clock in clocks:
        assert isinstance(clock, Clock)


async def test_system_clock() -> None:
    clock = SystemClock()
    now = clock.now()
    assert now.tzinfo is UTC
    assert abs(now - datetime.now(UTC)) < timedelta(seconds=5)
    before = clock.monotonic()
    await clock.sleep(0.001)
    await clock.sleep(0)  # zero only yields
    assert clock.monotonic() >= before


def test_fake_clock_starts_where_told_and_only_moves_on_advance() -> None:
    start = datetime(2030, 5, 1, 12, tzinfo=timezone(timedelta(hours=2)))
    clock = FakeClock(start, monotonic_start=100.0)
    assert clock.now() == start
    assert clock.now().tzinfo is UTC
    assert clock.monotonic() == 100.0
    clock.advance(1.5)
    assert clock.now() == start + timedelta(seconds=1.5)
    assert clock.monotonic() == 101.5


def test_fake_clock_default_start_is_fixed() -> None:
    assert FakeClock().now() == FakeClock().now() == datetime(2026, 1, 1, tzinfo=UTC)


def test_fake_clock_rejects_naive_start() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        FakeClock(datetime(2030, 1, 1))


BAD_DURATIONS = [-1.0, -0.001, math.nan, math.inf, -math.inf]


@pytest.mark.parametrize("bad", BAD_DURATIONS)
async def test_fake_clock_rejects_negative_and_non_finite_durations(bad: float) -> None:
    clock = FakeClock()
    with pytest.raises(ValueError, match="advance must"):
        clock.advance(bad)
    with pytest.raises(ValueError, match="advance must"):
        await clock.run_for(bad)
    with pytest.raises(ValueError, match="sleep duration must"):
        await clock.sleep(bad)
    # Nothing was parked or moved, so the clock still works (no hang, no NaN time).
    assert clock.pending_sleepers == 0
    assert clock.monotonic() == 0.0
    await clock.run_for(1)
    assert clock.monotonic() == 1.0


@pytest.mark.parametrize("bad", BAD_DURATIONS)
async def test_system_clock_rejects_negative_and_non_finite_durations(bad: float) -> None:
    with pytest.raises(ValueError, match="sleep duration must"):
        await SystemClock().sleep(bad)


async def test_fractional_sleeps_add_up_exactly() -> None:
    clock = FakeClock()
    wake_times: list[float] = []

    async def three_short_sleeps() -> None:
        for _ in range(3):
            await clock.sleep(0.1)
            wake_times.append(clock.monotonic())

    task = asyncio.create_task(three_short_sleeps())
    await clock.run_for(0.3)
    assert task.done()
    assert clock.pending_sleepers == 0
    assert wake_times == [0.1, 0.2, 0.3]
    assert clock.monotonic() == 0.3
    assert clock.now() == datetime(2026, 1, 1, tzinfo=UTC) + timedelta(milliseconds=300)


async def test_many_small_advances_do_not_drift() -> None:
    clock = FakeClock()
    task = asyncio.create_task(clock.sleep(1))
    await _yield()
    for _ in range(10):
        clock.advance(0.1)
    await _yield()
    assert task.done()
    assert clock.monotonic() == 1.0


async def test_sleepers_wake_only_when_time_reaches_their_deadline() -> None:
    clock = FakeClock()
    woke: list[str] = []

    async def sleeper(name: str, seconds: float) -> None:
        await clock.sleep(seconds)
        woke.append(name)

    tasks = [
        asyncio.create_task(sleeper("late", 10)),
        asyncio.create_task(sleeper("early", 1)),
        asyncio.create_task(sleeper("tie-a", 5)),
        asyncio.create_task(sleeper("tie-b", 5)),
    ]
    await _yield()
    assert clock.pending_sleepers == 4
    assert clock.next_deadline == 1

    clock.advance(0.5)
    await _yield()
    assert woke == []
    assert clock.next_deadline == 0.5

    clock.advance(4.5)
    await _yield()
    assert woke == ["early", "tie-a", "tie-b"]
    assert clock.pending_sleepers == 1

    clock.advance(5)
    await asyncio.gather(*tasks)
    assert woke == ["early", "tie-a", "tie-b", "late"]
    assert clock.pending_sleepers == 0
    assert clock.next_deadline is None


async def test_zero_sleep_returns_without_advancing() -> None:
    clock = FakeClock()
    await clock.sleep(0)
    await clock.sleep(1e-12)  # below one nanosecond
    assert clock.monotonic() == 0.0
    assert clock.pending_sleepers == 0


async def test_cancelled_sleeper_is_forgotten() -> None:
    clock = FakeClock()
    task = asyncio.create_task(clock.sleep(5))
    other = asyncio.create_task(clock.sleep(7))
    await _yield()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clock.pending_sleepers == 1
    assert clock.next_deadline == 7
    clock.advance(10)  # must not fail on the cancelled future
    await other


async def test_cancelled_sleeper_between_live_ones_is_skipped_on_advance() -> None:
    clock = FakeClock()
    first = asyncio.create_task(clock.sleep(1))
    doomed = asyncio.create_task(clock.sleep(2))
    await _yield()
    doomed.cancel()
    await _yield()
    clock.advance(3)
    await first
    assert clock.pending_sleepers == 0


async def test_run_for_lets_a_backoff_loop_run_to_completion() -> None:
    clock = FakeClock()
    wake_times: list[float] = []

    async def backoff() -> None:
        for delay in (1, 2, 4):
            await clock.sleep(delay)
            wake_times.append(clock.monotonic())

    task = asyncio.create_task(backoff())
    await clock.run_for(10)
    assert task.done()
    # Each wake-up saw the exact deadline, not the end of the window.
    assert wake_times == [1, 3, 7]
    assert clock.monotonic() == 10


async def test_run_for_stops_at_the_window_end() -> None:
    clock = FakeClock()
    task = asyncio.create_task(clock.sleep(5))
    await clock.run_for(4)
    assert not task.done()
    assert clock.monotonic() == 4
    await clock.run_for(1)
    assert task.done()


async def test_plain_advance_measures_follow_up_sleeps_from_the_new_time() -> None:
    clock = FakeClock()
    wake_times: list[float] = []

    async def two_sleeps() -> None:
        await clock.sleep(1)
        wake_times.append(clock.monotonic())
        await clock.sleep(1)
        wake_times.append(clock.monotonic())

    task = asyncio.create_task(two_sleeps())
    await _yield()
    clock.advance(10)
    await _yield()
    assert wake_times == [10]
    clock.advance(1)
    await task
    assert wake_times == [10, 11]
