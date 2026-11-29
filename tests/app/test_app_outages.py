"""The waits of one turn for the model server, shared by the TUI and ``atrox -p``."""

from atrox.app.outages import TurnOutages
from atrox.core import AtroxConfig, FakeClock, SystemClock, TurnId
from atrox.engine import LoopState, TurnLimits, TurnResult
from atrox.goals.watchdog import NoticeKind, Watchdog, WatchdogNotice, WatchdogSettings


def ended(steps: int, tokens: int, seconds: float) -> TurnResult:
    return TurnResult(
        turn_id=TurnId("turn_01JDV5Q8K0000000000000000A"),
        state=LoopState.INTERRUPTED,
        reason="provider_unavailable",
        steps=steps,
        input_tokens=tokens,
        seconds=seconds,
    )


def test_the_budgets_carry_over() -> None:
    config = AtroxConfig.model_validate(
        {"engine": {"max_steps": 5, "max_turn_tokens": 1000, "max_turn_seconds": 60}}
    )
    outages = TurnOutages.of(config, cap_s=10)
    assert outages.cap_s == 10
    outages.spent(ended(2, 300, 20.0))
    outages.spent(ended(1, 100, 5.0))
    assert outages.left() == TurnLimits(2, 600, 35.0)
    outages.spent(ended(9, 9000, 90.0))
    assert outages.left() == TurnLimits(0, 0, 0.0)


def test_the_back_off_carries_on_to_the_next_outage() -> None:
    outages = TurnOutages(TurnLimits(1, 1, 1.0), cap_s=100)
    outages.observe(WatchdogNotice(NoticeKind.WAITING, "", 1, "down", wait_s=4.0))
    outages.observe(WatchdogNotice(NoticeKind.BACK, "", 1, "down"))
    outages.waited(4.0, max_wait_s=6.0)
    assert (outages.waited_s, outages.next_wait_s) == (4.0, 6.0)


async def test_recover_waits_within_the_cap_and_counts_the_outage() -> None:
    clock = SystemClock()
    outages = TurnOutages(TurnLimits(1, 1, 1.0), cap_s=0.0)
    watchdog = Watchdog(None, FakeClock(), settings=WatchdogSettings(first_wait_s=1.0))
    # No time left in the turn's cap: give up at once, the problem stays.
    assert await outages.recover(watchdog, "down", monotonic=clock.monotonic) == "down"
    assert outages.outages == 1
