"""The reasoning budget (#79), review follow-ups: charging, discarding, steering, resume.

Also: no identical retry, no retry for Claude, and structured content that repeats
(a grid, a table, code, logs) is not degeneration.
"""

import asyncio
import dataclasses
from pathlib import Path

from engine_fixtures import Rig, assert_valid_history, make_rig, wait_until
from test_engine_reasoning import budget, budget_warnings, going_round, notes, thoughts
from test_engine_sessions import SESSION
from test_engine_sessions import header as session_header

from atrox.app.goalctl import _meter
from atrox.core import EngineConfig, FakeClock, ReasoningPart, SessionId, UserMessage
from atrox.engine import LoopState, SessionStore
from atrox.engine.guard import RepetitionDetector
from atrox.engine.reasoning import (
    DegenerationDetector,
    ReasoningBudget,
    ReasoningWatch,
    resolve_budget,
    retry_effort,
)
from atrox.events import (
    EventBus,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelResponseComplete,
    ModelResponseDiscarded,
)
from atrox.goals import SessionControls
from atrox.providers import (
    CLAUDE,
    CLAUDE_SWITCHABLE,
    GENERIC,
    ReasoningDelta,
    TextDelta,
    ThinkingEffort,
)
from atrox.providers.fake import Delay, Hold, response


def over_budget() -> Rig:
    return make_rig([thoughts(200), response("Done.")], config=budget(tokens=1_000))


# --- charging and announcing a discarded response -------------------------------------


async def test_a_discarded_response_is_charged_and_announced() -> None:
    rig = over_budget()

    result = await rig.agent.run_turn("go")

    stopped, answered = rig.of(ModelResponseComplete)
    usage = stopped.usage
    assert usage.input_tokens is not None
    assert usage.input_tokens > 0
    assert usage.output_tokens is not None
    assert 1_000 < usage.output_tokens < 1_200
    assert usage.reasoning_tokens == usage.output_tokens
    # The turn's total and the events agree.
    assert result.output_tokens >= usage.output_tokens + (answered.usage.output_tokens or 0)
    (discarded,) = rig.of(ModelResponseDiscarded)
    assert (discarded.step, discarded.reason, discarded.kind, discarded.retry_effort) == (
        1,
        "reasoning_budget",
        "tokens",
        "off",
    )
    types = rig.types()
    assert types.index("model.response_discarded") == types.index("model.response_complete") + 1


async def test_the_goal_meter_charges_a_discarded_response() -> None:
    rig = over_budget()
    await rig.agent.run_turn("go")
    responses = rig.of(ModelResponseComplete)

    bus = EventBus(SessionId("ses_meter"), FakeClock())
    controls = SessionControls()
    meter = asyncio.ensure_future(_meter(bus.subscribe(name="goal usage"), controls))
    for event in responses:
        bus.publish(event)
    bus.close()
    await meter

    stopped = responses[0].usage
    charged_for_stop = (stopped.input_tokens or 0) + (stopped.output_tokens or 0)
    assert charged_for_stop > 1_000
    assert controls.charged >= charged_for_stop


async def test_a_text_repetition_is_charged_and_announced_too() -> None:
    spam = [TextDelta("I will now fix the bug. " * 5) for _ in range(40)]
    rig = make_rig([spam, response("Fixed it.")])

    await rig.agent.run_turn("fix")

    stopped = rig.of(ModelResponseComplete)[0]
    assert stopped.finish_reason == "repetition"
    assert stopped.usage.output_tokens is not None
    assert stopped.usage.output_tokens > 0
    (discarded,) = rig.of(ModelResponseDiscarded)
    assert (discarded.reason, discarded.kind, discarded.retry_effort) == ("repetition", None, None)


# --- steering, interrupts and resume around an overrun --------------------------------


async def test_a_message_injected_during_an_overrunning_stream_reaches_the_retry() -> None:
    release = asyncio.Event()
    rig = make_rig(
        [[*thoughts(5), Hold(release), *thoughts(200)], response("Done.")],
        config=budget(tokens=1_000),
    )

    task = asyncio.create_task(rig.agent.run_turn("fix it"))
    await wait_until(lambda: len(rig.of(ModelReasoningDelta)) >= 5)
    rig.agent.inject("Use pytest -x.")
    release.set()
    result = await task

    assert result.completed
    retry = rig.provider.calls[1]
    assert retry.settings.thinking is ThinkingEffort.OFF
    assert any("Use pytest -x." in m.text for m in retry.messages if isinstance(m, UserMessage))
    # Nothing of the stopped response is in the history.
    assert [m.role for m in rig.agent.history] == ["user", "user", "assistant"]
    assert_valid_history(rig.agent.history)


async def test_an_interrupt_in_the_same_tick_as_the_alarm_wins() -> None:
    clock = FakeClock()
    rig = make_rig(
        [[ReasoningDelta("Thinking..."), Delay(10_000)]], config=budget(seconds=120), clock=clock
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: clock.pending_sleepers >= 3)
    assert rig.agent.interrupt("stop")
    clock.advance(120)  # the alarm rings before the task runs again
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert not rig.of(ModelResponseDiscarded)
    assert rig.of(ModelResponseComplete)[0].finish_reason == "cancelled"
    assert rig.provider.remaining == 0


async def test_a_resumed_session_has_no_trace_of_a_discarded_response(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    first = make_rig(
        [thoughts(200), response("Done.")],
        config=budget(tokens=1_000),
        header=session_header(),
        log=store.create(session_header()),
    )
    assert (await first.agent.run_turn("go")).completed
    first.agent.close()

    stored, log = store.resume(SESSION)
    log.close()

    assert [m.role for m in stored.messages] == ["user", "assistant"]
    assert stored.messages[-1].text == "Done."
    parts = [part for m in stored.messages for part in getattr(m, "content", ())]
    assert not any(isinstance(part, ReasoningPart) for part in parts)


# --- no identical retry, no retry for Claude ------------------------------------------


def test_a_retry_that_would_send_the_same_request_is_skipped() -> None:
    claude = resolve_budget(EngineConfig(), CLAUDE)
    assert claude.retry_efforts == ()
    assert retry_effort(claude, ThinkingEffort.MEDIUM, 0) is None
    # A Claude model that cannot switch thinking off sends "low" for OFF.
    lowest = dataclasses.replace(
        CLAUDE, reasoning_retry_efforts=(ThinkingEffort.LOW, ThinkingEffort.OFF)
    )
    assert lowest.wire_thinking(ThinkingEffort.OFF) is ThinkingEffort.LOW
    ladder = resolve_budget(EngineConfig(), lowest)
    assert retry_effort(ladder, ThinkingEffort.HIGH, 0) is ThinkingEffort.LOW
    assert retry_effort(ladder, ThinkingEffort.LOW, 1) is None
    # A profile without thinking controls sends the same request for every effort.
    assert GENERIC.wire_thinking(ThinkingEffort.HIGH) is None
    assert retry_effort(resolve_budget(EngineConfig(), GENERIC), ThinkingEffort.LOW, 0) is None


async def test_degenerate_reasoning_on_a_claude_profile_gets_a_note_not_a_retry() -> None:
    rig = make_rig(
        [going_round(120), response("Done.")], config=budget(), profile=CLAUDE_SWITCHABLE
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    one, two = rig.provider.calls
    assert one.settings.thinking == two.settings.thinking
    (warning,) = budget_warnings(rig)
    assert (warning["kind"], warning["retry_effort"]) == ("degenerate", None)
    assert len(rig.of(LoopGuardTriggered)) == 1
    assert len(notes(rig)) == 1


# --- structured content that repeats is not degeneration ------------------------------


def _grid() -> str:
    return "\n".join(
        "".join(str(min(i, j, 12 - i, 12 - j) % 4) for j in range(13)) for i in range(13)
    )


def _chunks(text: str, size: int = 7) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def test_writing_the_same_grid_out_three_times_is_not_degeneration() -> None:
    reasoning = (
        f"The expected output is:\n{_grid()}\n"
        "Let me trace my candidate program on the first rows.\n"
        f"{_grid()}\n"
        "Now a shorter variant that drops the range variable.\n"
        f"{_grid()}\n"
        "All three agree, so the size is the only thing left to check.\n"
    )
    detector = DegenerationDetector()
    assert not any(detector.feed(chunk) for chunk in _chunks(reasoning))
    watch = ReasoningWatch(ReasoningBudget(), RepetitionDetector(), DegenerationDetector())
    assert all(watch.feed(chunk, now=0.0) is None for chunk in _chunks(reasoning * 4))


def test_repeated_tables_code_and_logs_are_not_degeneration() -> None:
    table = "| file | lines | status |\n|---|---|---|\n| a.py | 12 | ok |\n| b.py | 40 | ok |\n"
    code = "```python\nfor row in rows:\n    print(row)\n    total += row.count('0')\n```\n"
    log = "2026-11-29 12:00:01 ERROR 503 /v1/chat 0.42s\n"
    detector = DegenerationDetector()
    for n in range(30):
        assert not detector.feed(f"Pass {n}: checking the files again.\n")
        assert not detector.feed(table)
        assert not detector.feed(code)
        assert not detector.feed(log)


def test_short_degenerate_reasoning_is_left_to_the_other_limits() -> None:
    watch = ReasoningWatch(ReasoningBudget(), RepetitionDetector(), DegenerationDetector())
    short = [s.text for s in going_round(10) if isinstance(s, ReasoningDelta)]
    # About 700 estimated tokens: it loops, but is too short to stop.
    assert all(watch.feed(text, now=0.0) is None for text in short)
    more = [s.text for s in going_round(60) if isinstance(s, ReasoningDelta)]
    found = [watch.feed(text, now=0.0) for text in more]
    assert any(f is not None and f.kind == "degenerate" for f in found)
