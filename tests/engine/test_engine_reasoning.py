"""The reasoning budget (#79): a response that thinks for too long is stopped and retried."""

import asyncio
from typing import Any

import pytest
from engine_fixtures import Rig, assert_valid_history, make_rig, wait_until

from atrox.core import EngineConfig, FakeClock, UserMessage
from atrox.engine import NOTE_PREFIX, LoopState
from atrox.engine._async import Alarm
from atrox.engine.guard import RepetitionDetector
from atrox.engine.reasoning import (
    DegenerationDetector,
    ReasoningBudget,
    ReasoningWatch,
    resolve_budget,
    retry_effort,
)
from atrox.events import (
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelResponseComplete,
    WarningEvent,
)
from atrox.providers import (
    CLAUDE,
    GENERIC,
    QWEN3,
    ReasoningDelta,
    TextDelta,
    ThinkingEffort,
)
from atrox.providers.fake import Delay, Hold, RawToolCall, ScriptStep, response

# Ordinary, varied reasoning: about 70 characters (22 estimated tokens) per delta.
_SENTENCES = (
    "The test imports the parser module and checks three cases. ",
    "Case two feeds an empty string; the parser should return None. ",
    "I could also handle trailing whitespace before splitting fields. ",
    "Maybe the tokenizer is where the off-by-one error comes from. ",
    "Reading the fixture first would show how dates are written. ",
    "There may be a config flag that switches the strict mode on. ",
    "Running the suite once tells me which assertion actually fails. ",
)


def thoughts(count: int, *, delay: float = 0.0) -> list[ScriptStep]:
    """``count`` reasoning deltas that never repeat, optionally ``delay`` s apart."""
    steps: list[ScriptStep] = []
    for n in range(count):
        if delay:
            steps.append(Delay(delay))
        sentence = _SENTENCES[n % len(_SENTENCES)].rstrip(". ")
        steps.append(ReasoningDelta(f"{sentence}, in file {n}. "))
    return steps


def budget_warnings(rig: Rig) -> list[dict[str, Any]]:
    return [
        dict(e.details or {}) for e in rig.of(WarningEvent) if e.code == "engine.reasoning_budget"
    ]


def notes(rig: Rig) -> list[str]:
    return [
        m.text
        for m in rig.agent.history
        if isinstance(m, UserMessage) and m.text.startswith(NOTE_PREFIX)
    ]


def budget(tokens: int | None = None, seconds: float | None = None) -> EngineConfig:
    return EngineConfig(
        reasoning_budget_tokens=0 if tokens is None else tokens,
        reasoning_budget_seconds=0 if seconds is None else seconds,
    )


# --- the token budget -----------------------------------------------------------------


async def test_reasoning_over_the_token_budget_is_stopped_and_retried_with_thinking_off() -> None:
    rig = make_rig(
        [[*thoughts(400), TextDelta("never shown")], response("Done.")],
        config=budget(tokens=1_000),
    )

    result = await rig.agent.run_turn("fix the parser")

    assert result.completed
    assert result.text == "Done."
    # Stopped while streaming: far fewer deltas than the model wanted to send.
    assert len(rig.of(ModelReasoningDelta)) < 60
    first, second = rig.of(ModelResponseComplete)
    assert first.finish_reason == "reasoning_budget"
    assert second.finish_reason == "stop"
    (warning,) = budget_warnings(rig)
    assert warning["kind"] == "tokens"
    assert 1_000 < warning["reasoning_tokens"] < 1_200
    assert (warning["effort"], warning["retry_effort"], warning["retries"]) == ("low", "off", 0)
    # The same request again, with thinking off; nothing of the overrun is kept.
    one, two = rig.provider.calls
    assert one.messages == two.messages
    assert (one.settings.thinking, two.settings.thinking) == (
        ThinkingEffort.LOW,
        ThinkingEffort.OFF,
    )
    assert [m.role for m in rig.agent.history] == ["user", "assistant"]
    assert not notes(rig)


async def test_the_rest_of_the_turn_keeps_thinking_off_and_the_next_turn_thinks_again() -> None:
    rig = make_rig(
        [
            thoughts(200),
            response(tool_calls=[RawToolCall("bash", '{"command": "ls"}')]),
            response("Done."),
            response("Next."),
        ],
        config=budget(tokens=1_000),
    )

    first = await rig.agent.run_turn("list")
    second = await rig.agent.run_turn("and now?")

    assert (first.completed, second.completed) == (True, True)
    efforts = [c.settings.thinking for c in rig.provider.calls]
    assert efforts == [
        ThinkingEffort.LOW,
        ThinkingEffort.OFF,
        ThinkingEffort.OFF,
        ThinkingEffort.LOW,
    ]
    assert_valid_history(rig.agent.history)


async def test_reasoning_within_budget_is_left_alone() -> None:
    rig = make_rig([[*thoughts(40), TextDelta("Answer.")]], config=budget(tokens=1_000))

    result = await rig.agent.run_turn("think a little")

    assert (result.completed, result.text, result.steps) == (True, "Answer.", 1)
    assert not budget_warnings(rig)
    # The reasoning is kept in the history as usual.
    assert rig.agent.history[-1].role == "assistant"


async def test_the_qwen3_profile_budget_applies_by_default() -> None:
    rig = make_rig([thoughts(1_000), response("Done.")])  # 61k chars, ~19k tokens

    result = await rig.agent.run_turn("think")

    assert result.completed
    (warning,) = budget_warnings(rig)
    assert warning["kind"] == "tokens"
    assert 8_192 < warning["reasoning_tokens"] < 8_500


async def test_zero_in_the_configuration_switches_the_budget_off() -> None:
    rig = make_rig([[*thoughts(1_000), TextDelta("Answer.")]], config=budget())

    result = await rig.agent.run_turn("think")

    assert (result.completed, result.steps) == (True, 1)
    assert not budget_warnings(rig)


# --- the time budget ------------------------------------------------------------------


async def test_slow_reasoning_is_stopped_after_the_time_budget() -> None:
    clock = FakeClock()
    rig = make_rig(
        [[*thoughts(100, delay=10.0), TextDelta("late")], response("Done.")],
        config=budget(seconds=300),
        clock=clock,
    )

    task = asyncio.create_task(rig.agent.run_turn("think slowly"))
    await wait_until(lambda: clock.pending_sleepers >= 2)
    await clock.run_for(400)
    result = await task

    assert result.completed
    assert result.text == "Done."
    (warning,) = budget_warnings(rig)
    assert warning["kind"] == "seconds"
    # Timed from the first reasoning delta (after the first 10 s delay).
    assert warning["seconds"] == 300.0
    assert rig.of(ModelResponseComplete)[0].finish_reason == "reasoning_budget"
    assert [c.settings.thinking for c in rig.provider.calls] == [
        ThinkingEffort.LOW,
        ThinkingEffort.OFF,
    ]
    assert [m.role for m in rig.agent.history] == ["user", "assistant"]


async def test_a_stream_that_goes_quiet_while_reasoning_is_stopped_too() -> None:
    clock = FakeClock()
    rig = make_rig(
        [[ReasoningDelta("Let me think."), Delay(10_000), TextDelta("late")], response("Done.")],
        config=budget(seconds=120),
        clock=clock,
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: clock.pending_sleepers >= 3)
    await clock.run_for(120)
    result = await task

    assert result.completed
    (warning,) = budget_warnings(rig)
    assert (warning["kind"], warning["seconds"]) == ("seconds", 120.0)


async def test_the_time_budget_ends_once_the_answer_starts() -> None:
    clock = FakeClock()
    rig = make_rig(
        [
            [
                ReasoningDelta("Short thought."),
                Delay(100),
                TextDelta("A long"),
                Delay(1_000),
                TextDelta(" answer."),
            ]
        ],
        config=budget(seconds=300),
        clock=clock,
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: clock.pending_sleepers >= 2)
    await clock.run_for(1_200)
    result = await task

    assert (result.completed, result.text) == (True, "A long answer.")
    assert not budget_warnings(rig)


async def test_an_interrupt_while_reasoning_is_still_an_interrupt() -> None:
    clock = FakeClock()
    release = asyncio.Event()
    rig = make_rig(
        [[ReasoningDelta("Thinking..."), Hold(release)]],
        config=budget(seconds=300),
        clock=clock,
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: clock.pending_sleepers >= 2)  # turn cap + reasoning alarm
    assert rig.agent.interrupt("stop")
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert rig.of(ModelResponseComplete)[0].finish_reason == "cancelled"
    assert not budget_warnings(rig)
    await clock.run_for(600)  # the alarm is gone: nothing fires later
    assert rig.provider.remaining == 0


async def test_cancelling_the_turn_while_reasoning_still_cancels() -> None:
    clock = FakeClock()
    rig = make_rig(
        [[ReasoningDelta("Thinking..."), Delay(10_000)]], config=budget(seconds=300), clock=clock
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: clock.pending_sleepers >= 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not budget_warnings(rig)


# --- when there is nothing lower to retry with ----------------------------------------


async def test_an_overrun_with_thinking_off_already_gets_a_note_and_is_bounded() -> None:
    rig = make_rig(
        [thoughts(200) for _ in range(3)],
        config=EngineConfig(reasoning_budget_tokens=1_000, thinking="off", max_recovery_nudges=2),
    )

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state, result.steps) == ("no_progress", LoopState.FAILED, 3)
    assert all(c.settings.thinking is ThinkingEffort.OFF for c in rig.provider.calls)
    assert len(notes(rig)) == 2
    assert all("spent too long thinking" in note for note in notes(rig))
    assert [w["retry_effort"] for w in budget_warnings(rig)] == [None, None, None]
    nudges = [e for e in rig.of(WarningEvent) if e.code == "engine.recovery_nudge"]
    assert [dict(e.details or {}) for e in nudges] == [
        {"finish_reason": "reasoning_budget", "count": 1},
        {"finish_reason": "reasoning_budget", "count": 2},
    ]


async def test_retries_are_bounded_by_the_configuration() -> None:
    rig = make_rig(
        [thoughts(200), response("Done.")],
        config=EngineConfig(reasoning_budget_tokens=1_000, reasoning_budget_retries=0),
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    # No retry: the overrun is answered with a note, at the normal effort.
    assert [c.settings.thinking for c in rig.provider.calls] == [ThinkingEffort.LOW] * 2
    assert len(notes(rig)) == 1


# --- degenerate reasoning -------------------------------------------------------------

_LOOP = (
    "Wait, let me check the test file again. ",
    "The assertion compares the parsed date with the expected one. ",
    "Hmm, so maybe the timezone is the problem here. ",
    "Actually no, the fixture uses UTC everywhere. ",
)


def going_round(rounds: int) -> list[ScriptStep]:
    """Reasoning that keeps coming back to the same sentences, with small changes."""
    steps: list[ScriptStep] = []
    for n in range(rounds):
        steps.extend(ReasoningDelta(sentence) for sentence in _LOOP)
        steps.append(ReasoningDelta(f"So the value at line {n + 12} is still wrong. "))
    return steps


async def test_reasoning_that_goes_round_in_circles_is_retried_with_thinking_off() -> None:
    rig = make_rig([going_round(60), response("Done.")], config=budget())

    result = await rig.agent.run_turn("fix the date parsing")

    assert result.completed
    (warning,) = budget_warnings(rig)
    assert warning["kind"] == "degenerate"
    assert [c.settings.thinking for c in rig.provider.calls] == [
        ThinkingEffort.LOW,
        ThinkingEffort.OFF,
    ]
    assert not rig.of(LoopGuardTriggered)
    assert not notes(rig)


def test_the_degeneration_detector_fires_on_a_loop_and_not_on_varied_text() -> None:
    looping = DegenerationDetector()
    assert any(
        looping.feed(step.text) for step in going_round(20) if isinstance(step, ReasoningDelta)
    )

    varied = DegenerationDetector()
    texts = [step.text for step in thoughts(500) if isinstance(step, ReasoningDelta)]
    assert not any(varied.feed(text) for text in texts)


def test_the_degeneration_detector_ignores_short_interjections_and_numbered_lists() -> None:
    detector = DegenerationDetector()
    for n in range(200):
        assert not detector.feed("Wait. Hmm. OK. ")
        assert not detector.feed(f"Row {n} holds the value {n * n} for the check.\n")


def test_the_degeneration_detector_splits_sentences_across_deltas() -> None:
    detector = DegenerationDetector(window=6, min_repeats=3, max_distinct=0.5)
    text = "Let me read the file again. Then the test again. " * 3
    assert any(detector.feed(char) for char in text)


def test_the_degeneration_detector_checks_its_arguments() -> None:
    with pytest.raises(ValueError, match="window"):
        DegenerationDetector(window=2, min_repeats=3)
    with pytest.raises(ValueError, match="max_distinct"):
        DegenerationDetector(max_distinct=0)


# --- resolving the budget and the retry effort ----------------------------------------


def test_profiles_carry_the_defaults() -> None:
    assert (QWEN3.reasoning_budget_tokens, QWEN3.reasoning_budget_seconds) == (8_192, 300.0)
    assert QWEN3.reasoning_retry_efforts == (ThinkingEffort.OFF,)
    assert (GENERIC.reasoning_budget_tokens, GENERIC.reasoning_budget_seconds) == (None, None)
    assert CLAUDE.reasoning_budget_tokens is None


def test_resolve_budget_prefers_the_configuration() -> None:
    from_profile = resolve_budget(EngineConfig(), QWEN3)
    assert (from_profile.max_tokens, from_profile.max_seconds) == (8_192, 300.0)
    assert from_profile.default_effort is ThinkingEffort.LOW

    configured = resolve_budget(
        EngineConfig(reasoning_budget_tokens=500, reasoning_budget_seconds=0), QWEN3
    )
    assert (configured.max_tokens, configured.max_seconds) == (500, None)

    no_profile = resolve_budget(EngineConfig(), None)
    assert (no_profile.max_tokens, no_profile.max_seconds) == (None, None)
    assert no_profile.retry_efforts == (ThinkingEffort.LOW, ThinkingEffort.OFF)


def test_retry_effort_steps_down_and_stops() -> None:
    ladder = ReasoningBudget(retry_efforts=(ThinkingEffort.LOW, ThinkingEffort.OFF), max_retries=2)
    assert retry_effort(ladder, ThinkingEffort.HIGH, 0) is ThinkingEffort.LOW
    assert retry_effort(ladder, ThinkingEffort.LOW, 1) is ThinkingEffort.OFF
    assert retry_effort(ladder, ThinkingEffort.OFF, 0) is None
    assert retry_effort(ladder, ThinkingEffort.HIGH, 2) is None
    # The model's default effort: unknown counts as the highest.
    assert retry_effort(ladder, None, 0) is ThinkingEffort.LOW
    qwen = resolve_budget(EngineConfig(), QWEN3)
    assert retry_effort(qwen, None, 0) is ThinkingEffort.OFF
    assert retry_effort(qwen, ThinkingEffort.HIGH, 0) is ThinkingEffort.OFF


def test_the_watch_reports_tokens_then_time() -> None:
    watch = ReasoningWatch(
        ReasoningBudget(max_tokens=100, max_seconds=50),
        RepetitionDetector(),
        DegenerationDetector(),
    )
    assert watch.deadline() is None
    assert watch.feed("a b c d ", now=10.0) is None
    assert watch.deadline() == 60.0
    late = watch.feed("e f g h ", now=61.0)
    assert late is not None
    assert (late.kind, late.seconds) == ("seconds", 51.0)
    watch.answer_started()
    assert watch.deadline() is None
    big = watch.feed("x" * 400, now=62.0)
    assert big is not None
    assert big.kind == "tokens"
    assert big.tokens == watch.tokens > 100


# --- the alarm ------------------------------------------------------------------------


async def test_the_alarm_cancels_its_task_and_absorbs_only_its_own_cancellation() -> None:
    clock = FakeClock()
    alarm = Alarm(clock)

    async def wait() -> str:
        alarm.set(5)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            if alarm.absorb():
                return "alarm"
            raise
        return "never"

    task = asyncio.create_task(wait())
    await wait_until(lambda: clock.pending_sleepers == 1)
    await clock.run_for(5)
    assert await task == "alarm"
    assert alarm.rang

    other = Alarm(clock)

    async def interrupted() -> None:
        other.set(5)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            assert not other.absorb()
            raise

    second = asyncio.create_task(interrupted())
    await wait_until(lambda: clock.pending_sleepers == 1)
    second.cancel()
    with pytest.raises(asyncio.CancelledError):
        await second
    other.clear()
    assert not other.rang


async def test_a_cleared_alarm_never_rings() -> None:
    clock = FakeClock()
    alarm = Alarm(clock)

    async def quick() -> None:
        alarm.set(5)
        alarm.clear()
        await clock.sleep(10)

    task = asyncio.create_task(quick())
    await wait_until(lambda: clock.pending_sleepers >= 1)
    await clock.run_for(10)
    await task
    assert not alarm.rang
