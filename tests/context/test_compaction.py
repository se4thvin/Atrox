"""Tier 2: the compaction state machine and the context manager."""

import asyncio
import itertools

import pytest
from context_fixtures import (
    SUMMARY_TEXT,
    SYSTEM,
    TOOLS,
    Bench,
    assert_valid,
    assistant,
    count,
    make_bench,
    result,
    session,
    step,
    tool_call,
    user,
)

from atrox.context import (
    COMPACTION_GATE_TRANSITIONS,
    COMPACTION_STOPPED,
    COMPACTION_TRANSITIONS,
    CompactionGate,
    CompactionSettings,
    CompactionState,
    PreCompactionInfo,
    is_stub,
    new_compaction_gate,
    new_compaction_machine,
    split_handoff,
)
from atrox.core import (
    AssistantMessage,
    CompactionError,
    ContextConfig,
    ContextLengthExceeded,
    Message,
    ProviderUnavailable,
    ToolMessage,
    UserMessage,
)
from atrox.core.testing import assert_transition_table
from atrox.events import CompactionProgress, ErrorEvent, StateChanged, WarningEvent
from atrox.providers import TextDelta, ThinkingEffort
from atrox.providers.fake import Delay, Fail, RawToolCall, response

BUDGET = 6_000
GOOD = response(SUMMARY_TEXT)
BAD = response("I will carry on with the grammar now.")


def states(bench: Bench) -> list[tuple[str, str]]:
    return [(e.old, e.new) for e in bench.of(StateChanged) if e.machine == "compaction"]


def opening_text(messages: tuple[Message, ...]) -> str:
    first = messages[0]
    assert isinstance(first, UserMessage)
    return first.text


# --- the state machine --------------------------------------------------------------


def test_the_compaction_machine_implements_its_table() -> None:
    assert_transition_table(new_compaction_machine, COMPACTION_TRANSITIONS)


def test_the_machine_starts_idle_and_rests_in_done_or_failed() -> None:
    machine = new_compaction_machine()

    assert machine.state is CompactionState.IDLE
    assert machine.name == "compaction"
    for resting in (CompactionState.DONE, CompactionState.FAILED):
        assert COMPACTION_TRANSITIONS[resting] == frozenset({CompactionState.SUMMARISING})


# --- when ----------------------------------------------------------------------------


def test_compaction_is_due_at_the_threshold() -> None:
    bench = make_bench()

    assert not bench.manager.compaction_due(7_999, 10_000)
    assert bench.manager.compaction_due(8_000, 10_000)
    assert not bench.manager.compaction_due(8_000, 0)


def test_server_reported_usage_moves_the_compaction_threshold() -> None:
    bench = make_bench()
    assert not bench.manager.compaction_due(6_000, 10_000)

    # The server counts a third more than the harness estimates.
    bench.report(estimated=9_000, reported=12_000)

    assert bench.manager.compaction_due(6_000, 10_000)
    assert bench.manager.used_tokens(6_000) == 8_000


# --- the first compaction -----------------------------------------------------------


async def test_the_summary_is_asked_for_by_appending_to_the_history() -> None:
    bench = make_bench([GOOD])
    history = session(12)

    outcome = await bench.manager.compact(bench.job(history, budget=BUDGET))

    (request,) = bench.provider.calls
    # Same system message, same tools, same history: only the last message is new.
    assert request.messages[0] is SYSTEM
    assert request.tools == TOOLS
    assert request.messages[1:-1] == tuple(history)
    instruction = request.messages[-1]
    assert isinstance(instruction, UserMessage)
    assert instruction.text.startswith("[system note] The context window is almost full")
    assert "Write a handoff summary" in instruction.text
    # Thinking off, and an output limit a little above the summary cap.
    assert request.settings.thinking is ThinkingEffort.OFF
    assert request.settings.max_output_tokens == 1_500 * 5 // 4
    assert request.settings.tool_choice is None

    text = opening_text(outcome.messages)
    task, handoff = split_handoff(text)
    assert task == "Fix the parser tests."
    assert handoff is not None
    assert handoff.number == outcome.compaction_number == 1
    assert handoff.summary == outcome.summary
    assert outcome.summary.startswith("## Goal\nMake the test suite")
    assert outcome.summary_tokens > 0
    assert_valid(outcome.messages)
    assert isinstance(outcome.messages[1], AssistantMessage)
    assert outcome.messages[1:] == tuple(history[-len(outcome.messages) + 1 :])
    assert outcome.tokens_before == count(history)
    assert outcome.tokens_after == count(outcome.messages) < outcome.tokens_before
    assert outcome.removed_messages == len(history) - len(outcome.messages)
    # The kept turns fill the history up to the rebuild target, beyond the (scaled)
    # minimum of recent turns, and the whole stays under the compaction target.
    budget = bench.manager.budget(BUDGET)
    assert count(outcome.messages[1:]) > budget.keep_recent_tokens
    assert outcome.tokens_after <= budget.rebuild_target == BUDGET * 42 // 100
    assert outcome.tokens_after <= budget.compact_target == BUDGET // 2


async def test_the_states_are_walked_and_published() -> None:
    bench = make_bench([GOOD])

    await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    assert states(bench) == [
        ("idle", "summarising"),
        ("summarising", "rebuilding"),
        ("rebuilding", "done"),
    ]
    assert bench.manager.state is CompactionState.DONE
    assert bench.of(StateChanged)[0].reason == "threshold"


async def test_after_a_user_message_the_request_joins_that_message() -> None:
    bench = make_bench([GOOD])
    history = [*session(12), assistant("Done with the lexer."), user("Now do the grammar.")]

    outcome = await bench.manager.compact(bench.job(history, budget=BUDGET))

    (request,) = bench.provider.calls
    # No two user messages in a row, and the user's text is still the start of the last one.
    assert len(request.messages) == len(history) + 1
    last = request.messages[-1]
    assert isinstance(last, UserMessage)
    assert last.text.startswith("Now do the grammar.\n\n[system note] The context window")
    assert request.messages[1:-1] == tuple(history[:-1])
    # The user's message itself is kept as it was.
    assert outcome.messages[-1] == user("Now do the grammar.")


async def test_harness_facts_are_written_into_the_handoff() -> None:
    bench = make_bench([GOOD])
    history = [
        user("Build it."),
        assistant("", tool_call("w", "write", path="src/app.py", content="x")),
        result("w", "ok"),
        assistant("", tool_call("i", "bash", command="pip install -q flask")),
        result("i", "[no output]"),
        *session(12)[1:],
    ]
    bench.tool_done("i", "[no output]", path="/workspace/.agent/logs/out/i.log")

    outcome = await bench.manager.compact(bench.job(history, budget=BUDGET))

    assert outcome.facts.files_changed == ("src/app.py",)
    assert outcome.facts.packages == ("pip: flask",)
    assert outcome.facts.outputs == (
        "/workspace/.agent/logs/out/i.log (bash pip install -q flask)",
    )
    text = opening_text(outcome.messages)
    assert (
        "<harness_facts>\nFiles changed (written or edited), most recent last:\n- src/app.py"
        in text
    )
    assert "- pip: flask" in text


# --- the second compaction ----------------------------------------------------------


async def test_an_existing_summary_is_updated_not_rewritten() -> None:
    updated = SUMMARY_TEXT.replace("still has 2 failures", "passes now")
    bench = make_bench([GOOD, response(updated)])
    first_history = [
        user("Fix the parser tests."),
        assistant(
            "", tool_call("w", "edit", path="src/parser/lexer.py", old_text="a", new_text="b")
        ),
        result("w", "edited"),
        user("Keep the public API."),
        *session(12)[1:],
    ]
    first = await bench.manager.compact(bench.job(first_history, budget=BUDGET))
    grown = [*first.messages]
    for number in range(20, 32):
        grown += step(number)
    grown += [
        assistant("", tool_call("g", "write", path="src/parser/grammar.py", content="x")),
        result("g", "ok"),
    ]

    second = await bench.manager.compact(bench.job(grown, budget=BUDGET))

    ask_first, ask_second = (call.messages[-1] for call in bench.provider.calls)
    assert isinstance(ask_first, UserMessage)
    assert isinstance(ask_second, UserMessage)
    assert "Write a handoff summary" in ask_first.text
    assert "Update that summary" in ask_second.text
    assert "Write a handoff summary" not in ask_second.text
    # The model sees the earlier summary in the first message of the request.
    assert "<summary>\n## Goal" in opening_text(bench.provider.calls[1].messages[1:])

    task, handoff = split_handoff(opening_text(second.messages))
    assert task == "Fix the parser tests."
    assert handoff is not None
    assert (handoff.number, second.compaction_number) == (2, 2)
    assert "passes now" in handoff.summary
    assert "still has 2 failures" not in opening_text(second.messages)
    assert handoff.user_messages == ("Keep the public API.",)
    # Facts of calls that the first compaction removed are still there.
    assert second.facts.files_changed == ("src/parser/lexer.py", "src/parser/grammar.py")
    assert opening_text(second.messages).count("<handoff ") == 1
    assert_valid(second.messages)
    assert states(bench)[3:] == [
        ("done", "summarising"),
        ("summarising", "rebuilding"),
        ("rebuilding", "done"),
    ]


# --- failures -----------------------------------------------------------------------


async def test_an_invalid_summary_fails_and_leaves_the_machine_in_failed() -> None:
    bench = make_bench([BAD])
    history = session(12)

    with pytest.raises(CompactionError, match="missing the sections Goal"):
        await bench.manager.compact(bench.job(history, budget=BUDGET))

    assert bench.manager.state is CompactionState.FAILED
    assert states(bench) == [("idle", "summarising"), ("summarising", "failed")]
    assert bench.manager.consecutive_failures == 1
    assert not bench.manager.stopped
    assert bench.of(ErrorEvent) == []


async def test_a_tool_call_instead_of_a_summary_fails() -> None:
    bench = make_bench(
        [response(tool_calls=[RawToolCall("bash", '{"command": "ls"}')]), response("")]
    )

    with pytest.raises(CompactionError, match="called a tool instead"):
        await bench.manager.compact(bench.job(session(12), budget=BUDGET))
    with pytest.raises(CompactionError, match="wrote no summary"):
        await bench.manager.compact(bench.job(session(12), budget=BUDGET))


async def test_two_failures_in_a_row_stop_compaction_with_a_clear_event() -> None:
    bench = make_bench([BAD, BAD, GOOD])
    history = session(12)
    tokens = count(history)
    assert bench.manager.compaction_due(tokens, BUDGET)

    for _ in range(2):
        with pytest.raises(CompactionError):
            await bench.manager.compact(bench.job(history, budget=BUDGET))

    (stopped,) = bench.of(ErrorEvent)
    assert stopped.code == COMPACTION_STOPPED
    assert "failed 2 times in a row" in stopped.message
    assert stopped.details == {"consecutive_failures": 2}
    assert not stopped.fatal
    assert bench.manager.stopped
    # No more compaction on the threshold ...
    assert not bench.manager.compaction_due(tokens, BUDGET)
    assert not bench.manager.compaction_due(tokens * 10, BUDGET)
    # ... but a full context is still worth one more try, and success resets the count.
    outcome = await bench.manager.compact(
        bench.job(history, budget=BUDGET, trigger="context_exceeded")
    )
    assert outcome.tokens_after < outcome.tokens_before
    assert (bench.manager.consecutive_failures, bench.manager.stopped) == (0, False)
    assert bench.manager.compaction_due(tokens, BUDGET)
    assert len(bench.of(ErrorEvent)) == 1


async def test_a_success_between_failures_resets_the_count() -> None:
    bench = make_bench([BAD, GOOD, BAD])
    history = session(12)

    with pytest.raises(CompactionError):
        await bench.manager.compact(bench.job(history, budget=BUDGET))
    await bench.manager.compact(bench.job(history, budget=BUDGET))
    with pytest.raises(CompactionError):
        await bench.manager.compact(bench.job(history, budget=BUDGET))

    assert bench.manager.consecutive_failures == 1
    assert bench.of(ErrorEvent) == []


async def test_a_provider_failure_is_passed_on_and_counted() -> None:
    bench = make_bench([[Fail(ProviderUnavailable("server down"))]])

    with pytest.raises(ProviderUnavailable, match="server down"):
        await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    assert bench.manager.state is CompactionState.FAILED
    assert bench.manager.consecutive_failures == 1


async def test_a_cancelled_compaction_fails_without_counting() -> None:
    bench = make_bench([[Delay(30), *GOOD]])

    task = asyncio.ensure_future(bench.manager.compact(bench.job(session(12), budget=BUDGET)))
    for _ in range(5):
        await asyncio.sleep(0)
    assert bench.manager.state is CompactionState.SUMMARISING
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert states(bench)[-1] == ("summarising", "failed")
    assert bench.manager.consecutive_failures == 0
    assert bench.of(StateChanged)[-1].reason == "cancelled"


async def test_a_history_without_a_model_turn_is_refused_before_asking_the_model() -> None:
    bench = make_bench([])

    with pytest.raises(CompactionError, match="nothing to compact"):
        await bench.manager.compact(bench.job([user("a task " * 3_000)], budget=BUDGET))

    assert bench.provider.calls == []


async def test_a_short_history_is_refused_before_asking_the_model() -> None:
    # Issue #118: a /compact after three short turns spent 31 s on a summary that made
    # the history longer. What would be removed is smaller than a summary would be.
    bench = make_bench([GOOD])
    history = [user("Fix it."), *step(1, output="ok"), *step(2, output="ok")]

    why = bench.manager.precheck(history, BUDGET)
    assert why is not None
    assert why.startswith("there is nothing to compact yet: the history is about ")
    with pytest.raises(CompactionError, match="nothing to compact yet"):
        await bench.manager.compact(bench.job(history, budget=BUDGET, trigger="manual"))

    assert bench.provider.calls == []
    assert states(bench)[-1] == ("summarising", "failed")


async def test_a_summary_longer_than_expected_still_fails_at_the_rebuild() -> None:
    decisions = "".join(
        f"- decision {n}: keep the parser as it is, for the reason numbered {n}.\n"
        for n in range(60)
    )
    long_summary = SUMMARY_TEXT.replace("## Decisions\n", "## Decisions\n" + decisions)
    bench = make_bench([response(long_summary)])
    history = session(12, output_lines=10)
    assert bench.manager.precheck(history, BUDGET) is None

    with pytest.raises(CompactionError, match="would not make the history smaller"):
        await bench.manager.compact(bench.job(history, budget=BUDGET))

    assert states(bench)[-1] == ("rebuilding", "failed")


async def test_a_history_of_one_model_turn_is_refused_before_asking_the_model() -> None:
    bench = make_bench([])

    with pytest.raises(CompactionError, match="only the latest model turn"):
        await bench.manager.compact(bench.job(session(1), budget=BUDGET))

    assert bench.provider.calls == []


async def test_a_history_that_stays_over_the_threshold_fails_with_the_sizes() -> None:
    bench = make_bench([])
    # The task alone is larger than what a compacted history may be.
    history = session(12, task="Fix it. " + "context " * 5_000)

    with pytest.raises(CompactionError, match=r"is about \d+ tokens, over the target of 3000"):
        await bench.manager.compact(bench.job(history, budget=BUDGET))

    # Known before the model is asked: no summary is generated for nothing.
    assert bench.provider.calls == []


async def test_a_too_large_last_turn_is_handled_by_keeping_less() -> None:
    bench = make_bench([GOOD])
    # Later user messages fill their budget; the second try halves it.
    history: list[Message] = [user("Fix the parser tests.")]
    for number in range(1, 13):
        history += [user(f"note {number}: " + "detail " * 40), *step(number)]
    budget = 5_000

    outcome = await bench.manager.compact(bench.job(history, budget=budget))

    assert outcome.tokens_after <= bench.manager.budget(budget).compact_target
    assert_valid(outcome.messages)


# --- context length exceeded --------------------------------------------------------


async def test_after_an_overflow_the_model_is_shown_a_reduced_history() -> None:
    bench = make_bench([GOOD])
    history = session(40, output_lines=60)

    outcome = await bench.manager.compact(
        bench.job(history, budget=BUDGET, trigger="context_exceeded")
    )

    (request,) = bench.provider.calls
    shown = request.messages[1:-1]
    # Old tool results are masked and the oldest turns are left out; the task stays.
    assert shown[0] == history[0]
    assert len(shown) < len(history)
    assert_valid(shown)
    shown_results = [m for m in shown if isinstance(m, ToolMessage)]
    recent = {m.tool_call_id for m in history[-12:] if isinstance(m, ToolMessage)}
    assert shown_results
    assert all(is_stub(m.text) != (m.tool_call_id in recent) for m in shown_results)
    assert count(shown) <= BUDGET // 2
    # The new history is built from the real one: the kept turns are unmasked.
    assert outcome.messages[1:] == tuple(history[-len(outcome.messages) + 1 :])
    assert bench.of(StateChanged)[0].reason == "context_exceeded"
    assert outcome.tokens_after <= BUDGET


async def test_a_refused_summary_request_is_retried_with_a_reduced_history() -> None:
    bench = make_bench([[Fail(ContextLengthExceeded("too long", status_code=400))], GOOD])
    history = session(40, output_lines=60)

    outcome = await bench.manager.compact(bench.job(history, budget=20_000))

    whole, reduced = bench.provider.calls
    assert whole.messages[1:-1] == tuple(history)
    assert sum(is_stub(m.text) for m in reduced.messages if isinstance(m, ToolMessage)) == 34
    assert count(reduced.messages[1:-1]) <= 10_000 < count(whole.messages[1:-1])
    assert outcome.compaction_number == 1
    assert bench.manager.consecutive_failures == 0


async def test_an_overflow_that_masking_alone_cures_keeps_every_turn() -> None:
    bench = make_bench([GOOD])
    history = session(12, output_lines=60)

    await bench.manager.compact(bench.job(history, budget=20_000, trigger="context_exceeded"))

    shown = bench.provider.calls[0].messages[1:-1]
    assert len(shown) == len(history)
    assert sum(is_stub(m.text) for m in shown if isinstance(m, ToolMessage)) == 6


async def test_an_overflow_that_cannot_be_cured_is_a_failure() -> None:
    refused = [Fail(ContextLengthExceeded("too long", status_code=400))]
    bench = make_bench([refused, refused, refused])
    history = session(12)

    with pytest.raises(CompactionError, match="does not fit the context window even with"):
        await bench.manager.compact(bench.job(history, budget=BUDGET))
    assert len(bench.provider.calls) == 2  # the whole history, then the reduced one
    with pytest.raises(CompactionError, match="too long"):
        await bench.manager.compact(bench.job(history, budget=BUDGET, trigger="context_exceeded"))
    assert len(bench.provider.calls) == 3
    assert bench.manager.stopped


# --- the pre-compaction hook --------------------------------------------------------


class RecordingHook:
    def __init__(
        self, bench_calls: list[int] | None = None, error: Exception | None = None
    ) -> None:
        self.infos: list[PreCompactionInfo] = []
        self.provider_calls_seen: list[int] = []
        self.error = error
        self.bench: Bench | None = None

    async def before_compaction(self, info: PreCompactionInfo) -> None:
        self.infos.append(info)
        if self.bench is not None:
            self.provider_calls_seen.append(len(self.bench.provider.calls))
        if self.error is not None:
            raise self.error


async def test_the_hook_runs_before_the_model_is_asked() -> None:
    hook = RecordingHook()
    bench = make_bench([GOOD, GOOD], hook=hook)
    hook.bench = bench
    history = session(12)

    first = await bench.manager.compact(bench.job(history, budget=BUDGET))
    await bench.manager.compact(bench.job([*first.messages, *session(12)[1:]], budget=BUDGET))

    assert hook.provider_calls_seen == [0, 1]
    info = hook.infos[0]
    assert info.trigger == "threshold"
    assert info.history == tuple(history)
    assert info.history_tokens == count(history)
    assert [i.compaction_number for i in hook.infos] == [1, 2]


async def test_a_failing_hook_is_reported_and_compaction_goes_on() -> None:
    hook = RecordingHook(error=RuntimeError("progress.md is locked"))
    bench = make_bench([GOOD], hook=hook)

    outcome = await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    assert outcome.compaction_number == 1
    (warning,) = bench.of(WarningEvent)
    assert warning.code == "context.pre_compaction_hook_failed"
    assert "RuntimeError: progress.md is locked" in warning.message


async def test_a_hook_that_hangs_is_given_up_on() -> None:
    class Stuck:
        def __init__(self) -> None:
            self.cancelled = False

        async def before_compaction(self, info: PreCompactionInfo) -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise

    hook = Stuck()
    bench = make_bench([GOOD], hook=hook, settings=CompactionSettings(hook_timeout_s=5))

    task = asyncio.ensure_future(bench.manager.compact(bench.job(session(12), budget=BUDGET)))
    for _ in range(5):
        await asyncio.sleep(0)
    assert bench.provider.calls == []
    bench.clock.advance(5)
    outcome = await task

    assert outcome.compaction_number == 1
    assert hook.cancelled
    assert "did not finish within 5 s" in bench.of(WarningEvent)[0].message


# --- settings -----------------------------------------------------------------------


async def test_thinking_and_the_summary_cap_are_configurable() -> None:
    bench = make_bench(
        [GOOD],
        config=ContextConfig(summary_max_tokens=800),
        settings=CompactionSettings(thinking=ThinkingEffort.LOW, note_prefix=""),
    )

    await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    (request,) = bench.provider.calls
    assert request.settings.thinking is ThinkingEffort.LOW
    assert request.settings.max_output_tokens == 1_000
    last = request.messages[-1]
    assert isinstance(last, UserMessage)
    assert last.text.startswith("The context window is almost full")
    assert "about 450 words" in last.text


async def test_compaction_is_deterministic() -> None:
    first, second = make_bench([GOOD]), make_bench([GOOD])
    history = session(12)

    one = await first.manager.compact(first.job(history, budget=BUDGET))
    two = await second.manager.compact(second.job(history, budget=BUDGET))

    assert one == two
    assert first.provider.calls[0].messages == second.provider.calls[0].messages


# --- progress ------------------------------------------------------------------------


async def test_progress_is_published_while_the_summary_is_written() -> None:
    long = SUMMARY_TEXT.replace(
        "## Done\n", "## Done\n" + "- fixed one more thing in the lexer module\n" * 40
    )
    stream = [TextDelta(long[start : start + 150]) for start in range(0, len(long), 150)]
    hook = RecordingHook()
    bench = make_bench([stream], hook=hook)

    outcome = await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    progress = bench.of(CompactionProgress)
    assert [p.phase for p in progress[:2]] == ["preparing", "summarising"]
    assert (progress[1].summary_tokens, progress[1].detail) == (0, None)
    assert progress[-1].phase == "rebuilding"
    assert progress[-1].summary_tokens == outcome.summary_tokens
    sizes = [p.summary_tokens for p in progress if p.phase == "summarising"]
    # Throttled: one event per hundred tokens or so, not one per delta.
    assert 4 <= len(sizes) < len(stream) // 2
    assert all(later - earlier >= 100 for earlier, later in itertools.pairwise(sizes))
    # Progress lies between the start of the compaction and its last transition.
    kinds = [type(event).__name__ for event in bench.events()]
    assert kinds[0] == "StateChanged"
    assert kinds[-1] == "StateChanged"


async def test_progress_says_when_the_model_is_shown_a_reduced_history() -> None:
    bench = make_bench([GOOD])

    await bench.manager.compact(bench.job(session(12), budget=BUDGET, trigger="context_exceeded"))

    progress = bench.of(CompactionProgress)
    # No hook, so no "preparing" phase.
    assert (progress[0].phase, progress[0].detail) == ("summarising", "reduced history")
    assert {p.phase for p in progress} == {"summarising", "rebuilding"}
    assert progress[-1].phase == "rebuilding"


# --- headroom ------------------------------------------------------------------------


def brief(lines_of_text: int) -> str:
    return (
        "Port the service. Details follow.\n"
        + "requirement line of the long brief\n" * lines_of_text
    )


async def test_a_15k_task_fails_clearly_instead_of_compacting_every_few_steps() -> None:
    # Regression: with a 33K history budget and a 15K-token task, every compaction
    # used to "succeed" at 21K of 26K and was due again six steps later, for ever.
    budget = 33_000
    history = session(40, task=brief(1_400), output_lines=30)
    tokens = count(history)
    assert 15_000 < count(history[:1]) < 16_000
    bench = make_bench([GOOD, GOOD])
    assert bench.manager.compaction_due(tokens, budget)

    for _ in range(2):
        with pytest.raises(CompactionError, match=r"over the target of 16500 for a compacted"):
            await bench.manager.compact(bench.job(history, budget=budget))

    # No summary was generated for it, and after two failures compaction is given
    # up: nothing repeats.
    assert bench.provider.calls == []
    assert bench.manager.stopped
    assert [e.code for e in bench.of(ErrorEvent)] == [COMPACTION_STOPPED]
    assert not bench.manager.compaction_due(tokens, budget)


async def test_an_accepted_compaction_leaves_room_for_many_steps() -> None:
    # A 12K task still fits; what is accepted is at most half the budget, so the
    # next compaction is at least 30 % of the budget away.
    budget = 33_000
    history = session(40, task=brief(1_100), output_lines=30)
    one_step = count(history[-2:])
    bench = make_bench([GOOD])

    outcome = await bench.manager.compact(bench.job(history, budget=budget))

    limits = bench.manager.budget(budget)
    assert outcome.tokens_after <= limits.compact_target == 16_500
    assert not bench.manager.compaction_due(outcome.tokens_after, budget)
    steps_until_next = (limits.compact_at - outcome.tokens_after) // one_step
    assert steps_until_next >= 30


async def test_the_kept_turns_shrink_before_the_user_messages_do() -> None:
    budget = 20_000  # target 10K; kept turns 3.6K; user messages 2.4K
    said = [f"requirement {number}: " + "word " * 470 for number in range(1, 4)]

    async def compacted(task_words: int) -> tuple[int, int] | str:
        history: list[Message] = [user("Fix the parser. " + "detail " * task_words)]
        for number, text in enumerate(said, start=1):
            history += [user(text), *step(number)]
        for number in range(5, 30):
            history += step(number)
        bench = make_bench([GOOD])
        try:
            outcome = await bench.manager.compact(bench.job(history, budget=budget))
        except CompactionError as exc:
            assert bench.provider.calls == []
            return str(exc)
        assert outcome.tokens_after <= bench.manager.budget(budget).compact_target
        assert_valid(outcome.messages)
        _, handoff = split_handoff(opening_text(outcome.messages))
        assert handoff is not None
        return len(outcome.messages) - 1, len(handoff.user_messages)

    # (messages of kept turns, user messages kept), for a task of 2K, 5K, 6.5K, 7K tokens.
    assert await compacted(900) == (16, 3)  # everything fits
    assert await compacted(2_300) == (8, 3)  # half the turns
    assert await compacted(2_950) == (2, 3)  # only the latest turn
    assert await compacted(3_200) == (2, 1)  # and then fewer user messages
    failure = await compacted(3_700)  # an 8K task: nothing helps
    assert isinstance(failure, str)
    assert "over the target of 10000" in failure


# --- the compaction gate (issue #91) -------------------------------------------------


def test_the_compaction_gate_implements_its_table() -> None:
    assert_transition_table(new_compaction_gate, COMPACTION_GATE_TRANSITIONS)
    assert new_compaction_gate().name == "compaction_gate"
    assert new_compaction_gate().state is CompactionGate.OPEN
    assert new_compaction_gate(stopped=True).state is CompactionGate.STOPPED


async def test_the_gate_stops_at_the_limit_and_opens_on_a_success() -> None:
    bench = make_bench([BAD, BAD, BAD, GOOD])
    history = session(12)
    gate = bench.manager.gate
    moves: list[tuple[CompactionGate, CompactionGate]] = []
    gate.subscribe(lambda old, new, _reason: moves.append((old, new)))

    for expected in (CompactionGate.OPEN, CompactionGate.STOPPED, CompactionGate.STOPPED):
        with pytest.raises(CompactionError):
            await bench.manager.compact(bench.job(history, budget=BUDGET))
        assert gate.state is expected
    await bench.manager.compact(bench.job(history, budget=BUDGET, trigger="context_exceeded"))

    assert moves == [
        (CompactionGate.OPEN, CompactionGate.STOPPED),
        (CompactionGate.STOPPED, CompactionGate.OPEN),
    ]
    # One announcement, at the move to stopped; the third failure is no move.
    assert [e.code for e in bench.of(ErrorEvent)] == [COMPACTION_STOPPED]
    # The gate is silent: its moves are not state.changed events.
    assert all(e.machine != "compaction_gate" for e in bench.of(StateChanged))


async def test_a_limit_of_zero_keeps_the_gate_stopped() -> None:
    bench = make_bench([GOOD], settings=CompactionSettings(max_consecutive_failures=0))
    history = session(12)
    assert bench.manager.stopped
    assert not bench.manager.compaction_due(count(history) * 10, BUDGET)

    await bench.manager.compact(bench.job(history, budget=BUDGET, trigger="context_exceeded"))

    assert bench.manager.gate.state is CompactionGate.STOPPED
    assert bench.of(ErrorEvent) == []


def test_a_negative_failure_limit_is_refused() -> None:
    with pytest.raises(ValueError, match="max_consecutive_failures"):
        CompactionSettings(max_consecutive_failures=-1)
