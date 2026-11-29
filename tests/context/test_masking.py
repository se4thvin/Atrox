"""Tier 1: masking old tool results in one batch."""

from context_fixtures import (
    assert_valid,
    assistant,
    count,
    lines,
    make_bench,
    result,
    session,
    step,
    tool_call,
    user,
)

from atrox.context import (
    MaskPolicy,
    MemoryOutputSink,
    OutputFacts,
    OutputPipeline,
    ToolOutputLedger,
    call_label,
    is_stub,
    mask_tool_results,
    output_facts,
    render_stub,
    stub_spill_path,
)
from atrox.core import AssistantMessage, ContextConfig, Message, ToolMessage, UserMessage
from atrox.events import ContextMaskApplied


def results(messages: tuple[Message, ...]) -> list[ToolMessage]:
    return [message for message in messages if isinstance(message, ToolMessage)]


# --- the stub -----------------------------------------------------------------------


def test_the_stub_is_one_line_with_tool_lines_exit_and_path() -> None:
    stub = render_stub(
        "bash pip install -q requests", OutputFacts(312, 0, ".agent/logs/out/123.log")
    )

    assert (
        stub
        == "[output of bash pip install -q requests: 312 lines, exit 0 → .agent/logs/out/123.log]"
    )
    assert is_stub(stub)
    assert stub_spill_path(stub) == ".agent/logs/out/123.log"


def test_a_stub_without_exit_code_or_file_says_so() -> None:
    stub = render_stub("read src/app.py", OutputFacts(lines=1))

    assert (
        stub == "[output of read src/app.py: 1 line, not saved; run the call again if you need it]"
    )
    assert is_stub(stub)
    assert stub_spill_path(stub) is None
    assert not is_stub("[exit 1]\nboom")
    assert not is_stub("[output of bash ls: 3 lines, exit 0 → a.log]\nmore")


def test_the_label_names_the_tool_and_its_telling_argument() -> None:
    assert (
        call_label(tool_call("c", "bash", command="pytest -q\n  tests/")) == "bash pytest -q tests/"
    )
    assert call_label(tool_call("c", "read", path="src/app.py", limit=20)) == "read src/app.py"
    assert call_label(tool_call("c", "grep", pattern="TODO", path="src")) == "grep TODO"
    assert call_label(tool_call("c", "todo", todos=[])) == 'todo {"todos": [)}'
    assert call_label(None) == "tool"
    long = call_label(tool_call("c", "bash", command="x" * 300), 40)
    assert len(long) == 40
    assert long.endswith("...")


# --- what is masked -----------------------------------------------------------------


def test_everything_but_the_last_results_is_masked_in_one_batch() -> None:
    history = session(10)

    outcome = mask_tool_results(history, count=count, policy=MaskPolicy(keep_recent=6))

    assert outcome.masked_results == 4
    masked = results(outcome.messages)
    assert [is_stub(m.text) for m in masked] == [True] * 4 + [False] * 6
    assert masked[0].text == (
        "[output of bash run step 1: 40 lines, exit 0, not saved; "
        "run the call again if you need it]"
    )
    # Calls, assistant text and user messages are the very same objects.
    for before, after in zip(history, outcome.messages, strict=True):
        if not isinstance(before, ToolMessage):
            assert after is before
    assert [m.tool_call_id for m in masked] == [m.tool_call_id for m in results(tuple(history))]
    assert_valid(outcome.messages)
    assert outcome.tokens_before == count(history)
    assert outcome.tokens_after == count(outcome.messages)
    assert outcome.freed_tokens == outcome.tokens_before - outcome.tokens_after > 0


def test_a_second_batch_leaves_earlier_stubs_byte_for_byte() -> None:
    first = mask_tool_results(session(10), count=count)
    longer = [*first.messages, *step(11), *step(12)]

    second = mask_tool_results(longer, count=count)

    assert second.masked_results == 2
    assert second.messages[: len(first.messages) - 12] == first.messages[: len(first.messages) - 12]
    assert [is_stub(m.text) for m in results(second.messages)] == [True] * 6 + [False] * 6
    # Masking what is already masked changes nothing.
    again = mask_tool_results(second.messages, count=count)
    assert again.masked_results == 0
    assert again.messages == second.messages
    assert again.freed_tokens == 0


def test_recent_errors_are_kept_wherever_they_are() -> None:
    history: list[Message] = [user("task")]
    for number in range(1, 13):
        call_id = f"call_{number}"
        failed = number in (1, 2, 3, 4)
        history += [
            assistant("", tool_call(call_id, "bash", command=f"cmd {number}")),
            result(call_id, lines(30, f"err{number}"), is_error=failed),
        ]

    outcome = mask_tool_results(history, count=count, policy=MaskPolicy(keep_recent_errors=3))

    masked = results(outcome.messages)
    # Errors 2, 3 and 4 are the three most recent ones; error 1 is old news.
    assert [is_stub(m.text) for m in masked[:6]] == [True, False, False, False, True, True]
    assert masked[0].is_error
    assert [is_stub(m.text) for m in masked[6:]] == [False] * 6


def test_user_messages_and_the_last_user_message_are_never_masked() -> None:
    big = "please look at this log:\n" + lines(400)
    history = [*session(9), user(big), *step(10), user(big + " again")]

    outcome = mask_tool_results(history, count=count)

    users = [m for m in outcome.messages if isinstance(m, UserMessage)]
    assert [m.text for m in users] == ["Fix the parser tests.", big, big + " again"]
    assert outcome.messages[-1] is history[-1]


def test_results_that_a_stub_would_not_shorten_are_left() -> None:
    history: list[Message] = [user("task")]
    for number in range(1, 9):
        history += step(number, output="ok")

    outcome = mask_tool_results(history, count=count)

    assert outcome.masked_results == 0
    assert outcome.messages == tuple(history)


def test_nothing_to_mask_in_a_short_history() -> None:
    outcome = mask_tool_results(session(6), count=count)

    assert (outcome.masked_results, outcome.freed_tokens) == (0, 0)


# --- where the stub's facts come from -----------------------------------------------


def test_the_ledger_supplies_exit_code_and_spill_path() -> None:
    history = session(8)
    first = results(tuple(history))[0]
    ledger = ToolOutputLedger()
    ledger.record(
        first.tool_call_id, first.text, exit_code=3, spill_path="/w/.agent/logs/out/o1.log"
    )

    outcome = mask_tool_results(history, count=count, ledger=ledger)

    assert results(outcome.messages)[0].text == (
        "[output of bash run step 1: 40 lines, exit 3 → /w/.agent/logs/out/o1.log]"
    )


def test_a_ledger_entry_for_other_text_is_not_used() -> None:
    # A model's call ids can repeat: the entry must be for this very result.
    ledger = ToolOutputLedger()
    ledger.record("call_1", "some other output", exit_code=9, spill_path="/other.log")

    assert ledger.lookup("call_1", "this output") is None
    assert ledger.lookup("call_1", "some other output") == OutputFacts(None, 9, "/other.log")
    assert ledger.lookup("call_2", "some other output") is None


def test_the_ledger_is_bounded() -> None:
    ledger = ToolOutputLedger(max_entries=2)
    for number in range(4):
        ledger.record(f"call_{number}", "x", exit_code=0, spill_path=None)

    assert len(ledger) == 2
    assert ledger.lookup("call_0", "x") is None
    assert ledger.lookup("call_3", "x") is not None


def test_without_a_ledger_the_result_text_is_read() -> None:
    footer = (
        "[output truncated: 900 lines, 51234 bytes, ~14000 tokens in full. Full output: "
        "/workspace/.agent/logs/out/out_7.log - page it with read (offset/limit) or "
        "`sed -n '20,880p' /workspace/.agent/logs/out/out_7.log`, search it with grep.]"
    )
    failing = "[exit 2]\n" + lines(30) + "\n" + footer
    history: list[Message] = [
        user("task"),
        assistant("", tool_call("a", "bash", command="make")),
        result("a", failing),
        assistant("", tool_call("b", "read", path="notes.md")),
        result("b", lines(30)),
        assistant("", tool_call("c", "bash", command="sleep 100")),
        result("c", lines(30), is_error=True),
    ]

    outcome = mask_tool_results(
        history, count=count, policy=MaskPolicy(keep_recent=0, keep_recent_errors=0)
    )

    assert [m.text for m in results(outcome.messages)] == [
        "[output of bash make: 900 lines, exit 2 → /workspace/.agent/logs/out/out_7.log]",
        "[output of read notes.md: 30 lines, not saved; run the call again if you need it]",
        "[output of bash sleep 100: 30 lines, not saved; run the call again if you need it]",
    ]


def test_a_result_without_its_call_is_still_masked() -> None:
    history: list[Message] = [user("task"), result("lost", lines(30))]

    outcome = mask_tool_results(history, count=count, policy=MaskPolicy(keep_recent=0))

    assert results(outcome.messages)[0].text.startswith("[output of tool: 30 lines")


# --- the manager decides when --------------------------------------------------------

CONFIG = ContextConfig(mask_min_freed_tokens=8_000)


def test_no_masking_below_the_threshold() -> None:
    bench = make_bench(config=CONFIG)
    history = session(12)
    tokens = count(history)

    # 50 % of the budget is just above the history.
    assert bench.manager.mask(history, tokens, tokens * 2 + 10) is None


def test_no_masking_if_it_frees_too_little() -> None:
    bench = make_bench(config=ContextConfig(mask_min_freed_tokens=30_000))
    history = session(12)
    tokens = count(history)
    freed = mask_tool_results(history, count=count).freed_tokens

    # The history fills its budget, but the gain is under the (scaled) minimum.
    assert 0 < freed < bench.manager.budget(tokens).mask_min_freed
    assert bench.manager.mask(history, tokens, tokens) is None


def test_masking_happens_at_the_threshold_when_it_frees_enough() -> None:
    bench = make_bench(config=CONFIG)
    history = session(30, output_lines=120)
    tokens = count(history)
    budget = tokens * 10 // 7  # the history is at 70 %

    outcome = bench.manager.mask(history, tokens, budget)

    assert outcome is not None
    # 30 results: the last six are more than the 6K kept for recent results, so
    # only the newest five stay.
    assert outcome.masked_results == 25
    assert (
        bench.manager.used_tokens(outcome.freed_tokens)
        >= bench.manager.budget(budget).mask_min_freed
    )
    # Right after, there is nothing worth masking again.
    assert bench.manager.mask(outcome.messages, outcome.tokens_after, budget) is None


def test_the_minimum_gain_is_respected_exactly() -> None:
    history = session(30, output_lines=120)
    tokens = count(history)
    budget = 33_000
    # The manager keeps the recent results that fit the (here unscaled) 6K.
    policy = MaskPolicy(keep_recent_tokens=6_000)
    freed = mask_tool_results(history, count=count, policy=policy).freed_tokens
    assert tokens >= budget // 2

    enough = make_bench(config=ContextConfig(mask_min_freed_tokens=freed))
    too_much = make_bench(config=ContextConfig(mask_min_freed_tokens=freed + 1))

    assert enough.manager.mask(history, tokens, budget) is not None
    assert too_much.manager.mask(history, tokens, budget) is None


def test_server_reported_usage_moves_the_threshold() -> None:
    history = session(30, output_lines=120)
    tokens = count(history)
    budget = tokens * 5 // 2  # 40 % by the estimate: not due

    bench = make_bench(config=ContextConfig(mask_min_freed_tokens=0))
    assert bench.manager.mask(history, tokens, budget) is None
    # The server counts 1.5 times what the harness estimates: now it is 60 %.
    bench.report(estimated=10_000, reported=15_000)
    assert bench.manager.mask(history, tokens, budget) is not None


def test_the_manager_uses_exit_codes_and_paths_from_tool_events() -> None:
    bench = make_bench(config=ContextConfig(mask_min_freed_tokens=0))
    history = session(30, output_lines=120)
    first = results(tuple(history))[0]
    bench.tool_done(
        first.tool_call_id, first.text, exit_code=1, path="/workspace/.agent/logs/out/a.log"
    )
    tokens = count(history)

    outcome = bench.manager.mask(history, tokens, tokens)

    assert outcome is not None
    assert results(outcome.messages)[0].text == (
        "[output of bash run step 1: 120 lines, exit 1 → /workspace/.agent/logs/out/a.log]"
    )
    assert isinstance(outcome.messages[1], AssistantMessage)


def test_the_footer_of_the_real_pipeline_is_understood() -> None:
    # The fallback reads what tier 0 writes; this fails if the footer changes.
    pipeline = OutputPipeline(ContextConfig(tool_output_cap_tokens=300), MemoryOutputSink("/w/out"))
    words = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf")
    prose = "\n".join(
        " ".join(words[(row * step) % 7] for step in range(1, row % 9 + 2)) for row in range(500)
    )
    for output_id, raw in (("out_1", prose), ("out_2", "x" * 20_000)):
        processed = pipeline.process(output_id, raw, exit_code=0)
        assert processed.truncated
        assert processed.spill_path is not None
        message = result("c", processed.text)

        facts = output_facts(message, tool_call("c", "bash", command="make"))

        assert facts == OutputFacts(processed.original_lines, 0, processed.spill_path)


# --- masking stays rare ---------------------------------------------------------------


def test_masking_must_free_the_configured_fraction_of_the_budget() -> None:
    history = session(30, output_lines=120)
    tokens = count(history)
    freed = mask_tool_results(history, count=count).freed_tokens
    assert tokens // 2 < freed < tokens * 9 // 10

    half = make_bench(config=ContextConfig(mask_min_freed_tokens=0, mask_min_freed_fraction=0.5))
    most = make_bench(config=ContextConfig(mask_min_freed_tokens=0, mask_min_freed_fraction=0.9))

    assert half.manager.budget(tokens).mask_min_freed == tokens // 2
    assert half.manager.mask(history, tokens, tokens) is not None
    assert most.manager.mask(history, tokens, tokens) is None
    # The default is 18 % of the history budget, or the scaled 5K if that is more.
    default = make_bench().manager.budget(20_000)
    assert default.mask_min_freed == 3_600 > 5_000 * 20_000 // 33_000


def test_no_second_masking_within_the_minimum_number_of_requests() -> None:
    bench = make_bench(config=ContextConfig(mask_min_interval_requests=10))
    history = session(30, output_lines=120)
    tokens = count(history)

    first = bench.manager.mask(history, tokens, tokens)
    assert first is not None
    bench.bus.publish(
        ContextMaskApplied(
            masked_results=first.masked_results,
            tokens_before=first.tokens_before,
            tokens_after=first.tokens_after,
        )
    )
    # Plenty to mask again, and the history is over the threshold again.
    grown: list[Message] = list(first.messages)
    for number in range(100, 130):
        grown += step(number, output=lines(120))
    size = count(grown)

    for _ in range(9):
        bench.report(estimated=1_000, reported=1_000)
        assert bench.manager.mask(grown, size, size) is None
    bench.report(estimated=1_000, reported=1_000)
    assert bench.manager.mask(grown, size, size) is not None


def test_the_interval_can_be_switched_off() -> None:
    bench = make_bench(config=ContextConfig(mask_min_interval_requests=0))
    history = session(30, output_lines=120)
    tokens = count(history)
    bench.bus.publish(ContextMaskApplied(masked_results=1, tokens_before=2, tokens_after=1))

    assert bench.manager.mask(history, tokens, tokens) is not None
