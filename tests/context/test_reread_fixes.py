"""Fewer re-reads after a compaction (issue #109), context side.

1. The files inspected are one entry per file: every range read is kept and merged,
   the length of the file is known from every page, paths are normalised, and the
   spilled outputs are not "inspected".
2. The handoff summary has a File findings section: what each file is for and what
   matters in it.
3. A compaction keeps recent turns up to the rebuild target (about 15K of a 49K
   window's history), not only the minimum.
"""

import pytest
from context_fixtures import (
    SUMMARY_TEXT,
    assistant,
    count,
    make_bench,
    result,
    session,
    tool_call,
    user,
)

from atrox.context import (
    SUMMARY_SECTIONS,
    ContextBudget,
    HarnessFacts,
    extract_facts,
    mask_tool_results,
    parse_summary,
    split_handoff,
    summary_instruction,
)
from atrox.context.facts import normal_path
from atrox.context.masking import output_note
from atrox.core import ContextConfig, Message, UserMessage
from atrox.providers.fake import response
from atrox.providers.tokens import estimate_text_tokens

BUDGET = 16_000


def page(start: int, end: int, total: int, defs: dict[int, str] | None = None) -> str:
    """A page as the read tool prints it; ``defs`` puts a ``def`` on some lines."""
    named = defs or {}
    body = "\n".join(
        f"{number}\t{'def ' + named[number] + '():' if number in named else f'x = {number}'}"
        for number in range(start, end + 1)
    )
    if end < total:
        body += f"\n[lines {start}-{end} of {total}; continue with offset={end + 1}]"
    return body


def reads(*calls: tuple[str, str, str]) -> list[Message]:
    """A history of ``read`` calls: ``(call id, path, result)``."""
    history: list[Message] = [user("Migrate the ledger.")]
    for call_id, path, text in calls:
        history += [assistant("", tool_call(call_id, "read", path=path)), result(call_id, text)]
    return history


# --- 1. the files inspected ----------------------------------------------------------------


def test_a_last_page_without_a_closing_line_still_says_how_long_the_file_is() -> None:
    call = tool_call("r", "read", path="ledger/money.py")

    assert output_note(call, page(106, 141, 141, {120: "scale"})) == (
        "lines 106-141 of 141; outline: def scale l.120"
    )
    assert output_note(call, page(1, 5, 5)) == "lines 1-5 of 5"


def test_a_full_outline_does_not_cut_the_range_of_the_page() -> None:
    defs = {number: f"f{number}" for number in range(1, 30)}
    note = output_note(tool_call("r", "read", path="a.py"), page(1, 60, 200, defs))

    assert note is not None
    assert note.startswith("lines 1-60 of 200; outline: def f1 l.1")


def test_two_pages_of_a_file_are_one_entry_with_both_ranges_and_outlines() -> None:
    # The pattern seen in #86: every module read as a first page and then the rest.
    history = reads(
        ("r1", "ledger/money.py", page(1, 105, 141, {23: "_to_decimal", 54: "of"})),
        ("r2", "ledger/money.py", page(106, 141, 141, {106: "scale", 130: "allocate"})),
    )

    (entry,) = extract_facts(history).files_read

    assert entry == (
        "ledger/money.py | lines 1-141 of 141 (whole file); outline: def _to_decimal l.23, "
        "def of l.54, def scale l.106, def allocate l.130"
    )


def test_ranges_that_do_not_touch_are_listed_apart_and_the_list_survives_masking() -> None:
    history = reads(
        ("r1", "a.py", page(1, 40, 300)),
        ("r2", "a.py", page(200, 240, 300)),
        ("r3", "a.py", page(30, 60, 300)),
    )

    facts = extract_facts(history)
    masked = extract_facts(mask_tool_results(history, count=count).messages)

    assert facts.files_read == ("a.py | lines 1-60, 200-240 of 300",)
    assert masked.files_read == facts.files_read


def test_merging_is_also_done_on_facts_read_back_from_a_handoff() -> None:
    earlier = HarnessFacts.parse(HarnessFacts(files_read=("a.py | lines 1-50 of 90",)).render())
    newer = HarnessFacts(files_read=("/workspace/a.py | lines 51-90 of 90; outline: def g l.60",))

    assert earlier.merged(newer).files_read == (
        "a.py | lines 1-90 of 90 (whole file); outline: def g l.60",
    )


def test_paths_are_normalised_to_the_workspace() -> None:
    assert normal_path("/workspace/ledger/./money.py") == "ledger/money.py"
    assert normal_path("./ledger//money.py") == "ledger/money.py"
    assert normal_path("ledger/../tests/t.py") == "tests/t.py"
    assert normal_path("/tmp/x.txt") == "/tmp/x.txt"
    assert normal_path("/workspace") == "."
    assert normal_path("/srv/app/a.py", "/srv/app/") == "a.py"

    history = reads(
        ("r1", "tests/test_x.py", page(1, 10, 10)),
        ("r2", "/workspace/tests/test_x.py", page(1, 10, 10)),
        ("r3", "./ledger/a.py", page(1, 3, 3)),
    )
    history += [
        assistant("", tool_call("w1", "edit", path="/workspace/ledger/a.py")),
        result("w1", "Edited"),
    ]
    facts = extract_facts(history)

    assert facts.files_read == ("tests/test_x.py | lines 1-10 of 10 (whole file)",)
    assert facts.files_changed == ("ledger/a.py",)


def test_spilled_outputs_are_not_files_inspected_whatever_reads_them() -> None:
    history = reads(
        ("r1", "/workspace/.agent/logs/out/call_1.log", page(36, 123, 253)),
        ("r2", ".agent/logs/out/call_2.log", page(1, 11, 11)),
        ("r3", "a.py", page(1, 2, 2)),
    )

    assert extract_facts(history).files_read == ("a.py | lines 1-2 of 2 (whole file)",)


def test_a_long_merged_outline_is_bounded_and_says_how_much_is_left_out() -> None:
    defs = {number: f"function_number_{number}" for number in range(1, 13)}
    later = {number: f"function_number_{number}" for number in range(100, 112)}
    history = reads(
        ("r1", "big.py", page(1, 99, 200, defs)),
        ("r2", "big.py", page(100, 200, 200, later)),
    )

    (entry,) = extract_facts(history).files_read

    note = entry.split(" | ", 1)[1]
    assert note.startswith("lines 1-200 of 200 (whole file); outline: def function_number_1 l.1")
    assert len(note) <= 400
    assert note.endswith(" more)")
    assert extract_facts(history).files_read == (entry,)  # deterministic


def test_a_cat_after_a_read_keeps_the_merged_note() -> None:
    history = reads(("r1", "a.py", page(1, 5, 5)))
    history += [assistant("", tool_call("b1", "bash", command="cat /workspace/a.py")),
                result("b1", "x")]  # fmt: skip

    assert extract_facts(history).files_read == ("a.py | lines 1-5 of 5 (whole file)",)


# --- 2. File findings in the summary -------------------------------------------------------


def test_the_summary_asks_for_one_line_of_findings_per_file() -> None:
    text = summary_instruction(update=False, max_tokens=3_000)

    assert SUMMARY_SECTIONS[-1] == "File findings"
    assert "## File findings\nOne line for each file you read" in text
    assert "what the file is for; what in it matters for the goal" in text
    assert f"these {len(SUMMARY_SECTIONS)} headings" in text


def test_a_summary_without_findings_takes_them_over_from_the_previous_one() -> None:
    previous = parse_summary(
        SUMMARY_TEXT, max_tokens=1_500, estimate_tokens=estimate_text_tokens
    ).text
    reply = SUMMARY_TEXT.split("\n## File findings", 1)[0]

    summary = parse_summary(
        reply, max_tokens=1_500, estimate_tokens=estimate_text_tokens, previous=previous
    )

    assert summary.repaired == ("File findings",)
    assert "precedence table at l.120 is wrong" in summary.text


def test_findings_written_under_another_name_are_recognised() -> None:
    reply = SUMMARY_TEXT.replace("## File findings", "**Findings per file:**")

    summary = parse_summary(reply, max_tokens=1_500, estimate_tokens=estimate_text_tokens)

    assert summary.repaired == ()
    assert summary.text.endswith("the precedence table at l.120 is wrong.")


# --- 3. the rebuild target -----------------------------------------------------------------


def test_the_rebuild_target_is_a_fraction_of_the_history_capped_by_the_compact_target() -> None:
    config = ContextConfig()
    budget = ContextBudget.from_config(config, prefix_tokens=3_500)

    assert budget.history_tokens == 49_152 - 3_500 - 6_000 - 3_000
    assert budget.rebuild_target == budget.history_tokens * 42 // 100  # about 15.5K
    assert 15_000 <= budget.rebuild_target <= 18_000
    assert budget.rebuild_target < budget.compact_target
    capped = ContextBudget.from_config(
        ContextConfig(compact_target=0.3, compact_rebuild_target=0.42), prefix_tokens=3_500
    )
    assert capped.rebuild_target == capped.compact_target


async def test_a_compaction_fills_the_history_to_the_rebuild_target() -> None:
    history = session(40)
    filled = make_bench([response(SUMMARY_TEXT)])
    minimal = make_bench(
        [response(SUMMARY_TEXT)], config=ContextConfig(compact_rebuild_target=0.01)
    )

    outcome = await filled.manager.compact(filled.job(history, budget=BUDGET))
    small = await minimal.manager.compact(minimal.job(history, budget=BUDGET))

    budget = filled.manager.budget(BUDGET)
    assert small.tokens_after < outcome.tokens_after <= budget.rebuild_target
    # Close to the target: within one turn of it.
    turn = count(history[-3:])
    assert outcome.tokens_after > budget.rebuild_target - turn
    # The minimum is still the old one: the recent turns budget.
    assert count(small.messages[1:]) <= budget.keep_recent_tokens


async def test_a_calibrated_session_fills_by_the_server_s_count() -> None:
    bench = make_bench([response(SUMMARY_TEXT)])
    history = session(40)
    # The server counts 1.5 times the estimate.
    bench.manager.calibration.observe(10_000, 15_000)

    outcome = await bench.manager.compact(bench.job(history, budget=BUDGET))

    budget = bench.manager.budget(BUDGET)
    assert bench.manager.used_tokens(outcome.tokens_after) <= budget.rebuild_target


@pytest.mark.parametrize("target", [0.42, 0.49])
async def test_the_rebuilt_history_stays_under_the_compact_target(target: float) -> None:
    bench = make_bench(
        [response(SUMMARY_TEXT)], config=ContextConfig(compact_rebuild_target=target)
    )

    outcome = await bench.manager.compact(bench.job(session(40), budget=BUDGET))

    assert outcome.tokens_after <= bench.manager.budget(BUDGET).compact_target
    first = outcome.messages[0]
    assert isinstance(first, UserMessage)
    _, handoff = split_handoff(first.text)
    assert handoff is not None
    assert "Work from the File findings" in first.text


def test_a_very_long_path_is_shown_by_its_start_and_its_end() -> None:
    path = "deep/" * 60 + "module.py"
    history = reads(("r1", path, page(1, 2, 2)))

    (entry,) = extract_facts(history).files_read

    shown = entry.split(" | ", 1)[0]
    assert len(shown) == 200
    assert shown.startswith("deep/deep/")
    assert shown.endswith("/module.py")
