"""Fixes from the long-horizon evaluation (issue #81), context side.

1. A summary cut at the output limit in its last sections is repaired, not rejected,
   and the summary size comes from the profile or the window.
2. What the model learnt from a file or a command survives masking and compaction:
   stubs keep an outline or the key lines, the handoff lists the files inspected.
3. Masking keeps only as many recent results as fit the recent-turns budget.
4. A summary request that would not fit the window is not sent.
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
    SUMMARY_REPAIRED,
    SUMMARY_SECTIONS,
    HarnessFacts,
    MaskPolicy,
    OutputFacts,
    extract_facts,
    is_stub,
    mask_tool_results,
    output_facts,
    parse_summary,
    render_stub,
    split_handoff,
)
from atrox.context.facts import printed_files
from atrox.context.masking import MAX_NOTE_CHARS, output_note
from atrox.core import (
    CompactionError,
    ContextConfig,
    Message,
    ToolCallId,
    ToolMessage,
    UserMessage,
)
from atrox.events import WarningEvent
from atrox.providers import FinishReason
from atrox.providers.fake import response
from atrox.providers.tokens import estimate_text_tokens

BUDGET = 6_000


def parse(text: str, *, previous: str | None = None, cut_off: bool = False) -> str:
    return parse_summary(
        text,
        max_tokens=1_500,
        estimate_tokens=estimate_text_tokens,
        previous=previous,
        cut_off=cut_off,
    ).text


def without(*titles: str) -> str:
    """SUMMARY_TEXT with the named sections (heading and body) taken out."""
    blocks = SUMMARY_TEXT.split("\n## ")
    kept = [block for block in blocks if block.removeprefix("## ").split("\n", 1)[0] not in titles]
    return "\n## ".join(kept)


def section(text: str, title: str) -> str:
    start = text.index(f"## {title}\n") + len(title) + 4
    end = text.find("\n\n## ", start)
    return text[start : end if end >= 0 else len(text)]


# --- 1. the summary ----------------------------------------------------------------------


def test_a_summary_that_lost_its_trailing_sections_is_repaired() -> None:
    cut = without("Errors & dead ends", "Next steps", "Key references", "File findings")
    summary = parse_summary(cut, max_tokens=1_500, estimate_tokens=estimate_text_tokens)

    assert summary.repaired == (
        "Errors & dead ends",
        "Next steps",
        "Key references",
        "File findings",
    )
    text = summary.text
    assert [line[3:] for line in text.splitlines() if line.startswith("## ")] == list(
        SUMMARY_SECTIONS
    )
    assert "Keep the recursive descent parser" in section(text, "Decisions")
    for title in summary.repaired:
        assert section(text, title).startswith("(not written: the reply was cut off")


def test_a_repaired_update_takes_the_missing_sections_from_the_previous_summary() -> None:
    previous = parse(SUMMARY_TEXT)
    cut = without("Next steps", "Key references", "File findings").replace(
        "2 failures", "1 failure"
    )

    text = parse(cut, previous=previous)

    assert "1 failure" in section(text, "Current state")
    assert "Fix the precedence table" in section(text, "Next steps")
    assert section(text, "Next steps").endswith(
        "(carried over from the previous summary: the reply was cut off before this section)"
    )
    assert "grammar.py:120" in section(text, "Key references")
    assert "precedence table at l.120" in section(text, "File findings")


def test_a_reply_at_the_output_limit_marks_its_last_section_as_cut() -> None:
    cut = SUMMARY_TEXT.rsplit("\n## File findings", 1)[0] + "\n## File findings\n- src/par"

    summary = parse_summary(
        cut, max_tokens=1_500, estimate_tokens=estimate_text_tokens, cut_off=True
    )

    assert (summary.repaired, summary.cut_off) == ((), True)
    assert section(summary.text, "File findings") == (
        "- src/par\n(cut off here by the output limit)"
    )


@pytest.mark.parametrize(
    ("titles", "message"),
    [
        (("Current state", "Decisions", "Errors & dead ends", "Next steps", "Key references",
          "File findings"),
         "Current state"),
        (("Decisions",), "missing the section Decisions$"),
        (("Done",), "missing the section Done$"),
        (("Decisions", "Key references"), "missing the sections Decisions, Key references"),
        (("Key references",), "missing the section Key references$"),
    ],
)  # fmt: skip
def test_a_missing_required_or_middle_section_still_fails(
    titles: tuple[str, ...], message: str
) -> None:
    with pytest.raises(CompactionError, match=message):
        parse(without(*titles), cut_off=True)


async def test_a_cut_off_summary_still_compacts_and_says_what_was_filled_in() -> None:
    cut = without("Next steps", "Key references", "File findings")
    bench = make_bench([response(cut, finish=FinishReason.LENGTH)])

    outcome = await bench.manager.compact(bench.job(session(12), budget=BUDGET))

    first = outcome.messages[0]
    assert isinstance(first, UserMessage)
    _, handoff = split_handoff(first.text)
    assert handoff is not None
    assert "(cut off here by the output limit)" in section(handoff.summary, "Errors & dead ends")
    assert section(handoff.summary, "Next steps").startswith("(not written")
    (warning,) = [event for event in bench.of(WarningEvent) if event.code == SUMMARY_REPAIRED]
    assert warning.details == {
        "repaired_sections": ["Next steps", "Key references", "File findings"],
        "cut_off": True,
    }
    assert bench.manager.consecutive_failures == 0


async def test_the_summary_output_limit_follows_the_summary_size() -> None:
    bench = make_bench([response(SUMMARY_TEXT)], config=ContextConfig(summary_max_tokens=3_000))

    await bench.manager.compact(bench.job(session(12), budget=20_000))

    (request,) = bench.provider.calls
    assert request.settings.max_output_tokens == 3_750
    instruction = request.messages[-1]
    assert isinstance(instruction, UserMessage)
    assert "about 1800 words" in instruction.text


# --- 4. a summary request that would not fit is not sent --------------------------------


async def test_a_summary_request_over_the_window_goes_straight_to_a_reduced_history() -> None:
    # The history fills the window: appending the request and allowing for the
    # summary's output limit would not fit, so the whole history is never sent.
    config = ContextConfig(
        window_tokens=12_000, output_reserve=1_000, slack_tokens=500, summary_max_tokens=400
    )
    history = session(40, output_lines=40)
    bench = make_bench([response(SUMMARY_TEXT)], config=config)
    history_budget = 12_000 - 1_000 - 500 - 1_000
    # Prefix, history, margin and the summary's output limit are over the window.
    assert 1_000 + count(history) + 256 + 500 > 12_000

    await bench.manager.compact(bench.job(history, budget=history_budget, trigger="threshold"))

    (request,) = bench.provider.calls
    sent = request.messages[1:-1]
    # Old results masked (and, if that is not enough, the oldest turns left out).
    assert any(is_stub(m.text) for m in sent if isinstance(m, ToolMessage))


# --- 2. what was learnt survives ---------------------------------------------------------


def numbered(lines: list[str], start: int = 1, total: int | None = None) -> str:
    body = "\n".join(f"{number}\t{line}" for number, line in enumerate(lines, start=start))
    end = start + len(lines) - 1
    return f"{body}\n[lines {start}-{end} of {total or end}; continue with offset={end + 1}]"


SOURCE = numbered(
    [
        "import re",
        "",
        "class Invoice:",
        "    def total(self):",
        "        return 1",
        "",
        "async def main():",
        "    pass",
        *[f"x{n} = {n}" for n in range(40)],
    ],
    total=300,
)
PYTEST = "\n".join(
    [
        "collected 12 items",
        *[f"tests/test_a.py::test_{n} PASSED" for n in range(10)],
        "FAILED tests/test_a.py::test_round - assert 1 == 2",
        "E   AssertionError: rounding",
        "========= 1 failed, 11 passed in 0.31s =========",
    ]
)


def test_a_read_stub_keeps_an_outline_with_line_numbers() -> None:
    note = output_note(tool_call("r", "read", path="ledger/invoices.py"), SOURCE)

    assert note == ("lines 1-48 of 300; outline: class Invoice l.3, def total l.4, def main l.7")


def test_a_command_stub_keeps_the_key_lines() -> None:
    note = output_note(tool_call("b", "bash", command="pytest -q"), PYTEST)

    assert note is not None
    assert note.startswith("key lines: FAILED tests/test_a.py::test_round")
    assert "E AssertionError: rounding" in note
    assert note.endswith("1 failed, 11 passed in 0.31s =========")
    assert "PASSED" not in note


def test_notes_are_one_bounded_line_without_stub_syntax() -> None:
    call = tool_call("b", "bash", command="make")
    noisy = "\n".join(f"error: thing {n} failed ] → [x]" + "y" * 200 for n in range(10))

    note = output_note(call, noisy)

    assert note is not None
    assert len(note) <= MAX_NOTE_CHARS
    assert "\n" not in note
    assert not set("[]→").intersection(note)
    assert output_note(call, "all good") is None


def test_stubs_with_notes_are_still_stubs_and_give_the_note_back() -> None:
    facts = OutputFacts(
        lines=48, note="lines 1-48 of 300; outline: class A l.3", spill_path="/w/x.log"
    )
    stub = render_stub("read a.py", facts)

    assert (
        stub
        == "[output of read a.py: 48 lines; lines 1-48 of 300; outline: class A l.3 → /w/x.log]"
    )
    assert is_stub(stub)
    message = ToolMessage.from_text(ToolCallId("r"), stub)
    back = output_facts(message, None)
    assert (back.note, back.spill_path, back.lines) == (facts.note, "/w/x.log", 48)
    unsaved = render_stub("bash make", OutputFacts(lines=3, exit_code=2, note="key lines: a"))
    assert is_stub(unsaved)
    assert (
        output_facts(ToolMessage.from_text(ToolCallId("b"), unsaved), None).note == "key lines: a"
    )


def history_with_reads() -> list[Message]:
    return [
        user("Migrate the ledger."),
        assistant("", tool_call("r1", "read", path="ledger/invoices.py")),
        result("r1", SOURCE),
        assistant("", tool_call("b1", "bash", command="cat ledger/legacy.py && sed -n 1,40p a.py")),
        result("b1", "legacy\ncode"),
        assistant("", tool_call("t1", "bash", command="pytest -q")),
        result("t1", PYTEST),
        *[
            message
            for number in range(8)
            for message in (
                assistant("", tool_call(f"x{number}", "bash", command=f"echo {number}")),
                result(f"x{number}", "\n".join(f"line {n}" for n in range(60))),
            )
        ],
    ]


def test_masking_carries_the_outline_and_the_key_lines() -> None:
    outcome = mask_tool_results(history_with_reads(), count=count)
    texts = {
        str(message.tool_call_id): message.text
        for message in outcome.messages
        if isinstance(message, ToolMessage)
    }

    assert texts["r1"] == (
        "[output of read ledger/invoices.py: 49 lines; lines 1-48 of 300; outline: "
        "class Invoice l.3, def total l.4, def main l.7, not saved; run the call again if you "
        "need it]"
    )
    assert "key lines: FAILED tests/test_a.py::test_round" in texts["t1"]
    assert is_stub(texts["t1"])


def test_the_files_inspected_are_facts_with_their_outline_and_survive_masking() -> None:
    history = history_with_reads()
    facts = extract_facts(history)
    masked = extract_facts(mask_tool_results(history, count=count).messages)

    assert facts.files_read == (
        "ledger/invoices.py | lines 1-48 of 300; outline: class Invoice l.3, def total l.4, "
        "def main l.7",
        "ledger/legacy.py",
        "a.py",
    )
    assert masked.files_read == facts.files_read
    rendered = facts.render()
    assert "Files already inspected" in rendered
    assert "Do not read them again in full" in rendered
    assert HarnessFacts.parse(rendered) == facts


def test_files_inspected_are_merged_by_path_keeping_the_outline() -> None:
    earlier = HarnessFacts(files_read=("a.py | lines 1-10 of 10; outline: def f l.2", "b.py"))
    newer = HarnessFacts(files_read=("a.py", "c.py | lines 1-5 of 5"), files_changed=("b.py",))

    merged = earlier.merged(newer)

    assert merged.files_read == (
        "a.py | lines 1-10 of 10 (whole file); outline: def f l.2",
        "c.py | lines 1-5 of 5 (whole file)",
    )
    assert merged.files_changed == ("b.py",)


def test_the_old_title_of_the_files_read_is_still_read_back() -> None:
    old = "Files read, most recent last:\n- src/a.py\n- src/b.py"

    assert HarnessFacts.parse(old).files_read == ("src/a.py", "src/b.py")


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("cat a.py b.py", ("a.py", "b.py")),
        ("sed -n 1,80p src/x.py", ("src/x.py",)),
        ("sed -n -e 1p f.py", ("f.py",)),
        ("head -n 50 x.txt | grep y", ("x.txt",)),
        ("cd /w && nl -ba f.py > /tmp/o", ("f.py",)),
        ("tail -f app.log", ("app.log",)),
        ("cat .agent/logs/out/x.log", ()),
        ("cat $F", ()),
        ("sed -i s/a/b/ f.py", ()),
        ("grep -n x f.py", ()),
    ],
)
def test_printed_files_are_read_from_shell_commands(
    command: str, expected: tuple[str, ...]
) -> None:
    assert printed_files(command) == expected


async def test_the_handoff_lists_the_files_inspected_and_says_not_to_reread_them() -> None:
    bench = make_bench([response(SUMMARY_TEXT)])

    outcome = await bench.manager.compact(bench.job(history_with_reads(), budget=BUDGET))

    first = outcome.messages[0]
    assert isinstance(first, UserMessage)
    assert "read again only the lines you need" in first.text
    assert "- ledger/invoices.py | lines 1-48 of 300; outline: class Invoice l.3" in first.text


# --- 3. recent results within a token budget --------------------------------------------


def test_recent_results_are_kept_only_as_far_as_their_budget_goes() -> None:
    history = session(12, output_lines=60)
    per_result = count((history[2],))
    loose = mask_tool_results(history, count=count, policy=MaskPolicy(keep_recent=6))
    tight = mask_tool_results(
        history,
        count=count,
        policy=MaskPolicy(keep_recent=6, keep_recent_tokens=per_result * 3 + per_result // 2),
    )
    floor = mask_tool_results(
        history, count=count, policy=MaskPolicy(keep_recent=6, keep_recent_tokens=1)
    )

    assert (loose.masked_results, tight.masked_results, floor.masked_results) == (6, 9, 10)


def test_the_manager_bounds_recent_results_by_the_scaled_recent_turns_budget() -> None:
    bench = make_bench(config=ContextConfig(mask_min_freed_tokens=0, mask_min_freed_fraction=0))
    history = session(12, output_lines=60)
    tokens = count(history)

    outcome = bench.manager.mask(history, tokens, tokens)

    assert outcome is not None
    keep = bench.manager.budget(tokens).keep_recent_tokens
    kept = [m for m in outcome.messages if isinstance(m, ToolMessage) and not is_stub(m.text)]
    assert len(kept) >= 2
    assert len(kept) < 6 or count(tuple(kept)) <= keep
