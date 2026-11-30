"""Tests of atrox.evals.horizon: the long-horizon figures of a run."""

from datetime import UTC, datetime, timedelta

from atrox.context import CACHE_BREAK, PROMPT_SHRANK
from atrox.core import ToolCallId, TurnId, Usage
from atrox.evals import (
    FactReport,
    HorizonTally,
    bash_read_paths,
    bash_spill_reads,
    bash_written_paths,
    parse_facts,
)
from atrox.events import (
    ContextMaskApplied,
    Envelope,
    Event,
    ModelResponseComplete,
    ToolCallCompleted,
    ToolCallRequested,
    WarningEvent,
)
from atrox.events.testing import SAMPLE_SESSION_ID, sample_events
from atrox.providers import estimate_output_tokens

_TURN = TurnId("turn_01JDV5Q8K0000000000000000B")
_START = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def envelopes(*events: Event) -> list[Envelope]:
    return [
        Envelope(
            session_id=SAMPLE_SESSION_ID,
            seq=number,
            ts=_START + timedelta(seconds=number),
            event=event,
        )
        for number, event in enumerate(events, 1)
    ]


def requested(call: str, name: str, **arguments: object) -> ToolCallRequested:
    return ToolCallRequested(
        turn_id=_TURN, tool_call_id=ToolCallId(call), name=name, arguments=dict(arguments)
    )


def completed(call: str, name: str, content: str, *, capped: bool = False) -> ToolCallCompleted:
    return ToolCallCompleted(
        turn_id=_TURN,
        tool_call_id=ToolCallId(call),
        name=name,
        is_error=False,
        content=content,
        capped=capped,
        duration_ms=5,
    )


def response(prompt_tokens: int | None) -> ModelResponseComplete:
    sample = next(e for e in sample_events() if isinstance(e, ModelResponseComplete))
    return sample.model_copy(update={"usage": Usage(input_tokens=prompt_tokens, output_tokens=9)})


def tally(*events: Event) -> HorizonTally:
    result = HorizonTally()
    for envelope in envelopes(*events):
        result.observe(envelope)
    return result


def test_parse_facts_reads_kept_lost_and_unattempted_lines() -> None:
    output = (
        "FACT kept tag\nnoise\nFACT lost st07 unit\n  FACT kept indented\n"
        "FACT n/a ticket\nFACT kept b\nPASS\n"
    )
    assert parse_facts(output) == FactReport(
        kept=("tag", "b"), lost=("st07 unit",), unattempted=("ticket",)
    )


def test_parse_facts_counts_a_fact_once_by_its_last_report() -> None:
    assert parse_facts("FACT lost a\nFACT kept a\n") == FactReport(kept=("a",), lost=())
    assert parse_facts("") == FactReport()


def mask() -> ContextMaskApplied:
    return ContextMaskApplied(masked_results=3, tokens_before=20_000, tokens_after=9_000)


def test_rereads_count_only_after_the_context_was_rewritten() -> None:
    first = "line\n" * 40
    result = tally(
        requested("c1", "read", path="/workspace/a.py"),
        completed("c1", "read", first),
        # Read again before any masking: not a re-read.
        requested("c2", "read", path="./a.py"),
        completed("c2", "read", first),
        mask(),
        requested("c3", "read", path="a.py", offset=40),
        completed("c3", "read", "other\n"),
        # Read again, but no rewrite since c3.
        requested("c4", "read", path="a.py"),
        completed("c4", "read", first),
    )
    assert result.rereads == 1
    assert result.reread_tokens > 0


def test_a_check_after_writing_or_editing_is_not_a_reread() -> None:
    result = tally(
        requested("c1", "read", path="a.py"),
        completed("c1", "read", "a\n" * 30),
        mask(),
        requested("c2", "edit", path="a.py", old_text="a", new_text="b"),
        completed("c2", "edit", "Edited"),
        requested("c3", "bash", command="cat a.py"),
        completed("c3", "bash", "b\n"),
    )
    assert (result.rereads, result.reread_tokens) == (0, 0)


def test_bash_read_paths_knows_the_plain_printers() -> None:
    assert bash_read_paths("cd /workspace && cat -n ledger/a.py ./b.py | head -n 40") == {
        "ledger/a.py",
        "b.py",
    }
    assert bash_read_paths("sed -n '95,135p' ledger/taxes.py; echo ===; tail -n 5 out.log") == {
        "ledger/taxes.py",
        "out.log",
    }
    assert bash_read_paths("head -20 x.md > /tmp/copy.md") == {"x.md"}
    assert bash_read_paths("sed -i 's/a/b/' x.py && grep -n foo y.py && python3 z.py") == set()
    assert bash_read_paths("cat 'unclosed") == set()


def test_bash_and_read_rereads_of_the_same_file_count() -> None:
    result = tally(
        requested("c1", "read", path="ledger/a.py"),
        completed("c1", "read", "a\n" * 30),
        mask(),
        requested("c2", "bash", command="cd /workspace && cat -n ledger/a.py"),
        completed("c2", "bash", "a\n" * 30),
        mask(),
        requested("c3", "bash", command="sed -n '1,10p' /workspace/ledger/a.py"),
        completed("c3", "bash", "a\n" * 10),
        requested("c4", "bash", command="cat ledger/b.py"),
        completed("c4", "bash", "b\n"),
    )
    assert result.rereads == 2
    assert result.reread_tokens > 0


def test_bash_spill_reads_are_reads_only() -> None:
    spill = ".agent/logs/out/call_1.log"
    assert bash_spill_reads(f"sed -n '20,40p' {spill}")
    assert bash_spill_reads(f"cd /workspace && grep -n park /workspace/{spill} | head")
    assert bash_spill_reads(f"awk '/x/' {spill}")
    assert not bash_spill_reads("ls -la .agent/logs/out")
    assert not bash_spill_reads(f"wc -l {spill}")
    assert not bash_spill_reads(f"python3 run.py > {spill}")
    assert not bash_spill_reads("cat notes.txt")


def test_spill_reads_capped_outputs_peak_prompt_and_cache_breaks() -> None:
    spill = "/workspace/.agent/logs/out/call_1.log"
    result = tally(
        requested("c1", "bash", command="python3 run.py"),
        completed("c1", "bash", "head ... [output truncated]", capped=True),
        requested("c2", "read", path=spill, offset=900, limit=50),
        completed("c2", "read", "the middle"),
        requested("c3", "bash", command=f"grep -n park {spill}"),
        completed("c3", "bash", "1503: [park] ..."),
        requested("c4", "grep", path=".agent/logs/out", pattern="park"),
        completed("c4", "grep", "..."),
        requested("c5", "bash", command="ls .agent/logs/out"),
        completed("c5", "bash", "call_1.log"),
        requested("c6", "write", path=".agent/logs/out/x.log", content="x"),
        completed("c6", "write", "Wrote"),
        response(12_000),
        response(None),
        response(31_500),
        response(20_000),
        WarningEvent(code=CACHE_BREAK, message="re-read"),
        WarningEvent(code=PROMPT_SHRANK, message="shrank"),
        WarningEvent(code="tool.slow", message="not a cache warning"),
    )
    assert result.fields() == {
        "cache_breaks": 2,
        "capped_outputs": 1,
        "spill_reads": 3,
        "rereads": 0,
        "reread_tokens": 0,
        "peak_prompt_tokens": 31_500,
    }


def test_nothing_seen_gives_zeros() -> None:
    assert HorizonTally().fields()["peak_prompt_tokens"] is None


# --- #109: the corrected re-read metric ------------------------------------------------------


def numbered_page(start: int, end: int) -> str:
    return "\n".join(f"{number}\tx = {number}" for number in range(start, end + 1))


def test_paging_on_to_lines_not_seen_yet_is_not_a_reread() -> None:
    result = tally(
        requested("c1", "read", path="ledger/money.py"),
        completed("c1", "read", numbered_page(1, 105)),
        mask(),
        # The rest of the file: new lines, even after a masking.
        requested("c2", "read", path="/workspace/ledger/money.py", offset=106),
        completed("c2", "read", numbered_page(106, 141)),
        # The first page again, after the masking: a re-read.
        requested("c3", "read", path="ledger/money.py"),
        completed("c3", "read", numbered_page(1, 105)),
        # A page that is mostly new: lines 100-105 were seen, 106-200 were not
        # (106-141 were shown after the masking and are still in the context).
        requested("c4", "read", path="ledger/money.py", offset=100),
        completed("c4", "read", numbered_page(100, 200)),
    )

    assert result.rereads == 1
    assert result.reread_tokens == estimate_output_tokens(numbered_page(1, 105))


def test_lines_shown_since_the_last_rewrite_are_still_in_the_context() -> None:
    result = tally(
        requested("c1", "read", path="a.py"),
        completed("c1", "read", numbered_page(1, 50)),
        mask(),
        requested("c2", "read", path="a.py"),
        completed("c2", "read", numbered_page(1, 50)),
        requested("c3", "read", path="a.py", offset=10, limit=20),
        completed("c3", "read", numbered_page(10, 29)),
    )

    assert result.rereads == 1  # c2 only


def test_checking_a_file_after_changing_it_from_the_shell_is_not_a_reread() -> None:
    result = tally(
        requested("c1", "read", path="a.py"),
        completed("c1", "read", numbered_page(1, 30)),
        requested("c2", "read", path="b.py"),
        completed("c2", "read", numbered_page(1, 30)),
        requested("c3", "read", path="c.py"),
        completed("c3", "read", numbered_page(1, 30)),
        mask(),
        requested("c4", "bash", command="sed -i 's/a/b/' a.py && cat -n a.py"),
        completed("c4", "bash", "b\n"),
        requested("c5", "bash", command="python3 - <<'EOF'\nopen('b.py', 'w').write('x')\nEOF"),
        completed("c5", "bash", ""),
        requested("c6", "read", path="b.py"),
        completed("c6", "read", numbered_page(1, 1)),
        # c.py was not changed: reading it again counts.
        requested("c7", "bash", command="cat c.py"),
        completed("c7", "bash", "c\n"),
    )

    assert result.rereads == 1


def test_bash_written_paths_knows_the_usual_writes() -> None:
    assert bash_written_paths("sed -i 's/a/b/' x.py y.py") == {"x.py", "y.py"}
    assert bash_written_paths("sed -i.bak -e 's/a/b/' /workspace/x.py") == {"x.py"}
    assert bash_written_paths("echo x > out.txt; echo y >> ./log.txt") == {"out.txt", "log.txt"}
    assert bash_written_paths("pytest -q > /dev/null 2>&1") == set()
    assert bash_written_paths("python3 gen.py | tee report.md") == {"report.md"}
    assert bash_written_paths(
        "python3 - <<'EOF'\nfrom pathlib import Path\nPath('a/b.py').write_text(s)\nEOF"
    ) == {"a/b.py"}
    assert bash_written_paths("cat a.py && grep -n x b.py") == set()
