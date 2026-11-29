"""Tests of atrox.evals.horizon: the long-horizon figures of a run."""

from datetime import UTC, datetime, timedelta

from atrox.context import CACHE_BREAK, PROMPT_SHRANK
from atrox.core import ToolCallId, TurnId, Usage
from atrox.evals import FactReport, HorizonTally, bash_read_paths, parse_facts
from atrox.events import (
    Envelope,
    Event,
    ModelResponseComplete,
    ToolCallCompleted,
    ToolCallRequested,
    WarningEvent,
)
from atrox.events.testing import SAMPLE_SESSION_ID, sample_events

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


def test_parse_facts_reads_kept_and_lost_lines() -> None:
    output = "FACT kept tag\nnoise\nFACT lost st07 unit\n  FACT kept indented\nFACT kept b\nPASS\n"
    assert parse_facts(output) == FactReport(kept=("tag", "b"), lost=("st07 unit",))


def test_parse_facts_counts_a_fact_once_by_its_last_report() -> None:
    assert parse_facts("FACT lost a\nFACT kept a\n") == FactReport(kept=("a",), lost=())
    assert parse_facts("") == FactReport()


def test_rereads_count_the_same_range_again_and_its_tokens() -> None:
    first = "line\n" * 40
    result = tally(
        requested("c1", "read", path="/workspace/a.py"),
        completed("c1", "read", first),
        requested("c2", "read", path="a.py", offset=40),
        completed("c2", "read", "other\n"),
        requested("c3", "read", path="./a.py"),
        completed("c3", "read", first),
        requested("c4", "read", path="a.py", offset=40),
        completed("c4", "read", "other\n"),
    )
    assert result.rereads == 2
    assert result.reread_tokens > 0
    # Only the two re-reads are counted, not the first reads.
    only_first = tally(
        requested("c1", "read", path="a.py"),
        completed("c1", "read", first),
    )
    assert (only_first.rereads, only_first.reread_tokens) == (0, 0)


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
        requested("c2", "bash", command="cd /workspace && cat -n ledger/a.py"),
        completed("c2", "bash", "a\n" * 30),
        requested("c3", "bash", command="sed -n '1,10p' /workspace/ledger/a.py"),
        completed("c3", "bash", "a\n" * 10),
        requested("c4", "bash", command="cat ledger/b.py"),
        completed("c4", "bash", "b\n"),
    )
    assert result.rereads == 2
    assert result.reread_tokens > 0


def test_spill_reads_capped_outputs_peak_prompt_and_cache_breaks() -> None:
    spill = "/workspace/.agent/logs/out/call_1.log"
    result = tally(
        requested("c1", "bash", command="python3 run.py"),
        completed("c1", "bash", "head ... [output truncated]", capped=True),
        requested("c2", "read", path=spill, offset=900, limit=50),
        completed("c2", "read", "the middle"),
        requested("c3", "bash", command=f"grep -n park {spill}"),
        completed("c3", "bash", "1503: [park] ..."),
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
        "spill_reads": 2,
        "rereads": 0,
        "reread_tokens": 0,
        "peak_prompt_tokens": 31_500,
    }


def test_nothing_seen_gives_zeros() -> None:
    assert HorizonTally().fields()["peak_prompt_tokens"] is None
