"""Statistics, the results file, the summary table and the comparison."""

import json
from pathlib import Path

import pytest
from evals_fixtures import record

from atrox.evals import (
    RESULTS_FILE,
    EvalError,
    EvalResults,
    format_comparison,
    format_summary,
    load_results,
    median,
    results_path,
    save_results,
    summarize,
    wilson_interval,
)

# --- statistics -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("passes", "total", "low", "high"),
    [
        (0, 3, 0.0, 0.5615),
        (3, 3, 0.4385, 1.0),
        (2, 3, 0.2077, 0.9385),
        (5, 10, 0.2366, 0.7634),
        (45, 45, 0.9213, 1.0),
        (0, 0, 0.0, 1.0),
    ],
)
def test_wilson_interval(passes: int, total: int, low: float, high: float) -> None:
    got_low, got_high = wilson_interval(passes, total)
    assert got_low == pytest.approx(low, abs=5e-4)
    assert got_high == pytest.approx(high, abs=5e-4)
    assert 0.0 <= got_low <= got_high <= 1.0


def test_wilson_interval_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="within"):
        wilson_interval(4, 3)
    with pytest.raises(ValueError, match="within"):
        wilson_interval(-1, 3)


def test_median_skips_missing_values() -> None:
    assert median([3, None, 1, 2]) == 2.0
    assert median([1, 2, 3, 10]) == 2.5
    assert median([None]) is None
    assert median([]) is None


# --- the results file -----------------------------------------------------------------


def test_results_round_trip(tmp_path: Path) -> None:
    results = EvalResults(model="m", repeat=2, started_at="2026-01-01T00:00:00.000Z").with_run(
        record(tools={"bash": 2}, duration_s=1.25)
    )
    path = tmp_path / "deep" / RESULTS_FILE
    save_results(path, results)
    assert load_results(path) == results
    assert load_results(path.parent) == results  # a directory works too
    assert results_path(tmp_path / "x.json") == tmp_path / "x.json"
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_with_run_replaces_the_same_run_and_fills_the_header() -> None:
    results = EvalResults().with_run(record(status="error"))
    results = results.with_run(record(model="qwen", context_window=32768))
    results = results.with_run(record(repeat=2, status="failed"))
    assert [(run.repeat, run.status) for run in results.runs] == [(1, "passed"), (2, "failed")]
    assert (results.model, results.context_window) == ("qwen", 32768)


def test_load_results_errors(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="no results file"):
        load_results(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvalError, match="cannot read"):
        load_results(bad)
    bad.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(EvalError, match="schema version 1"):
        load_results(bad)
    bad.write_text(json.dumps({"schema_version": 1, "runs": [{"task": 1}]}), encoding="utf-8")
    with pytest.raises(EvalError, match="runs"):
        load_results(bad)


# --- the summary ----------------------------------------------------------------------


def sample() -> EvalResults:
    runs = [
        record("s/a", 1, steps=4, input_tokens=100, output_tokens=10, duration_s=2.0),
        record("s/a", 2, steps=6, input_tokens=300, output_tokens=30, duration_s=4.0),
        record("s/a", 3, "failed", steps=9, input_tokens=200, output_tokens=20, duration_s=9.0,
               end_reason="step_limit", parse_failures=2, tool_errors=1,
               time_to_first_token_ms=500),
        record("s/b", 1, "error", error="SandboxError: docker is gone"),
        record("t/c", 1, loop_guard_triggers=1, parse_repairs=3, compactions=1, tool_denials=2),
    ]  # fmt: skip
    return EvalResults(
        model="m", repeat=3, context_window=32768, atrox_version="1.2.3", runs=tuple(runs)
    )


def test_summarize_counts_judged_runs_only() -> None:
    summary = summarize(sample())
    assert [row.name for row in summary.tasks] == ["s/a", "s/b", "t/c"]
    assert [row.name for row in summary.suites] == ["suite s", "suite t"]
    a, b, _c = summary.tasks
    assert (a.runs, a.passes, a.errors, a.unfinished) == (3, 2, 0, 1)
    assert a.rate == pytest.approx(2 / 3)
    assert (a.low, a.high) == pytest.approx(wilson_interval(2, 3))
    assert (a.steps, a.input_tokens, a.output_tokens, a.seconds) == (6, 200, 20, 4.0)
    assert a.first_token_s == 0.5
    assert (a.parse_failures, a.tool_errors) == (2, 1)
    assert (b.runs, b.errors, b.rate, b.steps) == (0, 1, None, None)
    overall = summary.overall
    assert (overall.runs, overall.passes, overall.errors) == (4, 3, 1)
    assert (overall.loop_guards, overall.parse_repairs, overall.compactions, overall.denials) == (
        1,
        3,
        1,
        2,
    )


def test_format_summary_is_a_markdown_table() -> None:
    text = format_summary(sample())
    lines = text.splitlines()
    assert lines[0] == (
        "model m, mode sandbox, repeat 3, 5 runs, context 32,768 tokens, atrox 1.2.3, NOT FINISHED"
    )
    table = [line for line in lines if line.startswith("|")]
    assert len(table) == 2 + 3 + 2 + 1
    assert len({len(line) for line in table}) == 1  # padded to one width
    row = next(line for line in table if line.startswith("| s/a"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[:8] == ["s/a", "2/3", "67%", "21-94%", "6", "200", "20", "4.0"]
    assert "- s/a #3: failed (turn: step_limit)" in text
    assert "- s/b #1: error (turn: completed; SandboxError: docker is gone)" in text
    assert text.endswith("\n")


def test_format_summary_of_nothing() -> None:
    text = format_summary(EvalResults(finished_at="2026-01-01T00:00:00.000Z"))
    assert "model unknown" in text
    assert "NOT FINISHED" not in text
    assert "| overall |  0/0 |" in text


def test_comparison_only_calls_a_change_when_the_intervals_are_apart() -> None:
    before = EvalResults(
        runs=(
            *(record("s/a", n, "failed") for n in range(1, 11)),
            *(record("s/b", n, "passed" if n < 3 else "failed") for n in range(1, 4)),
            record("s/gone", 1),
        )
    )
    after = EvalResults(
        runs=(
            *(record("s/a", n, output_tokens=50, duration_s=1.5) for n in range(1, 11)),
            *(record("s/b", n) for n in range(1, 4)),
            record("s/new", 1),
        )
    )
    text = format_comparison(before, after, label_a="old", label_b="new")
    rows = {
        cells[0]: cells[1:]
        for line in text.splitlines()
        if line.startswith("|")
        for cells in [[cell.strip() for cell in line.strip("|").split("|")]]
    }
    assert rows["s/a"] == [
        "0/10",
        "10/10",
        "0% -> 100%",
        "+100 pt",
        "better",
        "0 -> 50",
        "0.0 -> 1.5",
    ]
    assert rows["s/b"][:5] == ["2/3", "3/3", "67% -> 100%", "+33 pt", "within noise"]
    assert rows["s/gone"][:5] == ["1/1", "-", "100% -> -", "-", "only in A"]
    assert rows["s/new"][:5] == ["-", "1/1", "- -> 100%", "-", "only in B"]
    assert rows["overall"][0:2] == ["3/14", "14/14"]
    assert text.startswith("A: old (")
    worse = format_comparison(after, before, label_a="new", label_b="old")
    assert "worse" in worse
