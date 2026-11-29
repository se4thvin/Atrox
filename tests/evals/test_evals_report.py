"""Statistics, the results file, the summary table and the comparison."""

import json
from pathlib import Path

import pytest
from evals_fixtures import record

from atrox.evals import (
    RESULTS_FILE,
    EvalError,
    EvalResults,
    fisher_exact,
    format_comparison,
    format_summary,
    load_results,
    median,
    results_path,
    save_results,
    sign_test,
    summarize,
    summarize_horizon,
    wilson_interval,
)
from atrox.evals.stats import fisher_min_p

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


@pytest.mark.parametrize(
    ("table", "p_value"),
    [
        ((3, 3, 0, 3), 0.1),  # the most extreme outcome of 3 against 3
        ((4, 4, 0, 4), 2 / 70),
        ((5, 5, 0, 5), 2 / 252),
        ((10, 10, 0, 10), 2 / 184756),
        ((3, 3, 3, 3), 1.0),
        ((1, 3, 2, 3), 1.0),
        ((8, 10, 2, 10), 0.0230),  # textbook value, two-sided
        ((7, 10, 3, 10), 0.1789),
        ((0, 0, 2, 3), 1.0),
        ((0, 0, 0, 0), 1.0),
    ],
)
def test_fisher_exact(table: tuple[int, int, int, int], p_value: float) -> None:
    assert fisher_exact(*table) == pytest.approx(p_value, abs=5e-4)
    a, n, b, m = table
    assert fisher_exact(b, m, a, n) == pytest.approx(p_value, abs=5e-4)  # symmetric


def test_fisher_needs_four_runs_a_side_to_show_anything() -> None:
    assert fisher_min_p(3, 3) == pytest.approx(0.1)
    assert fisher_min_p(4, 4) < 0.05
    assert fisher_min_p(3, 10) < 0.05
    assert fisher_min_p(2, 10) == pytest.approx(1 / 66)
    assert fisher_min_p(2, 2) == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="within"):
        fisher_exact(4, 3, 0, 3)


def test_sign_test() -> None:
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 0) == pytest.approx(0.0625)
    assert sign_test(6, 0) == pytest.approx(0.03125)
    assert sign_test(0, 6) == pytest.approx(0.03125)
    assert sign_test(9, 1) == pytest.approx(22 / 1024)
    assert sign_test(3, 3) == 1.0
    with pytest.raises(ValueError, match="negative"):
        sign_test(-1, 2)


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
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 2


def test_with_run_replaces_the_same_run_and_fills_the_header() -> None:
    results = EvalResults().with_run(record(status="infra_error"))
    results = results.with_run(record(model="qwen", context_window=32768))
    results = results.with_run(record(repeat=2, status="failed"))
    assert [(run.repeat, run.status) for run in results.runs] == [(1, "passed"), (2, "failed")]
    assert (results.model, results.context_window) == ("qwen", 32768)


def test_schema_version_1_files_are_still_read(tmp_path: Path) -> None:
    old = {
        "schema_version": 1,
        "model": "m",
        "runs": [
            {"task": "s/a", "suite": "s", "task_id": "a", "repeat": 1, "status": "passed"},
            {"task": "s/a", "suite": "s", "task_id": "a", "repeat": 2, "status": "error"},
        ],
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(old), encoding="utf-8")
    results = load_results(path)
    assert [run.status for run in results.runs] == ["passed", "infra_error"]
    assert results.schema_version == 2


def test_load_results_errors(tmp_path: Path) -> None:
    with pytest.raises(EvalError, match="no results file"):
        load_results(tmp_path)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvalError, match="cannot read"):
        load_results(bad)
    bad.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(EvalError, match="schema version 2"):
        load_results(bad)
    bad.write_text(json.dumps({"schema_version": 2, "runs": [{"task": 1}]}), encoding="utf-8")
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
        record("s/b", 1, "infra_error", error="SandboxError: docker is gone",
               end_reason="provider_unavailable", steps=50, output_tokens=9999),
        record("t/c", 1, loop_guard_triggers=1, parse_repairs=3, compactions=1, tool_denials=2,
               leftover_workspace="/tmp/atrox-eval-left"),
    ]  # fmt: skip
    return EvalResults(
        model="m", repeat=3, context_window=32768, atrox_version="1.2.3", runs=tuple(runs)
    )


def test_summarize_leaves_infra_errors_out_of_every_figure() -> None:
    summary = summarize(sample())
    assert [row.name for row in summary.tasks] == ["s/a", "s/b", "t/c"]
    assert [row.name for row in summary.suites] == ["suite s", "suite t"]
    a, b, _c = summary.tasks
    assert (a.runs, a.passes, a.infra_errors, a.unfinished) == (3, 2, 0, 1)
    assert a.rate == pytest.approx(2 / 3)
    assert (a.low, a.high) == pytest.approx(wilson_interval(2, 3))
    assert (a.steps, a.input_tokens, a.output_tokens, a.seconds) == (6, 200, 20, 4.0)
    assert a.first_token_s == 0.5
    assert (a.parse_failures, a.tool_errors) == (2, 1)
    # The infrastructure error is counted on its own and is in no rate or median.
    assert (b.runs, b.infra_errors, b.rate, b.steps, b.output_tokens) == (0, 1, None, None, None)
    suite = summary.suites[0]
    assert (suite.runs, suite.passes, suite.infra_errors, suite.output_tokens) == (3, 2, 1, 20)
    overall = summary.overall
    assert (overall.runs, overall.passes, overall.infra_errors) == (4, 3, 1)
    assert overall.rate == pytest.approx(3 / 4)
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
    horizon_at = next(i for i, line in enumerate(lines) if line.startswith("Long horizon"))
    table = [line for line in lines[:horizon_at] if line.startswith("|")]
    assert len(table) == 2 + 3 + 2 + 1
    assert len({len(line) for line in table}) == 1  # padded to one width
    assert table[0].rstrip(" |").endswith("infra err")
    row = next(line for line in table if line.startswith("| s/a"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[:8] == ["s/a", "2/3", "67%", "21-94%", "6", "200", "20", "4.0"]
    infra_row = next(line for line in table if line.startswith("| s/b"))
    infra_cells = [cell.strip() for cell in infra_row.strip("|").split("|")]
    assert (infra_cells[1], infra_cells[2], infra_cells[-1]) == ("0/0", "-", "1")
    # Failures and infrastructure errors are listed apart.
    failed_at = lines.index("Failed runs:")
    infra_at = next(i for i, line in enumerate(lines) if line.startswith("Infrastructure errors"))
    assert lines[failed_at + 1] == "- s/a #3 (turn: step_limit)"
    assert "--resume" in lines[infra_at]
    assert lines[infra_at + 1] == (
        "- s/b #1 (turn: provider_unavailable; SandboxError: docker is gone)"
    )
    assert lines[-2:] == ["Workspaces that could not be removed:", "- /tmp/atrox-eval-left"]
    assert text.endswith("\n")


def test_long_horizon_table_only_when_context_management_ran() -> None:
    short = EvalResults(runs=(record("s/a", 1, steps=3),))
    assert summarize_horizon(short) is None
    assert "Long horizon" not in format_summary(short)
    runs = (
        record("lh/a", 1, compactions=2, masks=1, cache_breaks=1, capped_outputs=4,
               spill_reads=3, rereads=5, reread_tokens=900, peak_prompt_tokens=38_000,
               facts_kept=["x", "y"], facts_lost=["z"], facts_unattempted=["w"]),
        record("lh/a", 2, "failed", compactions=1, compaction_failures=1, masks=2,
               reread_tokens=100, peak_prompt_tokens=41_000, facts_kept=["x"]),
        record("lh/a", 3, "infra_error", compactions=9, masks=9),
        record("p/b", 1),
    )  # fmt: skip
    rows = summarize_horizon(EvalResults(runs=runs))
    assert rows is not None
    by_name = {row.name: row for row in rows}
    a = by_name["lh/a"]
    assert (a.runs, a.compactions, a.compactions_per_run, a.compaction_failures) == (2, 3, 1.5, 1)
    assert (a.masks, a.cache_breaks, a.capped_outputs, a.spill_reads, a.rereads) == (3, 1, 4, 3, 5)
    assert (a.reread_tokens, a.peak_prompt_tokens, a.facts_kept, a.facts) == (500, 41_000, 3, 4)
    assert (by_name["p/b"].facts, by_name["p/b"].peak_prompt_tokens) == (0, None)
    assert [row.name for row in rows][-3:] == ["suite lh", "suite p", "overall"]
    text = format_summary(EvalResults(runs=runs))
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Long horizon"))
    table = [line for line in lines[start:] if line.startswith("|")]
    assert table[0].startswith("| task")
    assert table[0].rstrip(" |").endswith("facts kept")
    cells = [cell.strip() for cell in table[2].strip("|").split("|")]
    assert cells == [
        "lh/a",
        "2",
        "3",
        "1.5",
        "1",
        "3",
        "1",
        "4",
        "3",
        "5",
        "500",
        "41,000",
        "3/4 (+1 n/a)",
    ]
    p_cells = [cell.strip() for cell in table[3].strip("|").split("|")]
    assert (p_cells[0], p_cells[-2], p_cells[-1]) == ("p/b", "-", "-")


def test_format_summary_of_nothing() -> None:
    text = format_summary(EvalResults(finished_at="2026-01-01T00:00:00.000Z"))
    assert "model unknown" in text
    assert "NOT FINISHED" not in text
    assert "| overall |  0/0 |" in text
    assert "Failed runs" not in text


# --- the comparison -------------------------------------------------------------------


def runs(task: str, passes: int, total: int, **fields: object) -> list[object]:
    return [
        record(task, n, "passed" if n <= passes else "failed", **fields)
        for n in range(1, total + 1)
    ]


def compare(a: list[object], b: list[object], **header: object) -> tuple[dict[str, list[str]], str]:
    text = format_comparison(
        EvalResults(runs=tuple(a)),  # type: ignore[arg-type]
        EvalResults(runs=tuple(b), **header),  # type: ignore[arg-type]
        label_a="old",
        label_b="new",
    )
    rows = {
        cells[0]: cells[1:]
        for line in text.splitlines()
        if line.startswith("|")
        for cells in [[cell.strip() for cell in line.strip("|").split("|")]]
    }
    return rows, text


def test_three_runs_a_side_are_insufficient_not_noise() -> None:
    # Regression: 3/3 -> 0/3 used to be reported as "within noise".
    rows, text = compare(runs("s/a", 3, 3), runs("s/a", 0, 3))
    assert rows["s/a"][:6] == [
        "3/3",
        "0/3",
        "100% -> 0%",
        "-100 pt",
        "0.100",
        "insufficient samples",
    ]
    assert "within noise" not in text
    # One task is also too few for the paired test of the suite and overall rows.
    assert rows["suite s (1 common task)"][5] == "insufficient samples"
    assert rows["overall (1 common task)"][:4] == ["3/3", "0/3", "100% -> 0%", "-100 pt"]


def test_enough_runs_give_a_tested_verdict_per_task() -> None:
    a = [*runs("s/up", 0, 5), *runs("s/down", 5, 5), *runs("s/same", 4, 5), *runs("s/bit", 3, 5)]
    b = [
        *runs("s/up", 5, 5, output_tokens=50, duration_s=1.5),
        *runs("s/down", 0, 5),
        *runs("s/same", 4, 5),
        *runs("s/bit", 5, 5),
    ]
    rows, _ = compare(a, b)
    assert rows["s/up"] == ["0/5", "5/5", "0% -> 100%", "+100 pt", "0.008", "better",
                            "0 -> 50", "0.0 -> 1.5"]  # fmt: skip
    assert rows["s/down"][3:6] == ["-100 pt", "0.008", "worse"]
    assert rows["s/same"][3:6] == ["+0 pt", "1.000", "no significant difference"]
    assert rows["s/bit"][3:6] == ["+40 pt", "0.444", "no significant difference"]


def test_suite_and_overall_use_only_the_tasks_both_runs_have() -> None:
    # Regression: A with two tasks against B with one of them printed "6/6 -> 0/3 worse".
    a = [*runs("s/a", 3, 3), *runs("s/gone", 3, 3)]
    b = [*runs("s/a", 3, 3), *runs("t/new", 0, 3)]
    rows, text = compare(a, b)
    assert rows["s/gone"][:6] == ["3/3", "-", "100% -> -", "-", "-", "only in A"]
    assert rows["t/new"][:6] == ["-", "0/3", "- -> 0%", "-", "-", "only in B"]
    assert rows["suite s (1 common task)"][:4] == ["3/3", "3/3", "100% -> 100%", "+0 pt"]
    empty = rows["suite t (0 common tasks)"]
    assert empty[:6] == ["-", "-", "- -> -", "-", "-", "insufficient samples"]
    assert rows["overall (1 common task)"][:2] == ["3/3", "3/3"]
    assert (
        "Left out of the suite and overall rows (2, not judged in both runs): s/gone, t/new" in text
    )


def test_task_with_only_infra_errors_on_one_side_is_not_common() -> None:
    a = [*runs("s/a", 2, 3), *runs("s/b", 3, 3)]
    b = [*runs("s/a", 3, 3), record("s/b", 1, "infra_error")]
    rows, text = compare(a, b)
    assert rows["s/b"][:6] == ["3/3", "0/0", "100% -> -", "-", "-", "insufficient samples"]
    assert rows["overall (1 common task)"][:2] == ["2/3", "3/3"]
    assert "s/b" in text.splitlines()[-1]


def test_paired_test_over_tasks_decides_suite_and_overall() -> None:
    tasks = [f"s/t{n}" for n in range(1, 8)]
    a = [run for task in tasks for run in runs(task, 1, 3)]
    better = [run for task in tasks for run in runs(task, 2, 3)]
    rows, _ = compare(a, better)
    # No single task can show anything with 3 runs, but seven moving the same way do.
    assert all(rows[task][5] == "insufficient samples" for task in tasks)
    assert rows["overall (7 common tasks)"] == ["7/21", "14/21", "33% -> 67%", "+33 pt", "0.016",
                                                "better", "-", "-"]  # fmt: skip
    worse, _ = compare(better, a)
    assert worse["suite s (7 common tasks)"][4:6] == ["0.016", "worse"]
    mixed = [run for n, task in enumerate(tasks) for run in runs(task, 2 if n % 2 else 0, 3)]
    rows, _ = compare(a, mixed)
    assert rows["overall (7 common tasks)"][5] == "no significant difference"
    same, _ = compare(a, a)
    assert same["overall (7 common tasks)"][4:6] == ["1.000", "no significant difference"]
    five = [run for task in tasks[:5] for run in runs(task, 3, 3)]
    rows, _ = compare([run for task in tasks[:5] for run in runs(task, 0, 3)], five)
    assert rows["overall (5 common tasks)"][5] == "insufficient samples"


def test_differences_in_setup_are_pointed_out() -> None:
    _, text = compare(runs("s/a", 1, 1), runs("s/a", 1, 1))
    assert "not made the same way" not in text
    assert text.startswith("A: old (")
    _, text = compare(
        runs("s/a", 1, 1), runs("s/a", 1, 1), model="other", mode="replay", atrox_version="9"
    )
    assert "The two runs were not made the same way:" in text
    assert "- model differs: None (A), other (B)" in text
    assert "- mode differs: sandbox (A), replay (B)" in text
    assert "- atrox version differs:  (A), 9 (B)" in text
