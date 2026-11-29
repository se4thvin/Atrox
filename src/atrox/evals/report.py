"""Summaries of evaluation results: the table of one run and the comparison of two.

The tables are GitHub-flavoured Markdown with padded columns, so the same text
reads well in a terminal and can be pasted into a pull request.

Pass rates count *judged* runs only (``passed`` or ``failed`` by ``verify.sh``);
runs with status ``error`` are listed in their own column. Token, step and time
figures are medians over the judged runs; the failure-path counters (tool errors,
parse failures, repairs, loop-guard triggers, compactions, denials) are sums.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from atrox.evals.results import EvalResults, RunRecord
from atrox.evals.stats import median, wilson_interval

__all__ = [
    "OVERALL",
    "Summary",
    "SummaryRow",
    "format_comparison",
    "format_summary",
    "summarize",
]

OVERALL: Final[str] = "overall"
_MS_PER_SECOND: Final[int] = 1000
_DASH: Final[str] = "-"


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """The figures of one task, one suite or the whole run.

    Attributes:
        name: The task key, ``suite <name>`` or ``overall``.
        runs: Judged runs.
        passes: Runs that passed.
        errors: Runs that could not be judged.
        rate: ``passes / runs``; ``None`` without judged runs.
        low: Lower end of the Wilson 95% interval of the pass rate.
        high: Upper end of it.
        steps: Median model requests per run.
        input_tokens: Median prompt tokens per run (summed over its requests).
        output_tokens: Median generated tokens per run.
        seconds: Median wall-clock seconds of the agent's turn.
        first_token_s: Median seconds to the first token.
        unfinished: Runs whose turn did not end with ``completed``.
        tool_errors: Tool calls that returned an error.
        parse_failures: Tool calls whose arguments could not be parsed.
        parse_repairs: Tool calls that parsed only after repair.
        loop_guards: Times the loop guard fired.
        compactions: Compactions completed.
        denials: Tool calls refused.
    """

    name: str
    runs: int
    passes: int
    errors: int
    rate: float | None
    low: float
    high: float
    steps: float | None
    input_tokens: float | None
    output_tokens: float | None
    seconds: float | None
    first_token_s: float | None
    unfinished: int
    tool_errors: int
    parse_failures: int
    parse_repairs: int
    loop_guards: int
    compactions: int
    denials: int


@dataclass(frozen=True, slots=True)
class Summary:
    """The summary of one evaluation run.

    Attributes:
        tasks: One row per task, ordered by task key.
        suites: One row per suite, ordered by name.
        overall: The row over every run.
    """

    tasks: tuple[SummaryRow, ...]
    suites: tuple[SummaryRow, ...]
    overall: SummaryRow


def _row(name: str, records: Sequence[RunRecord]) -> SummaryRow:
    judged = [record for record in records if record.judged]
    passes = sum(record.passed for record in judged)
    low, high = wilson_interval(passes, len(judged))
    first_token = median(record.time_to_first_token_ms for record in judged)
    return SummaryRow(
        name=name,
        runs=len(judged),
        passes=passes,
        errors=len(records) - len(judged),
        rate=passes / len(judged) if judged else None,
        low=low,
        high=high,
        steps=median(record.steps for record in judged),
        input_tokens=median(record.input_tokens for record in judged),
        output_tokens=median(record.output_tokens for record in judged),
        seconds=median(record.duration_s for record in judged),
        first_token_s=first_token / _MS_PER_SECOND if first_token is not None else None,
        unfinished=sum(record.end_reason != "completed" for record in judged),
        tool_errors=sum(record.tool_errors for record in judged),
        parse_failures=sum(record.parse_failures for record in judged),
        parse_repairs=sum(record.parse_repairs for record in judged),
        loop_guards=sum(record.loop_guard_triggers for record in judged),
        compactions=sum(record.compactions for record in judged),
        denials=sum(record.tool_denials for record in judged),
    )


def _grouped(
    records: Iterable[RunRecord], key: Callable[[RunRecord], str]
) -> dict[str, list[RunRecord]]:
    groups: dict[str, list[RunRecord]] = {}
    for record in records:
        groups.setdefault(key(record), []).append(record)
    return dict(sorted(groups.items()))


def summarize(results: EvalResults) -> Summary:
    """Compute the per-task, per-suite and overall rows of ``results``."""
    runs = results.runs
    return Summary(
        tasks=tuple(_row(n, group) for n, group in _grouped(runs, lambda r: r.task).items()),
        suites=tuple(
            _row(f"suite {n}", group) for n, group in _grouped(runs, lambda r: r.suite).items()
        ),
        overall=_row(OVERALL, runs),
    )


# --- formatting -----------------------------------------------------------------------


def _number(value: float | None, digits: int = 0) -> str:
    if value is None:
        return _DASH
    return f"{value:,.{digits}f}"


def _percent(value: float | None) -> str:
    return _DASH if value is None else f"{value * 100:.0f}%"


def _interval(row: SummaryRow) -> str:
    if not row.runs:
        return _DASH
    return f"{row.low * 100:.0f}-{row.high * 100:.0f}%"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a Markdown table; the first column is left-aligned, the others right."""
    widths = [max(len(header[i]), *(len(row[i]) for row in rows)) for i in range(len(header))]

    def line(cells: Sequence[str]) -> str:
        padded = [
            cell.ljust(widths[i]) if i == 0 else cell.rjust(widths[i])
            for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    rule = [("-" * (widths[i] - 1) + (":" if i else "-")) for i in range(len(header))]
    return "\n".join([line(header), "| " + " | ".join(rule) + " |", *(line(row) for row in rows)])


_SUMMARY_HEADER: Final[tuple[str, ...]] = (
    "task",
    "pass",
    "rate",
    "95% CI",
    "steps",
    "tok in",
    "tok out",
    "time s",
    "ttft s",
    "unfinished",
    "tool err",
    "parse fail",
    "repaired",
    "loop guard",
    "compact",
    "denied",
    "errors",
)


def _summary_cells(row: SummaryRow) -> list[str]:
    return [
        row.name,
        f"{row.passes}/{row.runs}",
        _percent(row.rate),
        _interval(row),
        _number(row.steps, 1 if row.steps is not None and row.steps % 1 else 0),
        _number(row.input_tokens),
        _number(row.output_tokens),
        _number(row.seconds, 1),
        _number(row.first_token_s, 1),
        str(row.unfinished),
        str(row.tool_errors),
        str(row.parse_failures),
        str(row.parse_repairs),
        str(row.loop_guards),
        str(row.compactions),
        str(row.denials),
        str(row.errors),
    ]


def _heading(results: EvalResults) -> str:
    parts = [
        f"model {results.model or 'unknown'}",
        f"mode {results.mode}",
        f"repeat {results.repeat}",
        f"{len(results.runs)} runs",
    ]
    if results.context_window is not None:
        parts.append(f"context {results.context_window:,} tokens")
    if results.atrox_version:
        parts.append(f"atrox {results.atrox_version}")
    if results.finished_at is None:
        parts.append("NOT FINISHED")
    return ", ".join(parts)


def format_summary(results: EvalResults) -> str:
    """Return the summary table of ``results`` as text ending in a newline.

    One row per task, then one per suite and the overall row. ``pass`` is passes
    over judged runs, ``95% CI`` the Wilson interval of the pass rate; ``steps``,
    ``tok in``, ``tok out``, ``time s`` and ``ttft s`` are medians per run; the
    remaining columns are sums.
    """
    summary = summarize(results)
    rows = [_summary_cells(row) for row in (*summary.tasks, *summary.suites, summary.overall)]
    failed = [
        f"- {record.task} #{record.repeat}: {record.status}"
        f" (turn: {record.end_reason or 'not run'}"
        + (f"; {record.error}" if record.error else "")
        + ")"
        for record in sorted(results.runs, key=lambda r: (r.task, r.repeat))
        if not record.passed
    ]
    text = f"{_heading(results)}\n\n{_table(_SUMMARY_HEADER, rows)}\n"
    if failed:
        text += "\nRuns that did not pass:\n" + "\n".join(failed) + "\n"
    return text


def _delta(before: float | None, after: float | None, digits: int = 0) -> str:
    return f"{_number(before, digits)} -> {_number(after, digits)}"


def _verdict(a: SummaryRow | None, b: SummaryRow | None) -> str:
    """Say whether two pass rates differ beyond their confidence intervals."""
    if a is None or b is None or not a.runs or not b.runs:
        return "only in A" if b is None else "only in B" if a is None else _DASH
    if b.low > a.high:
        return "better"
    if b.high < a.low:
        return "worse"
    return "within noise"


def format_comparison(a: EvalResults, b: EvalResults, *, label_a: str, label_b: str) -> str:
    """Return a table comparing two evaluation runs, task by task, ending in a newline.

    ``verdict`` is ``better`` or ``worse`` only when the Wilson 95% intervals of the
    two pass rates do not overlap; anything else is ``within noise``.
    """
    first, second = summarize(a), summarize(b)
    rows_a = {row.name: row for row in (*first.tasks, *first.suites, first.overall)}
    rows_b = {row.name: row for row in (*second.tasks, *second.suites, second.overall)}
    order = [
        *sorted({r.name for r in first.tasks} | {r.name for r in second.tasks}),
        *sorted({r.name for r in first.suites} | {r.name for r in second.suites}),
        OVERALL,
    ]
    rows: list[list[str]] = []
    for name in order:
        row_a, row_b = rows_a.get(name), rows_b.get(name)
        rate_a = row_a.rate if row_a is not None else None
        rate_b = row_b.rate if row_b is not None else None
        change = (
            f"{(rate_b - rate_a) * 100:+.0f} pt"
            if rate_a is not None and rate_b is not None
            else _DASH
        )
        rows.append(
            [
                name,
                f"{row_a.passes}/{row_a.runs}" if row_a is not None else _DASH,
                f"{row_b.passes}/{row_b.runs}" if row_b is not None else _DASH,
                f"{_percent(rate_a)} -> {_percent(rate_b)}",
                change,
                _verdict(row_a, row_b),
                _delta(
                    row_a.output_tokens if row_a is not None else None,
                    row_b.output_tokens if row_b is not None else None,
                ),
                _delta(
                    row_a.seconds if row_a is not None else None,
                    row_b.seconds if row_b is not None else None,
                    1,
                ),
            ]
        )
    header = ("task", "A pass", "B pass", "rate", "change", "verdict", "tok out", "time s")
    return f"A: {label_a} ({_heading(a)})\nB: {label_b} ({_heading(b)})\n\n{_table(header, rows)}\n"
