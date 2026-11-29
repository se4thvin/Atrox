"""Summaries of evaluation results: the table of one run and the comparison of two.

The tables are GitHub-flavoured Markdown with padded columns, so the same text
reads well in a terminal and can be pasted into a pull request.

Pass rates count *judged* runs only (``passed`` or ``failed`` by ``verify.sh``);
runs with status ``infra_error`` are counted in their own column and listed below
the table. Token, step and time
figures are medians over the judged runs; the failure-path counters (tool errors,
parse failures, repairs, loop-guard triggers, compactions, denials) are sums.
Runs that masked, compacted or reported facts get a second table with the
long-horizon figures (``atrox.evals.horizon``).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from atrox.evals.results import EvalResults, RunRecord
from atrox.evals.stats import (
    ALPHA,
    fisher_exact,
    fisher_min_p,
    median,
    sign_test,
    wilson_interval,
)

__all__ = [
    "INSUFFICIENT",
    "NO_DIFFERENCE",
    "OVERALL",
    "HorizonRow",
    "Summary",
    "SummaryRow",
    "format_comparison",
    "format_summary",
    "summarize",
    "summarize_horizon",
]

OVERALL: Final[str] = "overall"
INSUFFICIENT: Final[str] = "insufficient samples"
"""Verdict of a comparison whose run counts could not show any difference."""
NO_DIFFERENCE: Final[str] = "no significant difference"
_SMALLEST_P: Final[float] = 0.001
_MS_PER_SECOND: Final[int] = 1000
_DASH: Final[str] = "-"


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """The figures of one task, one suite or the whole run.

    Attributes:
        name: The task key, ``suite <name>`` or ``overall``.
        runs: Judged runs.
        passes: Runs that passed.
        infra_errors: Runs the infrastructure kept from being judged; not attempts.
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
    infra_errors: int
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
        infra_errors=len(records) - len(judged),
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


@dataclass(frozen=True, slots=True)
class HorizonRow:
    """The long-horizon figures of one task, one suite or the whole run (judged runs).

    Attributes:
        name: As in :class:`SummaryRow`.
        runs: Judged runs.
        compactions: Compactions completed, summed.
        compactions_per_run: Median compactions per run.
        compaction_failures: Failed compactions, summed.
        masks: Maskings of old tool results, summed.
        cache_breaks: Unexplained prompt-cache breaks, summed.
        capped_outputs: Tool results cut by the tier-0 cap, summed.
        spill_reads: Tool calls that read the spill directory, summed.
        rereads: Re-reads of a file range read before, summed.
        reread_tokens: Median estimated tokens re-read per run.
        peak_prompt_tokens: The largest prompt of one request in any run.
        facts_kept: Facts reported kept, summed.
        facts: Facts reported kept or lost, summed.
        facts_unattempted: Facts reported ``n/a`` (never attempted), summed.
    """

    name: str
    runs: int
    compactions: int
    compactions_per_run: float | None
    compaction_failures: int
    masks: int
    cache_breaks: int
    capped_outputs: int
    spill_reads: int
    rereads: int
    reread_tokens: float | None
    peak_prompt_tokens: int | None
    facts_kept: int
    facts: int
    facts_unattempted: int


def _horizon_row(name: str, records: Sequence[RunRecord]) -> HorizonRow:
    judged = [record for record in records if record.judged]
    peaks = [r.peak_prompt_tokens for r in judged if r.peak_prompt_tokens is not None]
    return HorizonRow(
        name=name,
        runs=len(judged),
        compactions=sum(r.compactions for r in judged),
        compactions_per_run=median(r.compactions for r in judged),
        compaction_failures=sum(r.compaction_failures for r in judged),
        masks=sum(r.masks for r in judged),
        cache_breaks=sum(r.cache_breaks for r in judged),
        capped_outputs=sum(r.capped_outputs for r in judged),
        spill_reads=sum(r.spill_reads for r in judged),
        rereads=sum(r.rereads for r in judged),
        reread_tokens=median(r.reread_tokens for r in judged),
        peak_prompt_tokens=max(peaks) if peaks else None,
        facts_kept=sum(len(r.facts_kept) for r in judged),
        facts=sum(len(r.facts_kept) + len(r.facts_lost) for r in judged),
        facts_unattempted=sum(len(r.facts_unattempted) for r in judged),
    )


def _long_horizon(record: RunRecord) -> bool:
    return bool(
        record.masks
        or record.compactions
        or record.compaction_failures
        or record.facts_kept
        or record.facts_lost
        or record.facts_unattempted
    )


def summarize_horizon(results: EvalResults) -> tuple[HorizonRow, ...] | None:
    """Return the long-horizon rows (tasks, suites, overall) of ``results``.

    ``None`` if no judged run masked, compacted or reported facts: the figures say
    nothing about runs that fit in one context window.
    """
    runs = results.runs
    if not any(_long_horizon(record) for record in runs if record.judged):
        return None
    return (
        *(_horizon_row(n, group) for n, group in _grouped(runs, lambda r: r.task).items()),
        *(
            _horizon_row(f"suite {n}", group)
            for n, group in _grouped(runs, lambda r: r.suite).items()
        ),
        _horizon_row(OVERALL, runs),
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
    "infra err",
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
        str(row.infra_errors),
    ]


_HORIZON_HEADER: Final[tuple[str, ...]] = (
    "task",
    "runs",
    "compact",
    "per run",
    "compact fail",
    "masks",
    "cache breaks",
    "capped",
    "spill reads",
    "re-reads",
    "re-read tok",
    "peak prompt",
    "facts kept",
)


def _horizon_cells(row: HorizonRow) -> list[str]:
    per_run = row.compactions_per_run
    return [
        row.name,
        str(row.runs),
        str(row.compactions),
        _number(per_run, 1 if per_run is not None and per_run % 1 else 0),
        str(row.compaction_failures),
        str(row.masks),
        str(row.cache_breaks),
        str(row.capped_outputs),
        str(row.spill_reads),
        str(row.rereads),
        _number(row.reread_tokens),
        _number(row.peak_prompt_tokens),
        _facts_cell(row),
    ]


def _facts_cell(row: HorizonRow) -> str:
    if not row.facts and not row.facts_unattempted:
        return _DASH
    cell = f"{row.facts_kept}/{row.facts}" if row.facts else _DASH
    return f"{cell} (+{row.facts_unattempted} n/a)" if row.facts_unattempted else cell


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
    remaining columns are sums, and ``infra err`` counts the runs that were not
    attempts. If any judged run masked, compacted or reported facts, the
    long-horizon table (:func:`summarize_horizon`) follows. Failed runs,
    infrastructure errors and workspaces that could not be removed are listed
    below the tables.
    """
    summary = summarize(results)
    rows = [_summary_cells(row) for row in (*summary.tasks, *summary.suites, summary.overall)]
    ordered = sorted(results.runs, key=lambda r: (r.task, r.repeat))

    def lines(status: str) -> list[str]:
        return [
            f"- {record.task} #{record.repeat} (turn: {record.end_reason or 'not run'}"
            + (f"; {record.error}" if record.error else "")
            + ")"
            for record in ordered
            if record.status == status
        ]

    text = f"{_heading(results)}\n\n{_table(_SUMMARY_HEADER, rows)}\n"
    horizon = summarize_horizon(results)
    if horizon is not None:
        text += (
            "\nLong horizon (sums over judged runs; `per run` and `re-read tok` are medians, "
            "`peak prompt` is the largest prompt of one request, `facts kept` counts "
            "retention facts kept over kept or lost, from verify.sh; `n/a` were never "
            "attempted):\n\n"
            + _table(_HORIZON_HEADER, [_horizon_cells(row) for row in horizon])
            + "\n"
        )
    failed, infra = lines("failed"), lines("infra_error")
    if failed:
        text += "\nFailed runs:\n" + "\n".join(failed) + "\n"
    if infra:
        text += (
            "\nInfrastructure errors (not attempts: left out of the pass rates; "
            "`eval run --resume` makes them again):\n" + "\n".join(infra) + "\n"
        )
    leftovers = [r.leftover_workspace for r in ordered if r.leftover_workspace]
    if leftovers:
        text += "\nWorkspaces that could not be removed:\n"
        text += "\n".join(f"- {path}" for path in leftovers) + "\n"
    return text


def _delta(before: float | None, after: float | None, digits: int = 0) -> str:
    return f"{_number(before, digits)} -> {_number(after, digits)}"


def _direction(up: bool, down: bool, p_value: float, min_p: float) -> str:
    """Return the verdict for a difference with this p-value."""
    if min_p >= ALPHA:
        return INSUFFICIENT
    if p_value < ALPHA and (up or down):
        return "better" if up else "worse"
    return NO_DIFFERENCE


def _p(value: float) -> str:
    return "<0.001" if value < _SMALLEST_P else f"{value:.3f}"


def _task_cells(a: SummaryRow | None, b: SummaryRow | None) -> list[str]:
    """Return ``A pass``, ``B pass``, ``rate``, ``change``, ``p`` and ``verdict`` of a task."""
    if a is None or b is None:
        if b is not None:
            shown = f"{b.passes}/{b.runs}"
            return [_DASH, shown, f"- -> {_percent(b.rate)}", _DASH, _DASH, "only in B"]
        shown = f"{a.passes}/{a.runs}" if a is not None else _DASH
        rate = _percent(a.rate) if a is not None else _DASH
        return [shown, _DASH, f"{rate} -> -", _DASH, _DASH, "only in A"]
    cells = [
        f"{a.passes}/{a.runs}",
        f"{b.passes}/{b.runs}",
        f"{_percent(a.rate)} -> {_percent(b.rate)}",
    ]
    if a.rate is None or b.rate is None:
        return [*cells, _DASH, _DASH, INSUFFICIENT]
    p_value = fisher_exact(a.passes, a.runs, b.passes, b.runs)
    verdict = _direction(b.rate > a.rate, b.rate < a.rate, p_value, fisher_min_p(a.runs, b.runs))
    return [*cells, f"{(b.rate - a.rate) * 100:+.0f} pt", _p(p_value), verdict]


def _group_cells(pairs: Sequence[tuple[SummaryRow, SummaryRow]]) -> list[str]:
    """Return the cells of a suite or overall row over the tasks both runs judged.

    The pass counts are pooled over those tasks; the verdict is a paired sign test
    over them (a task counts as up or down by its pass rate, ties are left out).
    """
    if not pairs:
        return [_DASH, _DASH, "- -> -", _DASH, _DASH, INSUFFICIENT]
    passes_a, runs_a = sum(a.passes for a, _ in pairs), sum(a.runs for a, _ in pairs)
    passes_b, runs_b = sum(b.passes for _, b in pairs), sum(b.runs for _, b in pairs)
    rate_a, rate_b = passes_a / runs_a, passes_b / runs_b
    wins = sum(1 for a, b in pairs if (b.rate or 0.0) > (a.rate or 0.0))
    losses = sum(1 for a, b in pairs if (b.rate or 0.0) < (a.rate or 0.0))
    p_value = sign_test(wins, losses)
    verdict = _direction(wins > losses, losses > wins, p_value, sign_test(len(pairs), 0))
    return [
        f"{passes_a}/{runs_a}",
        f"{passes_b}/{runs_b}",
        f"{_percent(rate_a)} -> {_percent(rate_b)}",
        f"{(rate_b - rate_a) * 100:+.0f} pt",
        _p(p_value),
        verdict,
    ]


def _medians(a: SummaryRow | None, b: SummaryRow | None) -> list[str]:
    return [
        _delta(a.output_tokens if a else None, b.output_tokens if b else None),
        _delta(a.seconds if a else None, b.seconds if b else None, 1),
    ]


def _setup_differences(a: EvalResults, b: EvalResults) -> list[str]:
    """Return one line per setting in which the two runs differ."""
    fields = (
        ("model", a.model, b.model),
        ("mode", a.mode, b.mode),
        ("atrox version", a.atrox_version, b.atrox_version),
        ("context window", a.context_window, b.context_window),
        ("sandbox", a.sandbox, b.sandbox),
    )
    return [
        f"- {name} differs: {first} (A), {second} (B)"
        for name, first, second in fields
        if first != second
    ]


def format_comparison(a: EvalResults, b: EvalResults, *, label_a: str, label_b: str) -> str:
    """Return a table comparing two evaluation runs, task by task, ending in a newline.

    Per task, ``p`` is the two-sided p-value of Fisher's exact test on the two pass
    counts, and ``verdict`` is ``better`` or ``worse`` when it is below 0.05,
    ``no significant difference`` when it is not, and ``insufficient samples``
    when the run counts are so small that no outcome could have been significant
    (3 runs against 3, for example: the most extreme result has p = 0.1).

    The suite and overall rows cover only the tasks both runs judged, so the two
    sides are the same set of tasks. Their pass counts are pooled over those
    tasks and their verdict is a paired sign test over them: each task counts as
    up or down by its pass rate. It needs at least six tasks to be able to reach
    0.05. Tasks that only one run has are listed and left out.

    Differences in model, mode, version, context window or sandbox between the two
    runs are pointed out above the table.
    """
    first, second = summarize(a), summarize(b)
    tasks_a = {row.name: row for row in first.tasks}
    tasks_b = {row.name: row for row in second.tasks}
    names = sorted(tasks_a.keys() | tasks_b.keys())
    common = [
        name
        for name in names
        if name in tasks_a and name in tasks_b and tasks_a[name].runs and tasks_b[name].runs
    ]
    rows: list[list[str]] = [
        [
            name,
            *_task_cells(tasks_a.get(name), tasks_b.get(name)),
            *_medians(tasks_a.get(name), tasks_b.get(name)),
        ]
        for name in names
    ]
    suites = sorted({name.split("/", 1)[0] for name in names})
    groups = [
        (f"suite {suite}", [name for name in common if name.split("/", 1)[0] == suite])
        for suite in suites
    ]
    for label, members in (*groups, (OVERALL, common)):
        pairs = [(tasks_a[name], tasks_b[name]) for name in members]
        noun = "task" if len(members) == 1 else "tasks"
        rows.append([f"{label} ({len(members)} common {noun})", *_group_cells(pairs), _DASH, _DASH])
    header = ("task", "A pass", "B pass", "rate", "change", "p", "verdict", "tok out", "time s")
    text = f"A: {label_a} ({_heading(a)})\nB: {label_b} ({_heading(b)})\n"
    differences = _setup_differences(a, b)
    if differences:
        text += "\nThe two runs were not made the same way:\n" + "\n".join(differences) + "\n"
    text += f"\n{_table(header, rows)}\n"
    left_out = [name for name in names if name not in common]
    if left_out:
        text += (
            f"\nLeft out of the suite and overall rows ({len(left_out)}, not judged in both "
            f"runs): {', '.join(left_out)}\n"
        )
    return text
