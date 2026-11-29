"""Reading a Harbor job directory: one row per trial, and the summary table.

Harbor writes ``<jobs dir>/<job name>/<trial>/result.json`` for every trial. Only
the fields used here are read, and a missing field is treated as unknown, so a
newer Harbor that adds fields does not break the summary.

Verdicts, in the spirit of ``atrox eval run`` (an infrastructure failure is not an
attempt):

* ``passed``: the verifier ran and the reward is 1 or more;
* ``infra_error``: ATROX's turn ended because the model server could not be
  reached (``provider_unavailable``), or with an ``error`` before the first model
  request (the container could not be probed, the session did not start): the
  agent never had its chance, whatever the verifier then said. Also: no reward for
  any reason but an agent timeout (the environment did not build, the verifier
  crashed ...). Left out of the pass rate;
* ``failed``: the verifier ran and the reward is below 1, or the agent ran out of
  time (``AgentTimeoutError``) and there is no reward.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Literal

from atrox.evals.errors import EvalError
from atrox.evals.stats import wilson_interval
from atrox.evals.tbench.subset import short_name

__all__ = [
    "TRIAL_RESULT_FILE",
    "TrialRow",
    "TrialStatus",
    "format_tbench_summary",
    "load_trials",
    "trial_row",
]

TRIAL_RESULT_FILE: Final[str] = "result.json"
_AGENT_TIMEOUT: Final[str] = "AgentTimeoutError"
_END_UNAVAILABLE: Final[str] = "provider_unavailable"
_END_ERROR: Final[str] = "error"
_PASS_REWARD: Final[float] = 1.0
_PERCENT: Final[int] = 100

TrialStatus = Literal["passed", "failed", "infra_error"]


@dataclass(frozen=True, slots=True)
class TrialRow:
    """One trial of a Harbor job.

    Attributes:
        task: The task's short name (``fix-git``).
        trial: Harbor's trial name.
        status: See the module docstring.
        reward: The verifier's reward, if it ran.
        exception: The type of the exception that ended the trial, if any.
        input_tokens: Prompt tokens the agent used (cached ones included).
        cached_tokens: Prompt tokens served from the cache.
        output_tokens: Tokens the model generated.
        agent_s: Seconds the agent ran.
        total_s: Seconds the whole trial took (build, agent, verifier).
        end_reason: How ATROX's turn ended (from the agent's metadata).
        steps: Model requests ATROX made.
    """

    task: str
    trial: str
    status: TrialStatus
    reward: float | None = None
    exception: str | None = None
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    agent_s: float | None = None
    total_s: float | None = None
    end_reason: str | None = None
    steps: int | None = None


def trial_row(data: Mapping[str, Any]) -> TrialRow:
    """Return the row of one trial's ``result.json`` (already parsed)."""
    verifier = _mapping(data.get("verifier_result"))
    rewards = _mapping(verifier.get("rewards"))
    reward = rewards.get("reward")
    reward = float(reward) if isinstance(reward, int | float) else None
    exception = _mapping(data.get("exception_info")).get("exception_type")
    exception = exception if isinstance(exception, str) else None
    agent = _mapping(data.get("agent_result"))
    metadata = _mapping(agent.get("metadata"))
    execution = _mapping(data.get("agent_execution"))
    end_reason = metadata.get("end_reason")
    steps = metadata.get("steps")
    infra_turn = end_reason == _END_UNAVAILABLE or (end_reason == _END_ERROR and not steps)
    status: TrialStatus
    if reward is not None and reward >= _PASS_REWARD:
        status = "passed"
    elif infra_turn:
        status = "infra_error"
    elif reward is not None or exception == _AGENT_TIMEOUT:
        status = "failed"
    else:
        status = "infra_error"
    return TrialRow(
        task=short_name(str(data.get("task_name") or data.get("trial_name") or "?")),
        trial=str(data.get("trial_name") or "?"),
        status=status,
        reward=reward,
        exception=exception,
        input_tokens=_int(agent.get("n_input_tokens")),
        cached_tokens=_int(agent.get("n_cache_tokens")),
        output_tokens=_int(agent.get("n_output_tokens")),
        agent_s=_seconds(execution.get("started_at"), execution.get("finished_at")),
        total_s=_seconds(data.get("started_at"), data.get("finished_at")),
        end_reason=end_reason if isinstance(end_reason, str) else None,
        steps=steps if isinstance(steps, int) else None,
    )


def load_trials(job_dir: Path) -> tuple[TrialRow, ...]:
    """Return the rows of every trial under ``job_dir``, ordered by task and trial.

    Raises:
        EvalError: If ``job_dir`` is not a directory or a result file is not JSON.
    """
    if not job_dir.is_dir():
        raise EvalError(f"no Harbor job directory at {job_dir}")
    rows: list[TrialRow] = []
    for path in sorted(job_dir.glob(f"*/{TRIAL_RESULT_FILE}")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EvalError(f"cannot read {path}: {exc}") from exc
        if isinstance(data, dict):
            rows.append(trial_row(data))
    return tuple(sorted(rows, key=lambda row: (row.task, row.trial)))


def format_tbench_summary(rows: Sequence[TrialRow], *, title: str) -> str:
    """Return the Markdown summary: totals with a Wilson interval, then one line per trial."""
    judged = [row for row in rows if row.status != "infra_error"]
    passes = sum(1 for row in judged if row.status == "passed")
    low, high = wilson_interval(passes, len(judged))
    rate = f"{passes}/{len(judged)}" + (
        f" = {_pct(passes / len(judged))} (95% CI {_pct(low)}-{_pct(high)})" if judged else ""
    )
    lines = [
        f"# {title}",
        "",
        f"- pass rate: {rate}",
        f"- infrastructure errors (not counted): {len(rows) - len(judged)}",
        f"- tokens: {sum(r.input_tokens for r in rows):,} in "
        f"({sum(r.cached_tokens for r in rows):,} cached), "
        f"{sum(r.output_tokens for r in rows):,} out",
        f"- agent time: {_total(r.agent_s for r in rows)}; "
        f"trial time: {_total(r.total_s for r in rows)}",
        "",
        "| task | status | reward | turn end | steps | tokens in | tokens out | agent s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    lines.extend(
        f"| {row.task} | {row.status}"
        + (f" ({row.exception})" if row.exception else "")
        + f" | {_text(row.reward)} | {row.end_reason or '-'} | {_text(row.steps)}"
        f" | {row.input_tokens:,} | {row.output_tokens:,} | {_text(row.agent_s, '.0f')} |"
        for row in rows
    )
    return "\n".join(lines) + "\n"


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _seconds(start: object, end: object) -> float | None:
    """Return the seconds between two ISO timestamps, or ``None`` if either is missing."""
    if not isinstance(start, str) or not isinstance(end, str):
        return None
    try:
        delta = datetime.fromisoformat(end) - datetime.fromisoformat(start)
    except (TypeError, ValueError):
        return None
    return max(0.0, delta.total_seconds())


def _pct(value: float) -> str:
    return f"{value * _PERCENT:.0f}%"


def _total(values: Iterable[float | None]) -> str:
    known = [value for value in values if value is not None]
    return f"{sum(known) / 60:.1f} min" if known else "-"


def _text(value: float | None, spec: str = "g") -> str:
    return "-" if value is None else format(value, spec)
