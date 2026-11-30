"""The results of an evaluation run: one record per task run, in one JSON file.

``results.json`` is rewritten atomically after every task run, so an interrupted
evaluation keeps what it has and ``atrox eval run --out`` with the same directory
carries on with the runs that are missing.

Schema version 2 names the status of an unjudged run ``infra_error`` (version 1
called it ``error``; such files are still read).
"""

import json
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from atrox.core.fsutil import atomic_write_text
from atrox.evals.errors import EvalError

__all__ = [
    "RESULTS_FILE",
    "SCHEMA_VERSION",
    "EvalResults",
    "RunRecord",
    "load_results",
    "results_path",
    "save_results",
]

RESULTS_FILE: Final[str] = "results.json"
SCHEMA_VERSION: Final[int] = 2
_READABLE_VERSIONS: Final[frozenset[int]] = frozenset({1, 2})

RunStatus = Literal["passed", "failed", "infra_error"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")


class RunRecord(_Model):
    """How one run of one task went.

    Attributes:
        task: The task's full name, ``<suite>/<task-id>``.
        suite: The suite.
        task_id: The task id.
        repeat: Which repeat this is, starting at 1.
        status: ``passed`` or ``failed`` by ``verify.sh``; ``infra_error`` if the
            infrastructure, not the agent, kept the run from being judged: the
            session did not start, the model server went away, the engine or the
            runner raised, the sandbox broke while verifying. Infrastructure
            errors are not attempts: they are left out of the pass rate, listed
            separately and made again when the evaluation is resumed.
        end_reason: Why the agent's turn ended (``completed``, ``step_limit``,
            ``loop_guard`` ...); ``eval_timeout`` if the runner had to stop it.
        exit_status: The exit code ``atrox -p`` would have had: 0 completed,
            1 failed, 3 stopped at a limit, 130 interrupted.
        verify_exit_code: Exit status of ``verify.sh``; ``None`` if it did not run.
        verify_output: The end of what ``verify.sh`` printed.
        verify_timed_out: Whether ``verify.sh`` was killed for running too long.
        error: What went wrong, for ``infra_error`` records and failed turns.
        leftover_workspace: The workspace directory, if it could not be removed.
        session_id: The session, which names its trace file.
        model: The model id the session requested.
        context_window: The context window the session worked with, in tokens
            (the configured one, lowered to what the model is loaded with).
        started_at: When the run started (ISO 8601, UTC).
        duration_s: Wall-clock seconds of the agent's turn.
        verify_s: Wall-clock seconds of ``verify.sh``.
        steps: Model requests of the turn that got an answer.
        requests: Model requests made, retries included.
        input_tokens: Prompt tokens, summed over the requests.
        output_tokens: Generated tokens, reasoning included.
        reasoning_tokens: Generated tokens spent on reasoning.
        cached_input_tokens: Prompt tokens served from the server's cache.
        time_to_first_token_ms: Time to the first token of the first request.
        tokens_per_second: Generation speed.
        tool_calls: Tool calls requested.
        tool_errors: Tool calls that returned an error.
        tool_denials: Tool calls refused by policy or the user.
        parse_failures: Tool calls whose arguments could not be parsed.
        parse_repairs: Tool calls that parsed only after repair.
        loop_guard_triggers: Times the loop guard fired.
        compactions: Compactions completed.
        compaction_failures: Compactions that failed.
        masks: Times old tool results were masked.
        warnings: ``warning`` events.
        errors: ``error`` events.
        tools: Tool calls requested, per tool name.
        cache_breaks: Prompt-cache breaks the masking or compaction did not
            explain (``context.cache_break`` and ``context.prompt_shrank``
            warnings).
        capped_outputs: Tool results cut by the tier-0 cap.
        spill_reads: Tool calls whose arguments name the spill directory.
        rereads: Reads of file lines last shown before a masking or compaction
            (``atrox.evals.horizon``); paging on and checks after a change are not.
        reread_tokens: Estimated tokens of those re-reads' results.
        peak_prompt_tokens: The largest prompt of one request, as the server
            counted it.
        facts_kept: Retention facts ``verify.sh`` reported as kept
            (``FACT kept <name>``).
        facts_lost: Facts it reported as lost (``FACT lost <name>``).
        facts_unattempted: Facts whose step the agent never reached
            (``FACT n/a <name>``): neither kept nor lost.
    """

    task: str
    suite: str
    task_id: str
    repeat: int = Field(ge=1)
    status: RunStatus
    end_reason: str | None = None
    exit_status: int | None = None
    verify_exit_code: int | None = None
    verify_output: str = ""
    verify_timed_out: bool = False
    error: str | None = None
    leftover_workspace: str | None = None
    session_id: str | None = None
    model: str | None = None
    context_window: int | None = None
    started_at: str = ""
    duration_s: float = Field(default=0.0, ge=0)
    verify_s: float = Field(default=0.0, ge=0)
    steps: int = Field(default=0, ge=0)
    requests: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    time_to_first_token_ms: int | None = None
    tokens_per_second: float | None = None
    tool_calls: int = Field(default=0, ge=0)
    tool_errors: int = Field(default=0, ge=0)
    tool_denials: int = Field(default=0, ge=0)
    parse_failures: int = Field(default=0, ge=0)
    parse_repairs: int = Field(default=0, ge=0)
    loop_guard_triggers: int = Field(default=0, ge=0)
    compactions: int = Field(default=0, ge=0)
    compaction_failures: int = Field(default=0, ge=0)
    masks: int = Field(default=0, ge=0)
    warnings: int = Field(default=0, ge=0)
    errors: int = Field(default=0, ge=0)
    tools: dict[str, int] = Field(default_factory=dict)
    cache_breaks: int = Field(default=0, ge=0)
    capped_outputs: int = Field(default=0, ge=0)
    spill_reads: int = Field(default=0, ge=0)
    rereads: int = Field(default=0, ge=0)
    reread_tokens: int = Field(default=0, ge=0)
    peak_prompt_tokens: int | None = Field(default=None, ge=0)
    facts_kept: list[str] = Field(default_factory=list)
    facts_lost: list[str] = Field(default_factory=list)
    facts_unattempted: list[str] = Field(default_factory=list)

    @field_validator("status", mode="before")
    @classmethod
    def _schema_1_status(cls, value: object) -> object:
        return "infra_error" if value == "error" else value

    @property
    def passed(self) -> bool:
        """Whether ``verify.sh`` accepted the run."""
        return self.status == "passed"

    @property
    def judged(self) -> bool:
        """Whether the run counts as an attempt (it passed or failed)."""
        return self.status != "infra_error"


class EvalResults(_Model):
    """One evaluation run: what was run with, and every record.

    Attributes:
        schema_version: Version of this file format.
        atrox_version: Version of the harness.
        mode: ``sandbox`` (a model and the real sandbox) or ``replay`` (scripted).
        model: The model id the sessions requested (taken from the runs when the
            configuration names none).
        base_url: The model server.
        sandbox: The sandbox backend.
        context_window: The context window the sessions worked with, in tokens.
        repeat: Runs per task that were asked for.
        started_at: When the evaluation started (ISO 8601, UTC).
        finished_at: When it finished; ``None`` while running or if interrupted.
        runs: The records, in the order the runs finished.
    """

    schema_version: int = SCHEMA_VERSION
    atrox_version: str = ""
    mode: str = "sandbox"
    model: str | None = None
    base_url: str | None = None
    sandbox: str | None = None
    context_window: int | None = None
    repeat: int = Field(default=1, ge=1)
    started_at: str = ""
    finished_at: str | None = None
    runs: tuple[RunRecord, ...] = ()

    def with_run(self, record: RunRecord) -> "EvalResults":
        """Return a copy with ``record`` added, replacing an earlier record of that run."""
        kept = tuple(
            run for run in self.runs if (run.task, run.repeat) != (record.task, record.repeat)
        )
        update: dict[str, object] = {"runs": (*kept, record)}
        if record.model is not None:
            update["model"] = record.model
        if record.context_window is not None:
            update["context_window"] = record.context_window
        return self.model_copy(update=update)


def results_path(path: Path) -> Path:
    """Return the results file for ``path``: the file itself, or the one in a directory."""
    return path / RESULTS_FILE if path.is_dir() or path.suffix != ".json" else path


def save_results(path: Path, results: EvalResults) -> None:
    """Write ``results`` to ``path`` atomically (parents are created).

    Raises:
        OSError: If the file cannot be written.
    """
    data = results.model_dump(mode="json")
    atomic_write_text(path, json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def load_results(path: Path) -> EvalResults:
    """Read a results file (or the ``results.json`` of a directory).

    Raises:
        EvalError: If there is no such file, or it is not a results file of a
            version this code reads.
    """
    file = results_path(path)
    try:
        raw = json.loads(file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise EvalError(f"no results file at {file}") from None
    except (OSError, ValueError) as exc:
        raise EvalError(f"cannot read {file}: {exc}") from exc
    version = raw.get("schema_version") if isinstance(raw, dict) else None
    if version not in _READABLE_VERSIONS:
        raise EvalError(f"{file}: not a results file of schema version {SCHEMA_VERSION}")
    try:
        return EvalResults.model_validate({**raw, "schema_version": SCHEMA_VERSION})
    except ValidationError as exc:
        raise EvalError(f"{file}: {exc}") from exc
