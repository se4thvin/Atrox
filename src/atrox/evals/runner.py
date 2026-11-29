"""The evaluation runner: every task, every repeat, each in a fresh workspace.

One run of one task goes like this:

1. a new temporary directory becomes the workspace, and the task's ``fixture/`` is
   copied into it;
2. a session is built for it through ``atrox.app`` (the same composition root
   ``atrox -p`` uses; nothing is shelled out, so the runner sees the turn's result
   and the session's trace directly), with the task's step and time budget;
3. the task's prompt runs as one turn;
4. whatever the turn's outcome, ``verify.sh`` (and the task's ``verify/`` files) is
   put into the workspace, together with ``run.json`` (how the turn ended and the
   tool calls it made), and run in the same sandbox: exit status 0 is a pass;
5. the session is closed, the metrics are read from its trace, and the sandbox
   container, its volume and the workspace directory are removed.

A run that could not be judged (the session did not start, the sandbox broke while
verifying) is recorded with status ``error`` rather than as a failed attempt.

Every step that opens something closes it in a ``finally``, so cancelling the
runner (Ctrl+C) in the middle of a run still removes the container and the
workspace. Model servers with one slot want ``parallel=1`` (the default).
"""

import asyncio
import contextlib
import json
import shutil
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from atrox.app import Session
from atrox.core import AssistantMessage, AtroxConfig, AtroxError, Clock, SystemClock
from atrox.engine import TurnResult
from atrox.evals.environments import VERIFY_COMMAND, EvalEnvironment
from atrox.evals.results import RunRecord
from atrox.evals.tasks import EVAL_DIR_NAME, EvalTask
from atrox.events import ToolCallRequested, format_ts
from atrox.sandbox import ExecBackend
from atrox.tracing import MetricsCollector, read_trace

__all__ = [
    "EXIT_COMPLETED",
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_STOPPED",
    "RUN_REPORT_FILE",
    "TIMEOUT_GRACE_S",
    "EvalRunner",
    "RunStart",
    "exit_status_for",
]

EXIT_COMPLETED: Final[int] = 0
EXIT_FAILED: Final[int] = 1
EXIT_STOPPED: Final[int] = 3
EXIT_INTERRUPTED: Final[int] = 130

TIMEOUT_GRACE_S: Final[float] = 60.0
"""How long after a task's own time limit the runner stops the turn itself. The
engine ends a turn at ``timeout_s``; this is the backstop for a turn that does not."""

RUN_REPORT_FILE: Final[str] = "run.json"
"""Written next to ``verify.sh`` before it runs: the task key, how the turn ended
and every tool call the agent made (name and parsed arguments)."""

_END_TIMEOUT: Final[str] = "eval_timeout"
_END_ERROR: Final[str] = "error"
_OUTPUT_TAIL_CHARS: Final[int] = 4000
_WORKSPACE_PREFIX: Final[str] = "atrox-eval-"
_SECONDS_DIGITS: Final[int] = 3


@dataclass(frozen=True, slots=True)
class RunStart:
    """Announces that one run is about to start.

    Attributes:
        task: The task.
        repeat: Which repeat, starting at 1.
        index: Position of the run among the runs of this call, starting at 1.
        total: Number of runs of this call.
    """

    task: EvalTask
    repeat: int
    index: int
    total: int


@dataclass(frozen=True, slots=True)
class _Verdict:
    """What the verifier said."""

    exit_code: int | None
    output: str
    seconds: float
    error: str | None = None


def exit_status_for(result: TurnResult | None) -> int:
    """Return the exit code ``atrox -p`` gives a turn that ended like ``result``.

    ``None`` stands for a turn that returned no result (it was stopped or raised).
    """
    if result is None:
        return EXIT_INTERRUPTED
    if result.completed:
        return EXIT_COMPLETED
    return EXIT_STOPPED if result.resumable else EXIT_FAILED


class EvalRunner:
    """Runs tasks through an :class:`~atrox.evals.environments.EvalEnvironment`."""

    def __init__(
        self,
        config: AtroxConfig,
        environment: EvalEnvironment,
        *,
        clock: Clock | None = None,
        work_dir: Path | None = None,
    ) -> None:
        """Create a runner.

        Args:
            config: The configuration every session starts from. Each task's
                ``max_steps`` and ``timeout_s`` replace the engine's limits, and
                tracing is switched on (the metrics come from the trace).
            environment: Where the tasks run.
            clock: The time source for timestamps and durations.
            work_dir: Where the temporary workspaces are created (default: the
                system's temporary directory). With Docker it must be a directory
                Docker may mount.
        """
        self._config: Final[AtroxConfig] = config
        self._environment: Final[EvalEnvironment] = environment
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._work_dir: Final[Path | None] = work_dir

    async def run(  # noqa: PLR0913 - independent keyword options
        self,
        tasks: Sequence[EvalTask],
        *,
        repeat: int = 1,
        parallel: int = 1,
        skip: Collection[tuple[str, int]] = (),
        on_start: Callable[[RunStart], None] | None = None,
        on_record: Callable[[RunRecord], None] | None = None,
    ) -> tuple[RunRecord, ...]:
        """Run every task ``repeat`` times and return the records.

        The runs go repeat by repeat (every task once, then every task again), so an
        evaluation that is interrupted has covered the tasks evenly.

        Args:
            tasks: The tasks to run.
            repeat: Runs per task.
            parallel: Most runs at the same time. Keep it at 1 for a model server
                with a single slot.
            skip: ``(task key, repeat)`` pairs that are not to be run (already done).
            on_start: Called when a run starts.
            on_record: Called with each record as soon as its run is over.

        Returns:
            The records of the runs made by this call, in the order they finished.

        Raises:
            ValueError: If ``repeat`` or ``parallel`` is below 1.
            asyncio.CancelledError: If the caller is cancelled; runs in progress
                have cleaned up by then.
        """
        if repeat < 1 or parallel < 1:
            raise ValueError("repeat and parallel must be at least 1")
        plan = [
            (task, number)
            for number in range(1, repeat + 1)
            for task in tasks
            if (task.key, number) not in skip
        ]
        records: list[RunRecord] = []
        slots = asyncio.Semaphore(parallel)

        async def one(task: EvalTask, number: int, index: int) -> None:
            async with slots:
                if on_start is not None:
                    on_start(RunStart(task=task, repeat=number, index=index, total=len(plan)))
                record = await self.run_one(task, number)
                records.append(record)
                if on_record is not None:
                    on_record(record)

        async with asyncio.TaskGroup() as group:
            for index, (task, number) in enumerate(plan, start=1):
                group.create_task(one(task, number, index), name=f"eval:{task.key}#{number}")
        return tuple(records)

    async def run_one(self, task: EvalTask, repeat: int = 1) -> RunRecord:
        """Run ``task`` once in a fresh workspace and return its record."""
        started_at = format_ts(self._clock.now())
        config = self._config_for(task)
        try:
            workspace = await asyncio.to_thread(self._prepare, task)
        except OSError as exc:
            return _error_record(task, repeat, started_at, exc)
        try:
            return await self._attempt(task, repeat, workspace, config, started_at)
        except (AtroxError, OSError) as exc:
            return _error_record(task, repeat, started_at, exc)
        finally:
            try:
                await self._environment.dispose(workspace, config)
            finally:
                await asyncio.to_thread(shutil.rmtree, workspace, True)

    # --- one run ----------------------------------------------------------------------

    def _config_for(self, task: EvalTask) -> AtroxConfig:
        """Return the configuration with the task's budget applied."""
        config = self._config
        engine = config.engine.model_copy(
            update={"max_steps": task.meta.max_steps, "max_turn_seconds": task.meta.timeout_s}
        )
        tracing = config.tracing.model_copy(update={"enabled": True})
        return config.model_copy(update={"engine": engine, "tracing": tracing})

    def _prepare(self, task: EvalTask) -> Path:
        """Create the workspace directory and copy the fixture into it."""
        if self._work_dir is not None:
            self._work_dir.mkdir(parents=True, exist_ok=True)
        workspace = Path(tempfile.mkdtemp(prefix=_WORKSPACE_PREFIX, dir=self._work_dir)).resolve()
        try:
            if task.fixture is not None:
                shutil.copytree(
                    task.fixture,
                    workspace,
                    dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"),
                )
        except BaseException:
            shutil.rmtree(workspace, ignore_errors=True)
            raise
        return workspace

    async def _attempt(
        self, task: EvalTask, repeat: int, workspace: Path, config: AtroxConfig, started_at: str
    ) -> RunRecord:
        session = self._environment.session(task, workspace, config)
        await session.start()
        result: TurnResult | None = None
        end_reason: str | None = None
        error: str | None = None
        begun = self._clock.monotonic()
        try:
            try:
                async with asyncio.timeout(task.meta.timeout_s + TIMEOUT_GRACE_S):
                    result = await session.run(task.prompt)
                end_reason = result.reason
                error = result.detail
            except TimeoutError:
                end_reason = _END_TIMEOUT
                error = f"the turn did not end within {task.meta.timeout_s:g}s plus grace"
            except (AtroxError, OSError) as exc:
                end_reason = _END_ERROR
                error = f"{type(exc).__name__}: {exc}"
            duration = self._clock.monotonic() - begun
            verdict = await self._verify(session, task, end_reason)
        finally:
            await session.close()
        metrics = await asyncio.to_thread(_trace_metrics, session)
        status = (
            "error"
            if verdict.exit_code is None
            else "passed"
            if verdict.exit_code == 0
            else "failed"
        )
        return RunRecord.model_validate(
            {
                "steps": result.steps if result is not None else metrics.get("requests", 0),
                **metrics,
                "task": task.key,
                "suite": task.suite,
                "task_id": task.task_id,
                "repeat": repeat,
                "status": status,
                "end_reason": end_reason,
                "exit_status": (
                    exit_status_for(result) if end_reason != _END_ERROR else EXIT_FAILED
                ),
                "verify_exit_code": verdict.exit_code,
                "verify_output": verdict.output,
                "error": verdict.error if verdict.error is not None else error,
                "session_id": str(session.session_id),
                "model": session.model,
                "context_window": session.context.window_tokens,
                "started_at": started_at,
                "duration_s": round(max(0.0, duration), _SECONDS_DIGITS),
                "verify_s": round(max(0.0, verdict.seconds), _SECONDS_DIGITS),
            }
        )

    async def _verify(self, session: Session, task: EvalTask, end_reason: str | None) -> _Verdict:
        """Put the verifier and the run report into the workspace and run the verifier."""
        begun = self._clock.monotonic()
        backend: ExecBackend = session.backend
        try:
            await backend.put_file(
                f"{EVAL_DIR_NAME}/{RUN_REPORT_FILE}", _run_report(session, task, end_reason)
            )
            for path, data in await asyncio.to_thread(_verify_files, task):
                await backend.put_file(f"{EVAL_DIR_NAME}/{path}", data)
            result = await backend.run(
                VERIFY_COMMAND,
                env={"EVAL_DIR": f"{backend.workspace_root}/{EVAL_DIR_NAME}"},
                timeout_s=task.meta.verify_timeout_s,
            )
        except (AtroxError, OSError) as exc:
            return _Verdict(
                exit_code=None,
                output="",
                seconds=self._clock.monotonic() - begun,
                error=f"the verifier could not run: {type(exc).__name__}: {exc}",
            )
        output = (result.stdout_text + result.stderr_text)[-_OUTPUT_TAIL_CHARS:]
        return _Verdict(
            exit_code=result.exit_code, output=output, seconds=self._clock.monotonic() - begun
        )


def _run_report(session: Session, task: EvalTask, end_reason: str | None) -> bytes:
    """Return ``run.json``: what the agent did, for verifiers that judge behaviour."""
    calls = [
        {"name": call.name, "arguments": call.parsed}
        for message in session.history
        if isinstance(message, AssistantMessage)
        for call in message.tool_calls
    ]
    report = {"task": task.key, "end_reason": end_reason, "tool_calls": calls}
    text = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=1)
    return (text + "\n").encode()


def _verify_files(task: EvalTask) -> list[tuple[str, bytes]]:
    """Return the verifier's files: ``verify.sh`` and everything under ``verify/``."""
    files = [("verify.sh", task.verify_script.encode("utf-8"))]
    root = task.verify_files
    if root is not None:
        files.extend(
            (path.relative_to(root).as_posix(), path.read_bytes())
            for path in sorted(root.rglob("*"))
            if path.is_file()
        )
    return files


def _trace_metrics(session: Session) -> dict[str, Any]:
    """Return the :class:`RunRecord` metric fields from the closed session's trace."""
    path = session.trace_path
    if path is None:
        return {}
    collector = MetricsCollector(session.session_id)
    tools: Counter[str] = Counter()
    # A trace that cannot be read leaves the counters at what was read so far.
    with contextlib.suppress(AtroxError, OSError):
        for envelope in read_trace(path):
            collector.observe(envelope)
            if isinstance(envelope.event, ToolCallRequested):
                tools[envelope.event.name] += 1
    collector.close_open_turn()
    totals = collector.session()
    turns = collector.turns
    return {
        "requests": totals.requests,
        "input_tokens": totals.input_tokens,
        "output_tokens": totals.output_tokens,
        "reasoning_tokens": totals.reasoning_tokens,
        "cached_input_tokens": totals.cached_input_tokens,
        "time_to_first_token_ms": turns[0].time_to_first_token_ms if turns else None,
        "tokens_per_second": totals.tokens_per_second,
        "tool_calls": totals.tool_calls,
        "tool_errors": totals.tool_errors,
        "tool_denials": totals.tool_denials,
        "parse_failures": totals.parse_failures,
        "parse_repairs": totals.parse_repairs,
        "loop_guard_triggers": totals.loop_guard_triggers,
        "compactions": totals.compactions,
        "masks": totals.masks,
        "warnings": totals.warnings,
        "errors": totals.errors,
        "tools": dict(sorted(tools.items())),
    }


def _error_record(task: EvalTask, repeat: int, started_at: str, exc: BaseException) -> RunRecord:
    """Return the record of a run that could not be made."""
    return RunRecord(
        task=task.key,
        suite=task.suite,
        task_id=task.task_id,
        repeat=repeat,
        status="error",
        end_reason=_END_ERROR,
        error=f"{type(exc).__name__}: {exc}",
        started_at=started_at,
    )
