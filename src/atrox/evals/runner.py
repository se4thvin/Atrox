"""The evaluation runner: every task, every repeat, each in a fresh workspace.

One run of one task goes like this:

1. a new temporary directory becomes the workspace, and the task's ``fixture/`` is
   copied into it;
2. a session is built for it through ``atrox.app`` (the same composition root
   ``atrox -p`` uses; nothing is shelled out, so the runner sees the turn's result
   and the session's trace directly), with the task's step and time budget;
3. the task's prompt runs as one turn;
4. whatever the turn's outcome, the verifier is installed and run in the same
   sandbox: ``verify.sh`` and the task's ``verify/`` files, read from the task
   directory at that moment, plus ``run.json`` (how the turn ended and the tool
   calls it made) are unpacked into a new directory outside the workspace whose
   name is random (``/tmp/atrox-eval-<token>``), so nothing the agent did to the
   workspace can stop, replace or pre-seed it. Exit status 0 is a pass;
5. the session is closed, the metrics are read from its trace, and the sandbox
   container, its volume and the workspace directory are removed.

Who is to blame for a run that did not pass
-------------------------------------------

``passed`` and ``failed`` are verdicts on the agent. ``infra_error`` means the
infrastructure kept the run from being judged; such a run is not an attempt (it is
left out of the pass rate and made again on resume). The rules, in order:

* the verifier exited with 0: ``passed``, however the turn ended;
* the session could not start, or anything in the run raised unexpectedly:
  ``infra_error`` (the exception is caught here, so one broken run never ends the
  evaluation);
* the turn ended with ``provider_unavailable`` or ``error`` (the model server went
  away, the engine failed), or the runner's own call of the turn raised:
  ``infra_error``;
* the sandbox itself failed while the verifier was installed or run:
  ``infra_error``;
* the verifier could not be installed although the sandbox still runs commands
  (the agent left the sandbox in a state that prevents it, e.g. a full ``/tmp``):
  ``failed``, so an agent cannot take a failing run out of the denominator;
* anything else (non-zero exit, verifier timeout): ``failed``.

After :data:`MAX_CONSECUTIVE_INFRA_ERRORS` infrastructure errors in a row the
remaining runs are not started: the model server or Docker is evidently gone.

Every step that opens something closes it in a ``finally``, so cancelling the
runner (Ctrl+C) in the middle of a run still removes the container and the
workspace. File work runs in worker threads, which cannot be interrupted: a
cancelled run waits for its thread to finish before it cleans up and re-raises,
so no thread is still creating, reading or deleting files once the runner has
returned (and a workspace made just as the run was cancelled is removed too).
Model servers with one slot want ``parallel=1`` (the default).
"""

import asyncio
import io
import json
import os
import secrets
import shutil
import stat
import sys
import tarfile
import tempfile
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Final, Literal, TypeVar

from atrox.app import Session
from atrox.core import AssistantMessage, AtroxConfig, AtroxError, Clock, SystemClock
from atrox.engine import TurnResult
from atrox.evals.environments import EvalEnvironment, install_command, verify_command
from atrox.evals.horizon import FactReport, HorizonTally, parse_facts
from atrox.evals.results import RunRecord
from atrox.evals.tasks import EVAL_DIR_PREFIX, EvalTask
from atrox.events import ToolCallRequested, format_ts
from atrox.sandbox import ExecBackend
from atrox.tracing import MetricsCollector, read_trace

__all__ = [
    "EXIT_COMPLETED",
    "EXIT_FAILED",
    "EXIT_INTERRUPTED",
    "EXIT_STOPPED",
    "INFRA_END_REASONS",
    "MAX_CONSECUTIVE_INFRA_ERRORS",
    "RUN_REPORT_FILE",
    "TIMEOUT_GRACE_S",
    "EvalRunner",
    "RunStart",
    "exit_status_for",
    "trace_metrics",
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

INFRA_END_REASONS: Final[frozenset[str]] = frozenset({"provider_unavailable", "error"})
"""Turn end reasons that blame the infrastructure, not the agent."""

MAX_CONSECUTIVE_INFRA_ERRORS: Final[int] = 3
"""Infrastructure errors in a row after which no further run is started."""

_T = TypeVar("_T")

_END_TIMEOUT: Final[str] = "eval_timeout"
_END_ERROR: Final[str] = "error"
_OUTPUT_TAIL_CHARS: Final[int] = 4000
_WORKSPACE_PREFIX: Final[str] = "atrox-eval-"
_SECONDS_DIGITS: Final[int] = 3
_INSTALL_TIMEOUT_S: Final[float] = 60.0
_PROBE_TIMEOUT_S: Final[float] = 30.0
_ARCHIVE_MTIME: Final[int] = 1_700_000_000
_REMOVE_ATTEMPTS: Final[int] = 4
_REMOVE_RETRY_S: Final[float] = 0.25
_OWNER_RWX: Final[int] = stat.S_IRWXU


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
    """What the verifier said.

    ``blame`` says whose fault it is when there is no pass: ``agent`` (the
    verifier said no, timed out, or could not be installed because of what the
    agent left behind) or ``infra`` (the sandbox failed).
    """

    exit_code: int | None
    output: str
    seconds: float
    blame: Literal["agent", "infra"] = "agent"
    timed_out: bool = False
    error: str | None = None
    facts: FactReport = field(default_factory=FactReport)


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

    def __init__(  # noqa: PLR0913 - keyword-only options
        self,
        config: AtroxConfig,
        environment: EvalEnvironment,
        *,
        clock: Clock | None = None,
        work_dir: Path | None = None,
        max_consecutive_infra_errors: int = MAX_CONSECUTIVE_INFRA_ERRORS,
        on_leftover: Callable[[Path], None] | None = None,
    ) -> None:
        """Create a runner.

        Args:
            config: The configuration every session starts from. Each task's
                ``max_steps`` and ``timeout_s`` replace the engine's limits,
                tracing is switched on (the metrics come from the trace) and
                ``sandbox.container_name`` is cleared (every run needs a
                container of its own).
            environment: Where the tasks run.
            clock: The time source for timestamps and durations.
            work_dir: Where the temporary workspaces are created (default: the
                system's temporary directory). With Docker it must be a directory
                Docker may mount.
            max_consecutive_infra_errors: Infrastructure errors in a row after
                which :meth:`run` starts no further run.
            on_leftover: Called with the workspace of a cancelled run that is
                still there afterwards (a second cancellation, such as a second
                Ctrl+C, stops waiting for its removal). A run that ends normally
                reports that in its record's ``leftover_workspace`` instead.
        """
        self._config: Final[AtroxConfig] = config
        self._environment: Final[EvalEnvironment] = environment
        self._clock: Final[Clock] = clock if clock is not None else SystemClock()
        self._work_dir: Final[Path | None] = work_dir
        self._max_infra: Final[int] = max(1, max_consecutive_infra_errors)
        self._on_leftover: Final[Callable[[Path], None] | None] = on_leftover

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

        A run never raises: whatever goes wrong in it becomes an ``infra_error``
        record and the next run starts. Only a failing callback ends the
        evaluation early (the results could not be saved); runs in progress clean
        up first, and the callback's exception is raised as it is.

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
            Fewer than planned if the runner stopped after too many infrastructure
            errors in a row.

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
        stop = asyncio.Event()

        async def one(task: EvalTask, number: int, index: int) -> None:
            async with slots:
                if stop.is_set():
                    return
                if on_start is not None:
                    on_start(RunStart(task=task, repeat=number, index=index, total=len(plan)))
                record = await self.run_one(task, number)
                records.append(record)
                recent = records[-self._max_infra :]
                if len(recent) == self._max_infra and not any(r.judged for r in recent):
                    stop.set()
                if on_record is not None:
                    on_record(record)

        try:
            async with asyncio.TaskGroup() as group:
                for index, (task, number) in enumerate(plan, start=1):
                    group.create_task(one(task, number, index), name=f"eval:{task.key}#{number}")
        except BaseExceptionGroup as failures:
            # Only a callback can fail in `one`; say what it was, not "a group".
            raise failures.exceptions[0] from None
        return tuple(records)

    async def run_one(self, task: EvalTask, repeat: int = 1) -> RunRecord:
        """Run ``task`` once in a fresh workspace and return its record.

        Never raises, except for cancellation: a run that breaks is an
        ``infra_error`` record.
        """
        started_at = format_ts(self._clock.now())
        config = self._config_for(task)
        try:
            workspace = await _in_thread(partial(self._prepare, task), discard=_remove_tree)
        except OSError as exc:
            return _infra_record(task, repeat, started_at, exc)
        removed = False
        try:
            record = await self._attempt(task, repeat, workspace, config, started_at)
        except Exception as exc:
            # The run is the unit of failure: whatever broke (also a bug in the
            # harness) is recorded for this run, and the evaluation goes on.
            record = _infra_record(task, repeat, started_at, exc)
        finally:
            try:
                await self._environment.dispose(workspace, config)
            finally:
                try:
                    removed = await self._remove(workspace)
                except asyncio.CancelledError:
                    if self._on_leftover is not None and workspace.exists():
                        self._on_leftover(workspace)
                    raise
        if not removed:
            record = record.model_copy(update={"leftover_workspace": str(workspace)})
        return record

    # --- one run ----------------------------------------------------------------------

    def _config_for(self, task: EvalTask) -> AtroxConfig:
        """Return the configuration with the task's budget applied."""
        config = self._config
        engine = config.engine.model_copy(
            update={"max_steps": task.meta.max_steps, "max_turn_seconds": task.meta.timeout_s}
        )
        tracing = config.tracing.model_copy(update={"enabled": True})
        sandbox = config.sandbox.model_copy(update={"container_name": None})
        # A run is scored on its task: the session-end handoff would be one more
        # model request after the work, outside the task's budget and replay script.
        memory = config.memory.model_copy(update={"session_end_handoff": "harness"})
        return config.model_copy(
            update={"engine": engine, "tracing": tracing, "sandbox": sandbox, "memory": memory}
        )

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
            _remove_tree(workspace)
            raise
        return workspace

    async def _remove(self, workspace: Path) -> bool:
        """Remove the workspace directory; return whether it is gone.

        Retried a few times: on Windows a file can stay locked for a moment after
        the container that had it mounted is removed.
        """
        for attempt in range(_REMOVE_ATTEMPTS):
            if await _in_thread(partial(_remove_tree, workspace)):
                return True
            if attempt + 1 < _REMOVE_ATTEMPTS:
                await self._clock.sleep(_REMOVE_RETRY_S * (attempt + 1))
        return False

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
            except Exception as exc:
                # Not the agent's doing; `_status` makes it an infra_error.
                end_reason = _END_ERROR
                error = f"{type(exc).__name__}: {exc}"
            duration = self._clock.monotonic() - begun
            verdict = await self._verify(session, task, end_reason)
        finally:
            await session.close()
        metrics = await _in_thread(partial(trace_metrics, session))
        return RunRecord.model_validate(
            {
                "steps": result.steps if result is not None else metrics.get("requests", 0),
                **metrics,
                "task": task.key,
                "suite": task.suite,
                "task_id": task.task_id,
                "repeat": repeat,
                "status": _status(verdict, end_reason),
                "end_reason": end_reason,
                "exit_status": (
                    exit_status_for(result) if end_reason != _END_ERROR else EXIT_FAILED
                ),
                "verify_exit_code": verdict.exit_code,
                "verify_output": verdict.output,
                "verify_timed_out": verdict.timed_out,
                "facts_kept": list(verdict.facts.kept),
                "facts_lost": list(verdict.facts.lost),
                "facts_unattempted": list(verdict.facts.unattempted),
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
        """Install the verifier outside the workspace and run it."""
        begun = self._clock.monotonic()
        backend: ExecBackend = session.backend
        eval_dir = f"{EVAL_DIR_PREFIX}{secrets.token_hex(8)}"

        def verdict(exit_code: int | None, output: str = "", **fields: Any) -> _Verdict:
            return _Verdict(exit_code, output, self._clock.monotonic() - begun, **fields)

        try:
            archive = await _in_thread(
                partial(_verifier_archive, task, _run_report(session, task, end_reason))
            )
            installed = await backend.run(
                install_command(eval_dir), stdin=archive, timeout_s=_INSTALL_TIMEOUT_S
            )
            if not installed.ok:
                detail = (installed.stderr_text or installed.stdout_text).strip()[-500:]
                # Is the sandbox broken, or only the place the verifier goes to?
                probe = await backend.run("true", timeout_s=_PROBE_TIMEOUT_S)
                if probe.ok:
                    return verdict(
                        None,
                        error="the verifier could not be installed although the sandbox "
                        f"works, which counts as a failed run: {detail}",
                    )
                return verdict(
                    None, blame="infra", error=f"the sandbox runs no commands any more: {detail}"
                )
            result = await backend.run(
                verify_command(eval_dir),
                env={"EVAL_DIR": eval_dir},
                timeout_s=task.meta.verify_timeout_s,
            )
        except (AtroxError, OSError) as exc:
            return verdict(
                None,
                blame="infra",
                error=f"the verifier could not run: {type(exc).__name__}: {exc}",
            )
        output = result.stdout_text + result.stderr_text
        return verdict(
            result.exit_code,
            output[-_OUTPUT_TAIL_CHARS:],
            timed_out=result.timed_out,
            facts=parse_facts(output),
            error=(
                f"the verifier did not finish within {task.meta.verify_timeout_s:g}s"
                if result.timed_out
                else None
            ),
        )


def _status(verdict: _Verdict, end_reason: str | None) -> str:
    """Return the status of a run; see the module docstring for the rules."""
    if verdict.exit_code == 0 and not verdict.timed_out:
        return "passed"
    if verdict.blame == "infra" or end_reason in INFRA_END_REASONS:
        return "infra_error"
    return "failed"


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


def _verifier_archive(task: EvalTask, report: bytes) -> bytes:
    """Return a tar archive of the verifier: ``verify/``, then ``run.json`` and ``verify.sh``.

    Everything, ``verify.sh`` included, is read from the task directory now, after
    the agent's turn. The runner's own two files come last, so a task file of the
    same name cannot replace them.
    """
    files: list[tuple[str, bytes]] = []
    root = task.verify_files
    if root is not None:
        files.extend(
            (path.relative_to(root).as_posix(), path.read_bytes())
            for path in sorted(root.rglob("*"))
            if path.is_file()
        )
    files.append((RUN_REPORT_FILE, report))
    files.append(("verify.sh", task.read_verify_script().encode("utf-8")))
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o644
            info.mtime = _ARCHIVE_MTIME
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


async def _in_thread(
    function: Callable[[], _T], *, discard: Callable[[_T], object] | None = None
) -> _T:
    """Run blocking ``function`` in a worker thread and return its result.

    A thread cannot be interrupted. If the caller is cancelled while ``function``
    runs, this waits until it has finished, hands its result to ``discard`` (when
    given: undo what it made, such as a new directory), and only then re-raises
    the cancellation. ``asyncio.to_thread`` alone would raise at once and leave the
    thread working on files the caller's clean-up is about to remove.

    Only the first cancellation waits. Another one while waiting (a second Ctrl+C)
    gives up on the thread and raises at once: the user asked to stop now.
    """
    job = asyncio.ensure_future(asyncio.to_thread(function))
    try:
        return await asyncio.shield(job)
    except asyncio.CancelledError:
        try:
            await asyncio.wait({job})
        except asyncio.CancelledError:
            job.add_done_callback(_retrieve)
            raise
        if not job.cancelled() and job.exception() is None and discard is not None:
            await _in_thread(partial(discard, job.result()))
        raise


def _retrieve(job: "asyncio.Future[Any]") -> None:
    """Mark the outcome of an abandoned thread job as seen (it is of no use any more)."""
    if not job.cancelled():
        job.exception()


def _remove_tree(path: Path) -> bool:
    """Remove a directory tree, also read-only parts of it; return whether it is gone."""

    def make_writable_and_retry(function: Callable[[str], object], target: str, _: object) -> None:
        # A file the agent made read-only (on Windows that alone stops a delete), or
        # one in a directory it made read-only.
        for blocked in (os.path.dirname(target), target):
            try:
                os.chmod(blocked, _OWNER_RWX)
            except OSError:
                continue
        function(target)

    try:
        if sys.version_info >= (3, 12):
            shutil.rmtree(path, onexc=make_writable_and_retry)
        else:
            shutil.rmtree(path, onerror=make_writable_and_retry)
    except OSError:
        pass
    return not path.exists()


def trace_metrics(session: Session) -> dict[str, Any]:
    """Return the :class:`RunRecord` metric fields from the closed session's trace."""
    path = session.trace_path
    if path is None:
        return {}
    collector = MetricsCollector(session.session_id)
    horizon = HorizonTally()
    tools: Counter[str] = Counter()
    try:
        for envelope in read_trace(path):
            collector.observe(envelope)
            horizon.observe(envelope)
            if isinstance(envelope.event, ToolCallRequested):
                tools[envelope.event.name] += 1
    except (AtroxError, OSError):
        # A trace that cannot be read leaves the counters at what was read so far.
        pass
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
        "compaction_failures": totals.compaction_failures,
        "masks": totals.masks,
        "warnings": totals.warnings,
        "errors": totals.errors,
        "tools": dict(sorted(tools.items())),
        **horizon.fields(),
    }


def _infra_record(task: EvalTask, repeat: int, started_at: str, exc: BaseException) -> RunRecord:
    """Return the record of a run the infrastructure kept from being made."""
    return RunRecord(
        task=task.key,
        suite=task.suite,
        task_id=task.task_id,
        repeat=repeat,
        status="infra_error",
        end_reason=_END_ERROR,
        error=f"{type(exc).__name__}: {exc}",
        started_at=started_at,
    )
