"""One Terminal-Bench task run by ATROX: the configuration and the headless session.

This is everything of the Harbor agent (:mod:`atrox.evals.tbench.agent`) that does
not need Harbor, so it is tested without it.

The session is the one ``atrox -p`` builds (``atrox.app.build_session``: the
configured model server, the standard extensions, the tracer), with three parts
replaced through :class:`~atrox.app.Wiring`:

* the backend is a :class:`~atrox.evals.tbench.backend.TaskContainerBackend` on
  the task's own container, so the agent works where the verifier will look;
* spilled output goes through a :class:`~atrox.evals.tbench.backend.SpillMirror`,
  so the paths in truncation notes exist in that container;
* the system prompt is ATROX's own with ``/workspace`` replaced by the task's
  working directory (``/app`` in most tasks). Nothing else in it changes.

The workspace directory the session gets on the host is an empty directory of the
trial: it holds the session's ``.agent/`` memory and spill files, nothing of the
task.

Configuration (:func:`tbench_config`): the defaults, then ``<home>/config.toml``,
then ``ATROX_*`` environment variables, then the overrides of the caller (the
agent's Harbor kwargs). Then, as for ``atrox eval run``: tracing on, the session-end
handoff by the harness, a sandbox container name of none. And, because the task
container is a disposable sandbox nobody watches:

* ``permissions.mode`` is ``accept-edits`` unless the configuration sets it.
* Questions are answered by :class:`TbenchResponder`, not by
  ``permissions.unattended``: an action a built-in always-ask rule asks about
  (outward-facing commands and tools, ``git push``, HTTP writes, new network
  domains, secrets ...) is **denied**, with a message telling the model so; any
  other question (an ``ask`` rule of the eval home's config, a tool without a
  default) is allowed once. Ordinary work in the container (shell commands,
  package installs, edits) does not ask at all. Hard denials stay denials.
* ``permissions.workspace`` is ``trusted``: the task's files are the benchmark's,
  not a stranger's repository.
* snapshots are off unless configured: they would snapshot the empty host
  directory, not the container.
"""

import asyncio
import contextlib
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from atrox.app import Session, Wiring, build_session
from atrox.core import AtroxConfig, Clock, SystemClock, load_config
from atrox.core.config import SOURCE_DEFAULT
from atrox.engine import DEFAULT_SYSTEM_PROMPT, TurnResult
from atrox.evals.runner import trace_metrics
from atrox.evals.tbench.backend import (
    SpillMirror,
    TaskContainerBackend,
    TaskShell,
    probe_container,
)
from atrox.safety import (
    BUILTIN_RULES,
    ApprovalChoice,
    ApprovalOrigin,
    ApprovalPrompt,
    ApprovalResponse,
)

__all__ = [
    "CONFIG_FILE",
    "TbenchOutcome",
    "TbenchResponder",
    "agent_overrides",
    "fill_context",
    "run_instruction",
    "system_prompt_for",
    "tbench_config",
]

CONFIG_FILE: Final[str] = "config.toml"
"""The user configuration of a Terminal-Bench run, inside its ATROX home."""

_END_ERROR: Final[str] = "error"
_END_CANCELLED: Final[str] = "cancelled"
_SECONDS_DIGITS: Final[int] = 3


@dataclass(frozen=True, slots=True)
class TbenchOutcome:
    """How the agent's turn on one task went.

    Attributes:
        end_reason: The turn's end reason, ``error`` if the session could not run
            it, or ``cancelled`` if Harbor stopped the agent (its timeout).
        steps: Model requests made.
        session_id: The ATROX session; its trace is under the home's ``traces``.
        model: The model the session used.
        workdir: The task's working directory (the workspace root).
        duration_s: Wall-clock seconds of the turn.
        error: What went wrong, if anything.
        metrics: The trace metrics of :func:`atrox.evals.runner.trace_metrics`
            (tokens, tool calls, parse failures ...).
    """

    end_reason: str
    steps: int = 0
    session_id: str | None = None
    model: str | None = None
    workdir: str | None = None
    duration_s: float = 0.0
    error: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def tokens(self, name: str) -> int:
        """Return the integer metric ``name`` (``input_tokens`` ...), 0 if missing."""
        value = self.metrics.get(name)
        return value if isinstance(value, int) else 0


class TbenchResponder:
    """Answers the approval questions of a Terminal-Bench run, where nobody watches.

    Benchmark tasks need nothing outside their container, so whatever a built-in
    always-ask rule stops (it acts outside the sandbox or survives it) is denied,
    and the model is told why so it can carry on another way. Any other question
    is allowed once: the container is disposable.
    """

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        """Deny always-ask actions; allow everything else once."""
        if prompt.findings or prompt.rule_id in BUILTIN_RULES:
            return ApprovalResponse(
                ApprovalChoice.DENY,
                ApprovalOrigin.UNATTENDED,
                feedback=(
                    f"denied: this action needs a person's approval ({prompt.reason}; rule "
                    f"{prompt.rule_id}), and benchmark runs never approve such actions. "
                    "The task can be solved inside the container; do it another way"
                ),
                approver="tbench",
            )
        return ApprovalResponse(
            ApprovalChoice.ALLOW_ONCE, ApprovalOrigin.UNATTENDED, approver="tbench"
        )


def tbench_config(
    home: Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    env: Mapping[str, str] | None = None,
) -> AtroxConfig:
    """Return the configuration of a Terminal-Bench run whose ATROX home is ``home``.

    See the module docstring for the sources and the settings changed afterwards.

    Raises:
        ConfigError: If the configuration is not valid.
    """
    with tempfile.TemporaryDirectory(prefix="atrox-tbench-") as empty:
        # No project file: the project is the task, and its files are in the container.
        loaded = load_config(
            project_dir=Path(empty),
            user_config=home / CONFIG_FILE,
            env=env,
            overrides=dict(overrides or {}),
        )
    config = loaded.config

    def chosen(key: str) -> bool:
        return loaded.sources.get(key, SOURCE_DEFAULT) != SOURCE_DEFAULT

    permissions = config.permissions.model_copy(
        update={
            "workspace": "trusted",
            **({} if chosen("permissions.mode") else {"mode": "accept-edits"}),
        }
    )
    snapshots = config.snapshots.model_copy(
        update={} if chosen("snapshots.enabled") else {"enabled": False}
    )
    return config.model_copy(
        update={
            "permissions": permissions,
            "snapshots": snapshots,
            "tracing": config.tracing.model_copy(update={"enabled": True}),
            "sandbox": config.sandbox.model_copy(update={"container_name": None}),
            "memory": config.memory.model_copy(update={"session_end_handoff": "harness"}),
            "paths": config.paths.model_copy(update={"home": home}),
        }
    )


def system_prompt_for(workdir: str) -> str:
    """Return ATROX's system prompt with the workspace at ``workdir``."""
    return DEFAULT_SYSTEM_PROMPT.replace("/workspace", workdir)


async def run_instruction(  # noqa: PLR0913 - independent keyword options
    instruction: str,
    shell: TaskShell,
    *,
    config: AtroxConfig,
    workspace: Path,
    env: Mapping[str, str] | None = None,
    wiring: Wiring | None = None,
    on_outcome: Callable[[TbenchOutcome], None] | None = None,
) -> TbenchOutcome:
    """Run ``instruction`` as one headless turn against the task container behind ``shell``.

    Never raises for a run that went wrong (the outcome says so), except for
    cancellation; ``on_outcome`` is still called with what is known then, before
    the cancellation goes on (Harbor's agent timeout cancels the agent).

    Args:
        instruction: The task's instruction.
        shell: The task's environment.
        config: From :func:`tbench_config`.
        workspace: An empty host directory for the session (memory, spill files).
        env: The environment API keys are read from (default: ``os.environ``).
        wiring: Replacements (tests: a scripted provider, a fake clock). Its
            ``backend``, ``sink`` and ``system_prompt`` are replaced.
        on_outcome: Called once with the outcome, also when cancelled.
    """
    base = wiring if wiring is not None else Wiring()
    clock: Clock = base.clock if base.clock is not None else SystemClock()
    await asyncio.to_thread(workspace.mkdir, parents=True, exist_ok=True)
    session: Session | None = None
    started: tuple[str, str] | None = None
    spill: SpillMirror | None = None
    result: TurnResult | None = None
    end_reason = _END_ERROR
    error: str | None = None
    workdir: str | None = None
    begun = clock.monotonic()
    try:
        facts = await probe_container(shell)
        workdir = str(facts.workdir)
        spill = SpillMirror(workspace, facts.workdir)
        backend = TaskContainerBackend(
            shell,
            facts,
            clock=clock,
            spill=spill,
            default_timeout_s=config.sandbox.default_timeout_s,
            max_output_bytes=config.sandbox.max_output_bytes,
        )
        wired = Wiring(
            provider=base.provider,
            backend=backend,
            clock=base.clock,
            ids=base.ids,
            runner=base.runner,
            prober=base.prober,
            sink=spill,
            system_prompt=system_prompt_for(workdir),
        )
        session = build_session(
            config, workspace=workspace, env=env, wiring=wired, responder=TbenchResponder()
        )
        await session.start()
        started = (str(session.session_id), session.model)
        result = await session.run(instruction)
        end_reason = result.reason
        error = result.detail
    except asyncio.CancelledError:
        end_reason = _END_CANCELLED
        error = "the agent was stopped (Harbor's agent timeout or a cancelled job)"
        raise
    except Exception as exc:
        # The trial is the unit of failure: say what broke, and let Harbor's
        # verifier judge whatever the agent left behind.
        error = f"{type(exc).__name__}: {exc}"
    finally:
        duration = clock.monotonic() - begun
        cleanup = asyncio.ensure_future(
            _finish(
                session if started is not None else None,
                spill,
                shell,
                result,
                _Ending(end_reason, error, workdir, duration, started),
            )
        )
        outcome = await _settle(cleanup, on_outcome)
    return outcome


async def _settle(
    cleanup: "asyncio.Future[TbenchOutcome]",
    on_outcome: Callable[[TbenchOutcome], None] | None,
) -> TbenchOutcome:
    """Wait for the clean-up, report the outcome, and return it.

    The clean-up runs as a task of its own: in a task that is being cancelled,
    the session's clean-up (task groups, timeouts) would see the cancellation
    again and stop half-way. A cancellation that arrives during the clean-up
    (or several) still waits for it and reports the outcome, then goes on.
    """
    cancelled = False
    while True:
        try:
            outcome = await asyncio.shield(cleanup)
            break
        except asyncio.CancelledError:
            # Cancelled (perhaps more than once) while cleaning up: keep waiting.
            cancelled = True
    if on_outcome is not None:
        on_outcome(outcome)
    if cancelled:
        raise asyncio.CancelledError
    return outcome


@dataclass(frozen=True, slots=True)
class _Ending:
    """What :func:`run_instruction` knows when the run is over."""

    end_reason: str
    error: str | None
    workdir: str | None
    duration: float
    started: tuple[str, str] | None


async def _finish(
    session: Session | None,
    spill: SpillMirror | None,
    shell: TaskShell,
    result: TurnResult | None,
    ending: _Ending,
) -> TbenchOutcome:
    """Close the session, remove the spill copies and return the outcome.

    ``session`` is ``None`` unless it was started. Nothing here raises: a run's
    clean-up must not hide its outcome.
    """
    metrics: dict[str, Any] = {}
    if session is not None:
        with contextlib.suppress(Exception):
            await session.close()
        with contextlib.suppress(Exception):
            metrics = await asyncio.to_thread(trace_metrics, session)
    if spill is not None:
        with contextlib.suppress(Exception):
            await spill.remove(shell)
    steps = result.steps if result is not None else metrics.get("requests", 0)
    return TbenchOutcome(
        end_reason=ending.end_reason,
        steps=steps if isinstance(steps, int) else 0,
        session_id=ending.started[0] if ending.started is not None else None,
        model=ending.started[1] if ending.started is not None else None,
        workdir=ending.workdir,
        duration_s=round(max(0.0, ending.duration), _SECONDS_DIGITS),
        error=ending.error,
        metrics=metrics,
    )


def agent_overrides(
    overrides: Mapping[str, Any] | None,
    *,
    model: str | None = None,
    provider_url: str | None = None,
    provider_kind: str | None = None,
    api_key_env: str | None = None,
) -> dict[str, Any]:
    """Return the configuration overrides of the agent's kwargs, nested by section.

    The shortcuts win over the same keys in ``overrides``.
    """
    merged: dict[str, Any] = {
        section: dict(values) if isinstance(values, Mapping) else values
        for section, values in (overrides or {}).items()
    }
    provider = dict(merged.get("provider") or {})
    for key, value in (
        ("model", model),
        ("base_url", provider_url),
        ("kind", provider_kind),
        ("api_key_env", api_key_env),
    ):
        if value:
            provider[key] = value
    if provider:
        merged["provider"] = provider
    return merged


def fill_context(context: Any, outcome: TbenchOutcome) -> None:
    """Write the outcome into Harbor's ``AgentContext`` (tokens and metadata)."""
    context.n_input_tokens = outcome.tokens("input_tokens")
    context.n_cache_tokens = outcome.tokens("cached_input_tokens")
    context.n_output_tokens = outcome.tokens("output_tokens")
    context.metadata = {
        "end_reason": outcome.end_reason,
        "steps": outcome.steps,
        "session_id": outcome.session_id,
        "model": outcome.model,
        "workdir": outcome.workdir,
        "duration_s": outcome.duration_s,
        "error": outcome.error,
        **{
            name: outcome.metrics[name]
            for name in (
                "reasoning_tokens",
                "tool_calls",
                "tool_errors",
                "tool_denials",
                "parse_failures",
                "parse_repairs",
                "loop_guard_triggers",
                "compactions",
                "masks",
                "tokens_per_second",
                "time_to_first_token_ms",
                "tools",
            )
            if name in outcome.metrics
        },
    }
