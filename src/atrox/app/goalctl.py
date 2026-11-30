"""Goals: the supervisor wired to real sessions, the sandbox and the audit log.

``atrox.goals`` holds the supervisor and its state machine; it receives what it
needs through protocols (``atrox.goals.ports``). This module builds those from the
configuration, the way an interactive session is built:

* :class:`SessionRunner` runs each **work session** through :func:`build_session`,
  with the standard extensions plus the goal tools (``goal_complete``,
  ``goal_blocked``, ``sleep``, ``wait_for_job``) and the goal's job keeper (its
  background jobs are recorded as the goal's own and spared when the session
  ends), the goal's per-session caps on top of ``[engine]`` (steps from
  the goal, tokens and time from what is left of its budgets, never above the
  configured caps), the goal's sticky taint, and the same permission rules,
  guardrails, trust and sandbox as an interactive session. The **permission mode**
  is the one exception (:func:`goal_permission_mode`): goals run unattended, so,
  like a headless run, their sessions use ``accept-edits`` unless the user chose a
  mode (user config, environment, ``--permission-mode``); the goal file's
  ``permission_mode`` can only make that stricter. Without a responder nobody is
  there to approve: what needs approval is denied, or approved when
  ``permissions.unattended`` says so, as in headless runs, and a denial blocks the
  goal for the user when the session ends (the model is told so; the blocked
  reason names the action). A front end that supervises the goal itself (the TUI)
  hands in its responder, and the requests of the goal's sessions are put before a
  person there.
* :class:`IsolatedVerifier` runs ``verify.sh``: it stops the workspace's sandbox
  container (every agent process ends) and runs the approved script in a fresh
  one-off container from the same image, without the agent's ``~/.local``, with a
  clean environment, no network by default and a timeout.
* :class:`InfrastructureCheck` (``atrox.app.watchdogctl``) asks the model server and
  Docker whether they are back after an outage; the restart command of
  ``[watchdog]``, if the user set one, restarts a server that stays away.
* the supervisor's housekeeper (``atrox.app.hygiene``) cleans up old traces, logs and
  snapshots between sessions when ``[hygiene] auto`` says so.
* :class:`SandboxJobs` looks at the goal's background jobs while it waits for one:
  in the workspace's container if it runs (the job's files, checked against the
  processes themselves), from the job's files on the host if the container is gone
  (then the job is lost, unless it had ended before).
* :class:`AuditRecorder` writes the goal's records to the **audit log** under
  ``<home>/audit`` (actor ``user`` for what a person did; ``rule`` with rule id
  ``goal.supervisor`` for the supervisor's own decisions).
* :class:`WorkspaceProbe` **fingerprints** the workspace (paths, sizes and
  modification times; the harness's own logs left out) to tell sessions that
  changed something from those that did not.
* The goal files of the workspace live under ``<home>/goals/<workspace id>`` (the
  same id as the integrity manifest and the snapshots), and every write of the goal
  files into the workspace is reported to the workspace's integrity manifest.

:class:`Goals` puts it together for the front ends: ``atrox goal ...`` and ``/goal``.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal

from atrox.app.hygiene import AutoHousekeeper
from atrox.app.parts import Contribution, Extension, SessionParts
from atrox.app.paths import AppPaths, goals_root
from atrox.app.session import Session, SessionOptions, Wiring, build_session
from atrox.app.standard import standard_extensions
from atrox.app.watchdogctl import InfrastructureCheck, restarter_for
from atrox.core import (
    AtroxConfig,
    AtroxError,
    Clock,
    GoalId,
    IgnoredSetting,
    LoadedConfig,
    ProjectPermissions,
    ProviderError,
    SandboxError,
    SystemClock,
)
from atrox.core.config import SOURCE_DEFAULT
from atrox.core.fsutil import FileWitness, atomic_write_bytes
from atrox.events import ModelResponseComplete, SubagentEnded, Subscription
from atrox.goals import (
    GOAL_PERMISSION_MODES,
    BackendJobHost,
    GoalControl,
    GoalSpec,
    GoalStore,
    GoalSupervisor,
    JobCheck,
    JobSeen,
    JobsEnded,
    OwnedJob,
    SessionControls,
    SupervisorSettings,
    VerifierRun,
    VerifyRequest,
    WorkOutcome,
    WorkRequest,
    goal_tools,
)
from atrox.goals.store import WitnessFactory
from atrox.goals.verify import BackendVerifier, from_exec, infrastructure_failure
from atrox.memory import AgentDir, MemoryStoreError
from atrox.safety import (
    Actor,
    ApprovalChoice,
    ApprovalPrompt,
    ApprovalResponder,
    ApprovalResponse,
    AuditLog,
    IntegrityManifest,
    SafetyError,
    TaintSource,
    UnattendedResponder,
    workspace_id_for,
)
from atrox.sandbox import (
    AsyncioProcessRunner,
    DockerBackend,
    ExecBackend,
    HostBackend,
    JobId,
    ProcessRunner,
    StaleKeep,
    compose_project,
    compose_stop,
    container_name_for,
    inspect_container,
)
from atrox.sandbox.isolated import IsolatedRun, image_id, remove_leftovers, run_isolated

__all__ = [
    "GOAL_RULE_ID",
    "AuditRecorder",
    "Goals",
    "InfrastructureCheck",
    "IsolatedVerifier",
    "SandboxJobs",
    "SessionRunner",
    "WorkspaceProbe",
    "goal_extension",
    "goal_permission_mode",
    "goals_root",
    "mode_chosen",
    "supervisor_settings",
]

GOAL_RULE_ID: Final[str] = "goal.supervisor"
"""The audit ``rule_id`` of the supervisor's own decisions."""

GOAL_DEFAULT_MODE: Final[str] = "accept-edits"
"""The permission mode of a goal's work sessions when the user chose none."""
_STRICTNESS: Final[Mapping[str, int]] = {"accept-edits": 0, "default": 1, "plan": 2}
_MAX_BLOCKED: Final[int] = 500
# Control characters (tab and new line too: the reason is one line), bidi
# embeddings, overrides and isolates, and invisible or line-breaking characters.
_UNPRINTABLE: Final[re.Pattern[str]] = re.compile(
    r"[\x00-\x1f\x7f-\x9f\u00ad\u061c\u180e\u200b-\u200f\u2028-\u202e"
    r"\u2060-\u2064\u2066-\u2069\ufeff]"
)


def _printable(text: str) -> str:
    """``text`` with every control or invisible character written out (``<U+202E>``)."""
    return _UNPRINTABLE.sub(lambda match: f"<U+{ord(match.group()):04X}>", text)


_SKIPPED_DIRS: Final[frozenset[str]] = frozenset(
    {
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
        # What test runs and verifiers leave behind is not the agent's progress.
        ".pytest_cache",
        ".hypothesis",
        ".tox",
        ".nox",
        "htmlcov",
        ".cache",
    }
)
_SKIPPED_FILE_PREFIXES: Final[tuple[str, ...]] = (".coverage", "coverage.xml")
_SKIPPED_FILE_SUFFIXES: Final[tuple[str, ...]] = (".pyc", ".pyo")
_SKIPPED_AGENT: Final[frozenset[str]] = frozenset({"log", "logs", "goals", "inbox"})
_SKIPPED_AGENT_FILES: Final[frozenset[str]] = frozenset({"progress.md", "MEMORY.md"})
_MAX_FILES: Final[int] = 50_000
_INTERRUPT_RETRY_S: Final[float] = 0.05
_UNAVAILABLE: Final[str] = "provider_unavailable"
_SANDBOX_SERVICE: Final[str] = "sandbox"
_INTERNAL_NETWORK: Final[str] = "isolated"
_PROXY: Final[str] = "http://egress-proxy:3128"
"""The egress proxy on the sandbox's internal network (``sandbox/compose.egress.yaml``)."""
_FAILED_ENDS: Final[frozenset[str]] = frozenset({"error", _UNAVAILABLE})


def goal_permission_mode(config: AtroxConfig, *, chosen: bool, goal_mode: str | None = None) -> str:
    """Return the permission mode a goal's work sessions run in.

    Goals run unattended, so, as for ``atrox -p``, the ``default`` mode's question
    before every file edit would deny every edit: the sessions use ``accept-edits``
    unless the user chose a mode (``chosen``: the user config, the environment or
    ``--permission-mode`` set ``permissions.mode``; an explicit ``default`` is
    respected). A project config never sets the mode (``atrox.core.config``).

    The goal file's ``permission_mode`` (``goal_mode``) lives in the workspace,
    so it may only make the mode stricter (``accept-edits`` < ``default`` <
    ``plan``), never relax it; an unknown value counts as ``plan``.

    Args:
        config: The configuration.
        chosen: Whether the user set ``permissions.mode`` explicitly.
        goal_mode: The goal file's ``permission_mode``, if any.
    """
    configured = config.permissions.mode
    # A mode other than the built-in default can only have been chosen.
    base = configured if chosen or configured != "default" else GOAL_DEFAULT_MODE
    if goal_mode is None:
        return base
    if goal_mode not in GOAL_PERMISSION_MODES:
        return "plan"
    return goal_mode if _STRICTNESS[goal_mode] > _STRICTNESS[base] else base


def mode_chosen(loaded: LoadedConfig) -> bool:
    """Whether the user set ``permissions.mode`` (user config, environment, command line)."""
    return loaded.sources.get("permissions.mode", SOURCE_DEFAULT) != SOURCE_DEFAULT


class _UnattendedGoalResponder:
    """Answers a goal session's approval requests when nobody is there (no TUI).

    The answer is the headless one (:class:`~atrox.safety.UnattendedResponder`:
    denied, or approved when ``permissions.unattended = "allow"`` and the session is
    not tainted). Each denial is remembered: the action needed a person, so the
    goal is blocked for the user when the session ends, and the model is told so.
    """

    def __init__(self, answer: Literal["deny", "allow"]) -> None:
        self._inner: Final[UnattendedResponder] = UnattendedResponder(answer)
        self.denied: Final[list[str]] = []

    async def respond(self, prompt: ApprovalPrompt) -> ApprovalResponse:
        answer = await self._inner.respond(prompt)
        if answer.choice is not ApprovalChoice.DENY:
            return answer
        self.denied.append(
            _printable(f"{prompt.action.tool} ({prompt.reason}; rule {prompt.rule_id})")
        )
        feedback = (
            f"{answer.feedback}. The goal will wait for the user (blocked, with this "
            "action named) when this session ends: do what you can without it, then "
            "end your turn"
        )
        return replace(answer, feedback=feedback)

    def blocked_reason(self) -> str | None:
        """What the goal waits for, if a request was denied."""
        if not self.denied:
            return None
        more = len(self.denied) - 1
        reason = "an action needs your approval and nobody could be asked: " + self.denied[0]
        if more:
            reason += f" (and {more} more)"
        if len(reason) > _MAX_BLOCKED:
            reason = reason[: _MAX_BLOCKED - 3] + "..."
        return reason


def goal_extension(request: WorkRequest) -> Extension:
    """Return the extension that gives a work session the goal tools and job keeper."""

    async def extension(parts: SessionParts) -> Contribution:
        tools = goal_tools(request.report, limits=request.limits, jobs=request.registry)
        jobs = request.jobs
        backend = parts.backend
        if jobs is not None and isinstance(backend, DockerBackend):
            # The identity the start script read from /proc: what the end of the
            # session spares, and nothing a process can claim for itself.
            jobs = jobs.with_identity(backend.job_identity)
        return Contribution(tools=tools, jobs=jobs)

    return extension


@dataclass(frozen=True, slots=True)
class SessionRunner:
    """Runs work sessions through :func:`build_session` (see the module docstring).

    Attributes:
        config: The loaded configuration.
        workspace: The project directory.
        ignored: Settings the configuration loader skipped (warnings).
        env: The process environment.
        project_permissions: The trusted project's permission rules.
        project_trusted: Whether the user trusts the project.
        wiring: Replacements for what would be constructed (tests).
        extensions: The extensions besides the goal tools; ``None`` is the
            standard set.
        responder: Puts the sessions' approval requests before a person;
            ``None`` decides them as headless runs do (``permissions.unattended``)
            and blocks the goal when one is denied.
        mode_chosen: Whether the user set ``permissions.mode`` explicitly
            (:func:`goal_permission_mode`).
    """

    config: AtroxConfig
    workspace: Path
    ignored: Sequence[IgnoredSetting] = ()
    env: Mapping[str, str] | None = None
    project_permissions: ProjectPermissions | None = None
    project_trusted: bool = False
    wiring: Wiring | None = None
    extensions: Sequence[Extension] | None = None
    responder: ApprovalResponder | None = None
    mode_chosen: bool = False

    def _session(self, request: WorkRequest, responder: ApprovalResponder | None = None) -> Session:
        engine = self.config.engine
        capped = engine.model_copy(
            update={
                "max_steps": max(1, min(engine.max_steps, request.step_cap)),
                "max_turn_tokens": max(1, min(engine.max_turn_tokens, request.token_cap)),
                "max_turn_seconds": max(1.0, min(engine.max_turn_seconds, request.time_cap_s)),
            }
        )
        mode = goal_permission_mode(
            self.config, chosen=self.mode_chosen, goal_mode=request.permission_mode
        )
        permissions = self.config.permissions.model_copy(update={"mode": mode})
        config = self.config.model_copy(update={"engine": capped, "permissions": permissions})
        base = tuple(self.extensions) if self.extensions is not None else standard_extensions()
        taint = TaintSource.from_json(request.taint) if request.taint else None
        return build_session(
            config,
            workspace=self.workspace,
            ignored=self.ignored,
            env=self.env,
            extensions=(*base, goal_extension(request)),
            wiring=self.wiring,
            project_permissions=self.project_permissions,
            project_trusted=self.project_trusted,
            taint=taint,
            responder=responder if responder is not None else self.responder,
            stale_keep=self._stale_keep(request),
        )

    def _stale_keep(self, request: WorkRequest) -> StaleKeep:
        """When the session may keep a sandbox container whose mounts are stale (#116)."""
        waited = request.waited
        marks = _StaleMarks(request.registry.path.parent if request.registry else None)

        def report(kind: str, line: str) -> None:
            request.report.sandbox.append((kind, line))

        return StaleKeep(
            waited=waited.identity if waited is not None else None,
            max_stale_s=self.config.sandbox.stale_keep_max_s,
            first_kept=marks.first,
            remember=marks.remember,
            report=report,
        )

    async def run(self, request: WorkRequest, controls: SessionControls) -> WorkOutcome:
        """Run one work session; failures to start or run become an ``error`` outcome.

        Every model response of the session (the turn's, the explore helper's as it
        reports, compaction and the handoff at close) is charged to the goal through
        ``controls.charge`` as it completes. A model server or sandbox that is not
        there is reported as ``infrastructure`` (an outage, not the agent's fault).
        Without a responder, an approval request that was denied because nobody
        could be asked becomes the report's ``blocked`` reason (unless the agent
        blocked the goal itself): a later ``goal_complete`` claim does not hide it.
        After an outage the reason is kept in ``WorkOutcome.pending_block``
        instead: the supervisor waits the outage out first, then blocks.
        """
        unattended = (
            _UnattendedGoalResponder(self.config.permissions.unattended)
            if self.responder is None
            else None
        )
        session = self._session(request, unattended)
        session_id = ""
        meter: asyncio.Future[None] | None = None
        try:
            await session.start()
            session_id = session.session_id
            prompt = _with_sandbox_notes(request.prompt, request)
            meter = asyncio.ensure_future(_meter(session.subscribe(name="goal usage"), controls))
            controls.bind(session_id)
            turn = asyncio.ensure_future(session.run(prompt))
            stopper = asyncio.ensure_future(self._stop_when_asked(session, controls, turn))
            try:
                result = await turn
            finally:
                stopper.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await stopper
                if not turn.done():
                    turn.cancel()
                    with contextlib.suppress(asyncio.CancelledError, AtroxError):
                        await turn
            source = session.taint_source
            report = request.report
            blocked = unattended.blocked_reason() if unattended is not None else None
            outage = result.reason == _UNAVAILABLE
            if blocked is not None and report.blocked is None and not outage:
                report.blocked = blocked
            return WorkOutcome(
                session_id=session_id,
                ended=result.reason,
                text=result.text,
                steps=result.steps,
                tokens=result.input_tokens + result.output_tokens,
                taint=source.to_json() if source is not None else None,
                error=result.detail if result.reason in _FAILED_ENDS else None,
                infrastructure=outage,
                pending_block=blocked if outage and report.blocked is None else None,
            )
        except (ProviderError, SandboxError) as exc:
            return WorkOutcome(
                session_id=session_id,
                ended="error",
                error=f"{type(exc).__name__}: {exc}",
                infrastructure=True,
                pending_block=unattended.blocked_reason() if unattended is not None else None,
            )
        except (AtroxError, OSError) as exc:
            return WorkOutcome(
                session_id=session_id,
                ended="error",
                error=f"the work session failed: {type(exc).__name__}: {exc}",
            )
        finally:
            await session.close()
            if meter is not None:
                # The bus is closed now: the meter has seen the last response.
                with contextlib.suppress(asyncio.CancelledError, AtroxError):
                    await meter

    async def _stop_when_asked(
        self, session: Session, controls: SessionControls, turn: "asyncio.Future[Any]"
    ) -> None:
        """Interrupt the turn once asked (retrying until the turn is running or done)."""
        reason = await controls.wait()
        clock = self._clock()
        while not turn.done():
            if session.interrupt(reason):
                return
            await clock.sleep(_INTERRUPT_RETRY_S)

    def _clock(self) -> Clock:
        if self.wiring is not None and self.wiring.clock is not None:
            return self.wiring.clock
        return SystemClock()


_STALE_FILE: Final[str] = "sandbox-stale.json"


@dataclass(frozen=True, slots=True)
class _StaleMarks:
    """When each sandbox container was first kept with stale mounts (a goal's file)."""

    directory: Path | None

    def first(self, container_id: str) -> float | None:
        if self.directory is None:
            return None
        try:
            data = json.loads((self.directory / _STALE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        since = data.get("since") if isinstance(data, dict) else None
        if data.get("container") != container_id or not isinstance(since, int | float):
            return None
        return float(since)

    def remember(self, container_id: str, since: float) -> None:
        if self.directory is None:
            return
        with contextlib.suppress(OSError):
            atomic_write_bytes(
                self.directory / _STALE_FILE,
                json.dumps({"container": container_id, "since": since}).encode("utf-8"),
            )


def _with_sandbox_notes(prompt: str, request: WorkRequest) -> str:
    """``prompt`` with what the sandbox start did to the goal's jobs, if anything."""
    notes = request.report.sandbox
    if not notes:
        return prompt
    lines = ["", "### The sandbox at this session's start", ""]
    for kind, line in notes:
        lines.append(f"- {line}")
        waited = request.waited
        if kind == "rebuilt" and waited is not None:
            lines.append(
                f"- Background job {waited.job_id}, which the goal waited for, was killed "
                "with it: it is lost because the sandbox configuration changed. Start it "
                "again if it is still needed."
            )
    return prompt.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


async def _meter(subscription: Subscription, controls: SessionControls) -> None:
    """Charge every completed model response of a session to the goal."""
    with subscription:
        async for envelope in subscription:
            event = envelope.event
            if isinstance(event, ModelResponseComplete) and event.usage is not None:
                usage = event.usage
                controls.charge((usage.input_tokens or 0) + (usage.output_tokens or 0))
            elif isinstance(event, SubagentEnded):
                controls.charge(event.input_tokens + event.output_tokens)


@dataclass(frozen=True, slots=True)
class _Given:
    """A :class:`~atrox.goals.ports.SandboxOpener` over a backend that is already there."""

    backend: ExecBackend

    def open(self) -> AbstractAsyncContextManager[ExecBackend]:
        return self._open()

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[ExecBackend]:
        yield self.backend


@dataclass(frozen=True, slots=True)
class IsolatedVerifier:
    """Runs a goal's pristine verifier where nothing of the agent's can interfere.

    With the Docker sandbox (the default):

    1. the workspace's sandbox container is **stopped**, which ends every process
       the agent started there (background jobs included), so nothing changes the
       workspace or the script while the verifier runs;
    2. the approved script goes, through standard input, into a **fresh one-off
       container** from the same image (``atrox-verify-<id>``, removed afterwards;
       no host file of the ATROX home is mounted, however deep that lies): the
       workspace bind-mounted, no ``~/.local`` volume, empty ``HOME`` and
       ``/tmp``, read-only root, clean environment, ``/bin/bash`` by absolute
       path, no network unless the goal allows it (in allowlist mode then only
       through the egress proxy), the image by its ID, the goal's timeout
       (``atrox.sandbox.isolated``). A verifier container a crash left behind is
       removed first. Anything that keeps the script from running (Docker, a
       mount, the staging) is an infrastructure error, not a failed verification.

    The next work session starts the sandbox container again. With the host backend
    there is no isolation (the script runs on the host with a clean environment);
    with a backend handed in (tests, embedders) it runs there.

    Attributes:
        config: The configuration (``[sandbox]``).
        workspace: The project directory on the host.
        clock: Time source.
        wiring: Replacements (a backend or a process runner).
    """

    config: AtroxConfig
    workspace: Path
    clock: Clock
    wiring: Wiring | None = None

    async def verify(self, request: VerifyRequest) -> VerifierRun:
        """Run ``request.script`` (see the class docstring)."""
        wiring = self.wiring
        sandbox = self.config.sandbox.model_copy(update={"workspace": self.workspace})
        if wiring is not None and wiring.backend is not None:
            return await BackendVerifier(_Given(wiring.backend), self.clock).verify(request)
        runner = (
            wiring.runner
            if wiring is not None and wiring.runner is not None
            else AsyncioProcessRunner(self.clock)
        )
        if sandbox.backend == "host":
            host = HostBackend.from_config(sandbox, runner=runner, clock=self.clock)
            return await BackendVerifier(_Given(host), self.clock).verify(request)
        try:
            workspace_id = workspace_id_for(self.workspace)
            # A verifier container a crash left behind (only this workspace's).
            await remove_leftovers(workspace_id, runner)
            # The image by its ID: a tag moved meanwhile cannot change what runs.
            image = await image_id(sandbox.image, runner)
            # Every agent process ends; the egress proxy (allowlist mode) stays up.
            await compose_stop(sandbox, runner=runner, services=(_SANDBOX_SERVICE,))
            allowlist = sandbox.network == "allowlist"
            project = compose_project(sandbox, require_workspace=False)
            run = IsolatedRun(
                image=image,
                workspace=self.workspace,
                script=request.script,
                timeout_s=request.timeout_s,
                network=request.network,
                env={"ATROX_GOAL_ID": request.goal_id},
                pids_limit=sandbox.pids_limit,
                memory_limit=sandbox.memory_limit,
                cpus=sandbox.cpus,
                tmp_size=sandbox.tmp_size,
                workspace_id=workspace_id,
                network_name=f"{project.name}_{_INTERNAL_NETWORK}" if allowlist else None,
                proxy=_PROXY if allowlist else None,
            )
            result = await run_isolated(run, runner)
        except (SandboxError, OSError) as exc:
            return infrastructure_failure(
                f"the verifier could not run: {exc}", clock=self.clock, sha256=request.sha256
            )
        return from_exec(
            result, timeout_s=request.timeout_s, clock=self.clock, sha256=request.sha256
        )


_EXIT_CODE_DIGITS: Final[int] = 4


@dataclass(slots=True)
class SandboxJobs:
    """Looks at a goal's background jobs in the workspace's sandbox (``JobHost``).

    With the Docker sandbox, the container is inspected first (from the host):

    * running: the job is looked at in it, through a backend built like the work
      sessions' that only attaches to the running container (``attach_only``):
      it never creates, starts or recreates one, so a look cannot kill the job
      (#116), and checked against the processes
      themselves (``DockerBackend.job_alive``), so job files the agent changed
      do not end the wait early;
    * stopped or gone (removed, a reboot): nothing of the job runs any more. If it
      had ended before, its exit code and output are read from its files in the
      workspace on the host (no link followed); otherwise it is lost.

    With the host backend, or a backend handed in (tests), the job is looked at
    there.

    Attributes:
        config: The configuration (``[sandbox]``, guardrails).
        workspace: The project directory on the host.
        clock: Time source.
        wiring: Replacements (a backend or a process runner).
    """

    config: AtroxConfig
    workspace: Path
    clock: Clock
    wiring: Wiring | None = None
    _host: BackendJobHost | None = field(default=None, init=False)
    _docker: DockerBackend | None = field(default=None, init=False)

    def _runner(self) -> ProcessRunner:
        wiring = self.wiring
        if wiring is not None and wiring.runner is not None:
            return wiring.runner
        return AsyncioProcessRunner(self.clock)

    def _backend_host(self) -> BackendJobHost:
        if self._host is None:
            wiring = self.wiring
            sandbox = self.config.sandbox.model_copy(update={"workspace": self.workspace})
            if wiring is not None and wiring.backend is not None:
                self._host = BackendJobHost(wiring.backend)
            elif sandbox.backend == "host":
                host = HostBackend.from_config(sandbox, runner=self._runner(), clock=self.clock)
                self._host = BackendJobHost(host)
            else:
                docker = DockerBackend(
                    sandbox,
                    runner=self._runner(),
                    clock=self.clock,
                    protect_host_paths=self.config.guardrails.enabled,
                    # A look never creates or recreates the container: a recreate
                    # (its configuration changed since the session started it, for
                    # instance a new .agent/progress.md) would kill the job (#116).
                    attach_only=True,
                )
                self._docker = docker
                self._host = BackendJobHost.with_alive(docker, docker.job_alive)
        return self._host

    async def _container(self) -> str | None:
        """``None`` if the container runs (or is not Docker's); else its status.

        Raises:
            SandboxError: If Docker does not answer.
        """
        wiring = self.wiring
        if (wiring is not None and wiring.backend is not None) or (
            self.config.sandbox.backend == "host"
        ):
            return None
        sandbox = self.config.sandbox.model_copy(update={"workspace": self.workspace})
        info = await inspect_container(container_name_for(sandbox), runner=self._runner())
        return None if info.running else info.status

    async def check(self, job: OwnedJob) -> JobCheck:
        """Look at ``job`` (see the class docstring)."""
        try:
            stopped = await self._container()
        except SandboxError as exc:
            return JobCheck(JobSeen.UNREACHABLE, detail=str(exc))
        if stopped is None:
            return await self._backend_host().check(job)
        code = await asyncio.to_thread(self._exit_code, job.job_id)
        if code is not None:
            return JobCheck(JobSeen.DONE, exit_code=code)
        return JobCheck(
            JobSeen.LOST,
            detail=f"the sandbox container is {stopped} (stopped, removed, or the machine "
            "restarted), so nothing of the job runs any more",
        )

    async def end_all(self) -> JobsEnded:
        """Kill every agent process in the sandbox, nothing spared.

        With the container stopped or gone nothing runs; with Docker, every process
        of the agent's user is killed (``end_agent_processes()``), and what was
        killed is reported as the host saw it (``docker top``).
        """
        try:
            stopped = await self._container()
        except SandboxError as exc:
            return JobsEnded(False, detail=str(exc))
        if stopped is not None:
            return JobsEnded(True)
        host = self._backend_host()
        docker = self._docker
        if docker is None:
            return await host.end_all()
        try:
            before = await docker.agent_processes()
            left = await docker.end_agent_processes()
        except SandboxError as exc:
            return JobsEnded(False, detail=str(exc))
        killed = tuple(line for line in before if line not in left)
        return JobsEnded(True, killed=killed, survivors=left)

    async def output_tail(self, job_id: JobId, max_bytes: int) -> bytes:
        """The end of the job's output (from the host's copy if the container is gone)."""
        if await self._container() is None:
            return await self._backend_host().output_tail(job_id, max_bytes)
        return await asyncio.to_thread(self._host_tail, job_id, max_bytes)

    def _job_file(self, job_id: JobId, name: str) -> Path | None:
        try:
            path = AgentDir(self.workspace).path(f"jobs/{job_id}/{name}")
        except MemoryStoreError:
            return None
        return path if path.is_file() and not path.is_symlink() else None

    def _exit_code(self, job_id: JobId) -> int | None:
        path = self._job_file(job_id, "exit_code")
        if path is None:
            return None
        try:
            text = path.read_text(encoding="ascii", errors="replace").strip()
        except OSError:
            return None
        return int(text) if text.isdigit() and len(text) <= _EXIT_CODE_DIGITS else None

    def _host_tail(self, job_id: JobId, max_bytes: int) -> bytes:
        path = self._job_file(job_id, "output")
        if path is None:
            return b""
        try:
            with path.open("rb") as handle:
                size = handle.seek(0, os.SEEK_END)
                handle.seek(max(0, size - max_bytes))
                return handle.read(max_bytes)
        except OSError:
            return b""


@dataclass(frozen=True, slots=True)
class AuditRecorder:
    """Writes goal records to the audit log (``atrox.goals.ports.GoalAudit``).

    Attributes:
        log: The audit log.
    """

    log: AuditLog

    def record(
        self,
        action: str,
        goal_id: GoalId,
        details: Mapping[str, Any],
        *,
        by_user: bool = False,
        session_id: str | None = None,
    ) -> None:
        """Append one record (blocking)."""
        self.log.append(
            actor=Actor.USER if by_user else Actor.RULE,
            action=action,
            target=goal_id,
            session_id=session_id,
            rule_id=None if by_user else GOAL_RULE_ID,
            details=dict(details),
        )


@dataclass(frozen=True, slots=True)
class WorkspaceProbe:
    """Fingerprints the workspace: relative paths, sizes and modification times.

    The harness's own files (``.agent/log``, ``.agent/logs``, the handoff, the memory
    index, the goal files), the usual caches and what test runs leave behind
    (``.pytest_cache``, ``__pycache__``, ``.coverage`` ...) are left out, so a session
    that only read files, ran the tests and wrote its handoff does not count as
    progress. The supervisor also fingerprints again after each verifier run.

    Attributes:
        workspace: The project directory.
    """

    workspace: Path

    def fingerprint(self) -> str:
        """Return the fingerprint (blocking: walks the tree)."""
        digest = hashlib.sha256()
        count = 0
        root = str(self.workspace)
        for directory, dirs, files in os.walk(root):
            rel_dir = os.path.relpath(directory, root).replace("\\", "/")
            in_agent = rel_dir == ".agent"
            dirs[:] = sorted(
                d for d in dirs if d not in _SKIPPED_DIRS and not (in_agent and d in _SKIPPED_AGENT)
            )
            for name in sorted(files):
                if in_agent and name in _SKIPPED_AGENT_FILES:
                    continue
                if name.startswith(_SKIPPED_FILE_PREFIXES) or name.endswith(_SKIPPED_FILE_SUFFIXES):
                    continue
                path = os.path.join(directory, name)
                try:
                    info = os.lstat(path)
                except OSError:
                    continue
                rel = f"{rel_dir}/{name}" if rel_dir != "." else name
                digest.update(f"{rel}\0{info.st_size}\0{info.st_mtime_ns}\n".encode())
                count += 1
                if count >= _MAX_FILES:
                    return digest.hexdigest()
        return digest.hexdigest()


class _ManifestWitness:
    """Tells the workspace's integrity manifest about one write (opened fresh each time)."""

    def __init__(self, directory: Path, workspace: Path) -> None:
        self._directory: Final[Path] = directory
        self._workspace: Final[Path] = workspace

    def __call__(self) -> FileWitness | None:
        try:
            return IntegrityManifest(self._directory, self._workspace)
        except SafetyError:
            return None


@dataclass(slots=True)
class Goals:
    """The goals of one workspace, wired for the front ends.

    Attributes:
        config: The loaded configuration.
        workspace: The project directory (resolved).
        ignored: Skipped settings (warnings of the work sessions).
        env: The process environment.
        project_permissions: The trusted project's permission rules.
        project_trusted: Whether the user trusts the project.
        wiring: Replacements for what would be constructed (tests).
        extensions: The work sessions' extensions besides the goal tools.
        settings: The supervisor's pacing.
        witness: The integrity manifest of a session open in this process (the
            TUI's), told about goal file writes instead of a freshly opened one.
        responder: Puts the work sessions' approval requests before a person
            (the TUI's); ``None`` decides them as headless runs do.
        mode_chosen: Whether the user set ``permissions.mode`` explicitly; if not,
            the work sessions use ``accept-edits`` (:func:`goal_permission_mode`).
    """

    config: AtroxConfig
    workspace: Path
    ignored: Sequence[IgnoredSetting] = ()
    env: Mapping[str, str] | None = None
    project_permissions: ProjectPermissions | None = None
    project_trusted: bool = False
    wiring: Wiring | None = None
    extensions: Sequence[Extension] | None = None
    settings: SupervisorSettings | None = None
    witness: FileWitness | None = None
    responder: ApprovalResponder | None = None
    mode_chosen: bool = False
    _store: GoalStore | None = field(default=None, init=False)

    @classmethod
    def for_session(
        cls,
        session: Session,
        *,
        responder: ApprovalResponder | None = None,
        settings: SupervisorSettings | None = None,
        mode_chosen: bool | None = None,
    ) -> "Goals":
        """The goals of ``session``'s workspace, with work sessions built like it.

        For a front end that supervises a goal next to its own open session: the
        same configuration, environment, permissions, trust and replacements;
        goal file writes are told to the session's integrity manifest.

        Args:
            session: A started session.
            responder: Puts the work sessions' approval requests before a person.
            settings: The supervisor's pacing.
            mode_chosen: Whether the user set ``permissions.mode`` explicitly;
                ``None`` takes what the session was built with
                (``SessionOptions.mode_chosen``).
        """
        options: SessionOptions = session.options
        return cls(
            session.config,
            session.workspace,
            ignored=options.ignored,
            env=options.env,
            project_permissions=options.project_permissions,
            project_trusted=options.project_trusted,
            wiring=options.wiring,
            extensions=options.extensions,
            settings=settings,
            witness=session.integrity_witness,
            responder=responder,
            mode_chosen=options.mode_chosen if mode_chosen is None else mode_chosen,
        )

    @property
    def clock(self) -> Clock:
        """The time source (the wiring's, or the system clock)."""
        if self.wiring is not None and self.wiring.clock is not None:
            return self.wiring.clock
        return SystemClock()

    @property
    def paths(self) -> AppPaths:
        """The ATROX home's directories."""
        return AppPaths.from_config(self.config)

    @property
    def store(self) -> GoalStore:
        """The workspace's goal files."""
        if self._store is None:
            workspace = self.workspace.resolve()
            live = self.witness
            witness: WitnessFactory = (
                (lambda: live)
                if live is not None
                else _ManifestWitness(self.paths.integrity / workspace_id_for(workspace), workspace)
            )
            self._store = GoalStore(
                goals_root(self.paths, workspace),
                workspace,
                witness=witness,
                max_event_bytes=self.config.hygiene.goal_events_max_bytes,
            )
        return self._store

    @property
    def audit(self) -> AuditRecorder:
        """The audit log of this workspace."""
        log = AuditLog(
            self.paths.audit,
            clock=self.clock,
            workspace_id=workspace_id_for(self.workspace.resolve()),
        )
        return AuditRecorder(log)

    def permission_mode(self, spec: GoalSpec | None = None) -> str:
        """The permission mode the work sessions of ``spec``'s goal run in."""
        return goal_permission_mode(
            self.config,
            chosen=self.mode_chosen,
            goal_mode=spec.permission_mode if spec is not None else None,
        )

    def control(self) -> GoalControl:
        """The user's operations on the goals."""
        return GoalControl(
            self.store,
            clock=self.clock,
            audit=self.audit,
            jobs=SandboxJobs(self.config, self.workspace.resolve(), self.clock, self.wiring),
        )

    def supervisor(self, goal_id: GoalId) -> GoalSupervisor:
        """A supervisor for ``goal_id`` (not started)."""
        workspace = self.workspace.resolve()
        runner = SessionRunner(
            self.config,
            workspace,
            ignored=self.ignored,
            env=self.env,
            project_permissions=self.project_permissions,
            project_trusted=self.project_trusted,
            wiring=self.wiring,
            extensions=self.extensions,
            responder=self.responder,
            mode_chosen=self.mode_chosen,
        )
        settings = self.settings or supervisor_settings(self.config)
        env = self.env if self.env is not None else os.environ
        audit = self.audit
        return GoalSupervisor(
            goal_id,
            store=self.store,
            runner=runner,
            verifier=IsolatedVerifier(self.config, workspace, self.clock, wiring=self.wiring),
            clock=self.clock,
            audit=self.audit,
            probe=WorkspaceProbe(workspace),
            health=InfrastructureCheck(self.config, env, self.wiring),
            settings=settings,
            jobs=SandboxJobs(self.config, workspace, self.clock, self.wiring),
            restarter=restarter_for(
                self.config,
                self.clock,
                runner=self.wiring.runner if self.wiring is not None else None,
                audit=audit.log,
            ),
            housekeeper=AutoHousekeeper(
                self.config,
                self.clock,
                workspaces=(workspace,),
                env=env,
                runner=self.wiring.runner if self.wiring is not None else None,
            )
            if self.config.hygiene.auto
            else None,
        )


def supervisor_settings(config: AtroxConfig) -> SupervisorSettings:
    """The supervisor's pacing from the configuration (``[watchdog]``, ``[memory]``)."""
    watchdog = config.watchdog
    return SupervisorSettings(
        memory=config.memory.enabled,
        error_backoff_s=watchdog.first_wait_s,
        max_backoff_s=watchdog.max_wait_s,
        restart_after=watchdog.restart_after,
        max_restarts=watchdog.max_restarts,
        restart_grace_s=watchdog.restart_grace_s,
        max_verifier_errors=watchdog.max_verifier_errors,
    )
