"""Goals: the supervisor wired to real sessions, the sandbox and the audit log.

``atrox.goals`` holds the supervisor and its state machine; it receives what it
needs through protocols (``atrox.goals.ports``). This module builds those from the
configuration, the way an interactive session is built:

* :class:`SessionRunner` runs each **work session** through :func:`build_session`,
  with the standard extensions plus the goal tools (``goal_complete``,
  ``goal_blocked``), the goal's per-session caps on top of ``[engine]`` (steps from
  the goal, tokens and time from what is left of its budgets, never above the
  configured caps), the goal's sticky taint, and the same permissions, guardrails,
  trust and sandbox as an interactive session. Nobody is there to approve: what
  needs approval is denied, or approved when ``permissions.unattended`` says so,
  as in headless runs.
* :class:`BackendOpener` gives the workspace's **sandbox** for ``verify.sh``: the
  Docker container of the workspace (started if needed), or the host backend when
  the configuration selects it.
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
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from atrox.app.parts import Contribution, Extension, SessionParts
from atrox.app.paths import AppPaths
from atrox.app.session import Session, Wiring, build_session
from atrox.app.standard import standard_extensions
from atrox.core import (
    AtroxConfig,
    AtroxError,
    Clock,
    GoalId,
    IdGenerator,
    IgnoredSetting,
    ProjectPermissions,
    SystemClock,
)
from atrox.core.fsutil import FileWitness
from atrox.goals import (
    GoalControl,
    GoalReport,
    GoalStore,
    GoalSupervisor,
    SessionControls,
    SupervisorSettings,
    WorkOutcome,
    WorkRequest,
    goal_tools,
)
from atrox.goals.store import WitnessFactory
from atrox.safety import (
    Actor,
    AuditLog,
    IntegrityManifest,
    SafetyError,
    TaintSource,
    workspace_id_for,
)
from atrox.sandbox import AsyncioProcessRunner, DockerBackend, ExecBackend, HostBackend

__all__ = [
    "GOAL_RULE_ID",
    "AuditRecorder",
    "BackendOpener",
    "Goals",
    "SessionRunner",
    "WorkspaceProbe",
    "goal_extension",
    "goals_root",
]

GOAL_RULE_ID: Final[str] = "goal.supervisor"
"""The audit ``rule_id`` of the supervisor's own decisions."""

_SKIPPED_DIRS: Final[frozenset[str]] = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".ruff_cache"}
)
_SKIPPED_AGENT: Final[frozenset[str]] = frozenset({"log", "logs", "goals", "inbox"})
_SKIPPED_AGENT_FILES: Final[frozenset[str]] = frozenset({"progress.md", "MEMORY.md"})
_MAX_FILES: Final[int] = 50_000
_INTERRUPT_RETRY_S: Final[float] = 0.05


def goals_root(paths: AppPaths, workspace: Path) -> Path:
    """The host directory of the goals of ``workspace``."""
    return paths.home / "goals" / workspace_id_for(workspace)


def goal_extension(report: GoalReport) -> Extension:
    """Return the extension that gives a work session the goal tools."""

    async def extension(parts: SessionParts) -> Contribution:
        del parts
        return Contribution(tools=goal_tools(report))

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
    """

    config: AtroxConfig
    workspace: Path
    ignored: Sequence[IgnoredSetting] = ()
    env: Mapping[str, str] | None = None
    project_permissions: ProjectPermissions | None = None
    project_trusted: bool = False
    wiring: Wiring | None = None
    extensions: Sequence[Extension] | None = None

    def _session(self, request: WorkRequest) -> Session:
        engine = self.config.engine
        capped = engine.model_copy(
            update={
                "max_steps": max(1, min(engine.max_steps, request.step_cap)),
                "max_turn_tokens": max(1, min(engine.max_turn_tokens, request.token_cap)),
                "max_turn_seconds": max(1.0, min(engine.max_turn_seconds, request.time_cap_s)),
            }
        )
        config = self.config.model_copy(update={"engine": capped})
        base = tuple(self.extensions) if self.extensions is not None else standard_extensions()
        taint = TaintSource.from_json(request.taint) if request.taint else None
        return build_session(
            config,
            workspace=self.workspace,
            ignored=self.ignored,
            env=self.env,
            extensions=(*base, goal_extension(request.report)),
            wiring=self.wiring,
            project_permissions=self.project_permissions,
            project_trusted=self.project_trusted,
            taint=taint,
        )

    async def run(self, request: WorkRequest, controls: SessionControls) -> WorkOutcome:
        """Run one work session; failures to start or run become an ``error`` outcome."""
        session = self._session(request)
        session_id = ""
        try:
            await session.start()
            session_id = session.session_id
            controls.bind(session_id)
            turn = asyncio.ensure_future(session.run(request.prompt))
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
            return WorkOutcome(
                session_id=session_id,
                ended=result.reason,
                text=result.text,
                steps=result.steps,
                tokens=result.input_tokens + result.output_tokens,
                taint=source.to_json() if source is not None else None,
                error=result.detail if result.reason == "error" else None,
            )
        except (AtroxError, OSError) as exc:
            return WorkOutcome(
                session_id=session_id,
                ended="error",
                error=f"the work session failed: {type(exc).__name__}: {exc}",
            )
        finally:
            await session.close()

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


@dataclass(frozen=True, slots=True)
class BackendOpener:
    """Gives the workspace's sandbox for one verifier run.

    Attributes:
        config: The configuration (``[sandbox]``, guardrails).
        workspace: The project directory.
        clock: Time source of the backend.
        backend: A backend to use instead (tests, embedders).
    """

    config: AtroxConfig
    workspace: Path
    clock: Clock
    backend: ExecBackend | None = None

    def open(self) -> AbstractAsyncContextManager[ExecBackend]:
        """Return a context manager that yields a started backend."""
        return self._open()

    @asynccontextmanager
    async def _open(self) -> AsyncIterator[ExecBackend]:
        if self.backend is not None:
            yield self.backend
            return
        sandbox = self.config.sandbox.model_copy(update={"workspace": self.workspace})
        runner = AsyncioProcessRunner(self.clock)
        if sandbox.backend == "host":
            yield HostBackend.from_config(sandbox, runner=runner, clock=self.clock)
            return
        docker = DockerBackend(
            sandbox,
            runner=runner,
            clock=self.clock,
            new_id=IdGenerator().ulid,
            protect_host_paths=self.config.guardrails.enabled,
        )
        await docker.ensure_running()
        # The container belongs to the workspace and stays up (like a session's).
        yield docker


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
    index, the goal files) and the usual caches are left out, so a session that only
    read files and wrote its handoff does not count as progress.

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
    _store: GoalStore | None = field(default=None, init=False)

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
            self._store = GoalStore(goals_root(self.paths, workspace), workspace, witness=witness)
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

    def control(self) -> GoalControl:
        """The user's operations on the goals."""
        return GoalControl(self.store, clock=self.clock, audit=self.audit)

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
        )
        settings = self.settings or SupervisorSettings(memory=self.config.memory.enabled)
        return GoalSupervisor(
            goal_id,
            store=self.store,
            runner=runner,
            sandbox=BackendOpener(
                self.config,
                workspace,
                self.clock,
                backend=self.wiring.backend if self.wiring is not None else None,
            ),
            clock=self.clock,
            audit=self.audit,
            probe=WorkspaceProbe(workspace),
            settings=settings,
        )
