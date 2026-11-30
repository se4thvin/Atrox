"""The composition root: builds one fully wired session from configuration.

This is the only place where concrete implementations of cross-layer dependencies
are constructed (``docs/ARCHITECTURE.md`` section 2, rule 5). Everything below
receives them through constructors typed as protocols.

Usage::

    loaded = load_config(project_dir=workspace)
    session = build_session(loaded.config, workspace=workspace, ignored=loaded.ignored)
    async with session:                       # start(); close() on the way out
        events = session.subscribe(name="front end")
        result = await session.run("fix the failing test")

What :meth:`Session.start` wires, in this order:

1. the **model server**: it is asked for its models first (no generation request),
   so a server that is not running is reported with advice instead of a stack
   trace, the model id is known even when the configuration names none (which is
   what selects the model profile), and a context window larger than the one the
   model is loaded with is lowered to it;
2. the **sandbox backend**: Docker is checked before anything is created;
3. the **stored session** (when resuming), the **event bus** continuing its ``seq``,
   and the **tracer** under ``<home>/traces``;
4. the sandbox container (``compose up`` from the packaged ``sandbox/`` files; its
   state changes are published as ``state.changed`` events of the machine
   ``sandbox``) and, at the same time,
5. the **extensions** (see below): memory, skills and ``AGENTS.md``, snapshots and
   the MCP servers, unless the caller brought its own;
6. the **context manager** (tier-1 masking, tier-2 compaction, cache metrics),
   the tool registry with ``ToolLimits`` from ``[tools]``, the output pipeline with
   its spill sink in the workspace, the frozen prompt prefix, the session file
   under ``<home>/sessions`` and the :class:`~atrox.engine.Agent`.

If any step fails, everything opened so far is closed again and the error is
raised; nothing is left half-open. :meth:`Session.close` undoes it all in reverse
order. The sandbox container is left running on purpose: it belongs to the
workspace, not to the session (``atrox sandbox down`` removes it). With guardrails
on, what the agent started in it (background jobs included) is killed as the
session ends, checked from the host, so nothing writes the workspace unwatched
between sessions (``_end_durable_files``); with guardrails off it is left running.

Sequence numbers after a crash
------------------------------

A resumed session's bus continues the session's ``seq``. The session file records
the next number at every turn end and on a clean close; after a crash the events of
the unfinished turn may already be in the trace with higher numbers. So the bus
starts at the higher of the stored number and the trace's last ``seq`` plus one.

Startup notices
---------------

Things the user should know that are found while wiring (a setting ignored because
the project is not trusted, guardrails off, the host backend, a context window that
had to be lowered) are :class:`Notice` values. No subscriber can exist before
``start`` returns, so they are published as ``warning`` events at the beginning of
the first turn, where every subscriber (and the trace) sees them. They are also
available at once as :attr:`Session.notices`.

The few events that are published while the session starts (the sandbox
container's ``state.changed``) reach the trace only: they take their ``seq``
numbers before a front end can subscribe, so the first event a front end sees may
have a ``seq`` above the one a new session starts with.

Extensions
----------

Later layers plug in without this module naming them: an :data:`Extension` is an
async function that receives the :class:`SessionParts` built so far (provider,
backend, bus, configuration ...) and returns a :class:`Contribution`: tools to
append to the registry, the ``AGENTS.md``, skills and memory slots of the prompt
prefix, the session's memory, a wrapper for the approval gate, a compactor, and a
function to call on close (``atrox.app.parts``). Without ``extensions`` a session
gets the standard set of ``atrox.app.standard``: memory (``memoryctl``), skills and
``AGENTS.md`` (``skillsctl``), a snapshot before every write step (``safetyctl``)
and the MCP servers behind the tool catalogue (``mcpctl``). Each of those modules
says what it wires and which warnings it can publish.

Extensions load while the sandbox container starts, so a slow part of one (MCP
servers connecting) does not add to the start-up time of the other. If either
fails, the other is cancelled and the failure is raised.

Memory at the end of a session
------------------------------

:meth:`Session.close` ends the session through the engine's ``end_session``, which
writes the handoff entry of ``progress.md`` first. The model is asked for it (one
more request, reported as ``model.*`` events with purpose ``handoff``) only if
``memory.session_end_handoff`` is ``model``, the session ran at least one tool and
its last turn ended on its own or at a limit. After an interrupt or an error
the harness writes the entry itself, so leaving is never held up. A resumed
session gets its stored goal back (``StoredSession.goal``).

Permissions
-----------

Unless an extension brings its own approval gate, every tool call is decided by the
policy engine (``atrox.safety``, ``docs/PERMISSIONS.md``): the session builds a
:class:`~atrox.safety.Policy` from ``config.permissions`` and the trusted project's
rules, a :class:`~atrox.safety.PolicyGate` that writes every decision to the audit
log under ``<home>/audit``, and hands it to the engine. Who is asked is the
``responder`` given to :func:`build_session`; without one (headless runs) whatever
needs approval is denied with a message that says so (``permissions.unattended``
can turn that into an approval). With guardrails off the same gate allows
everything and still audits. The starting state is available at once as
:attr:`Session.policy` and is published as ``policy.mode_changed`` just before the
gate's first decision (``session.started`` stays the first event of a session);
later changes are published as they happen.

The session's own lifecycle is a state machine (:class:`SessionState`).
"""

import asyncio
import contextlib
import dataclasses
import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Final, TypeVar

from atrox.app.frozen import frozen_registry
from atrox.app.hooksctl import HOOK_APPROVED_ACTION, HookRow, approve_hooks, pending_hooks
from atrox.app.integrityctl import scan_limits
from atrox.app.mcpctl import (
    ServerRow,
    TrustOutcome,
    approve_servers,
    pending_servers,
    revoke_servers,
)
from atrox.app.memoryctl import MemoryOverview, memory_overview
from atrox.app.parts import (
    Contribution,
    Extension,
    HookReload,
    JobKeeper,
    McpServerState,
    Notice,
    PluginsSummary,
    SessionParts,
    SkillsSummary,
    ToolApprovals,
    ToolChange,
)
from atrox.app.paths import AppPaths, goals_root, workspace_key
from atrox.app.pluginsctl import (
    active_plugins,
    agent_definitions,
    plugin_command_message,
    plugin_command_source,
)
from atrox.app.safetyctl import (
    RewindOutcome,
    SnapshotsOverview,
    audit_log,
    rewind_workspace,
    snapshots_overview,
)
from atrox.app.sandboxctl import check_docker, image_exists
from atrox.app.standard import standard_extensions
from atrox.app.trust import TrustedProject, TrustStore, fingerprint, read_project_config
from atrox.context import (
    DEFAULT_SPILL_DIR,
    ContextManager,
    FileOutputSink,
    OutputPipeline,
    OutputSink,
)
from atrox.core import (
    AtroxConfig,
    AtroxError,
    Clock,
    ConfigError,
    ContextConfig,
    GoalId,
    IdGenerator,
    IgnoredSetting,
    IllegalTransition,
    Message,
    ProjectPermissions,
    ProviderConfig,
    ProviderError,
    ProviderUnavailable,
    SandboxConfig,
    SandboxError,
    SessionError,
    SessionId,
    StateMachine,
    SystemClock,
    ToolSpec,
    run_blocking,
)
from atrox.core.fsutil import FileWitness
from atrox.engine import (
    DEFAULT_SYSTEM_PROMPT,
    EXPLORE_TOOL_NAME,
    LOOP_MACHINE_NAME,
    Agent,
    AgentDeps,
    AgentRunner,
    AllowAll,
    ApprovalGate,
    AuditHookRecorder,
    CompactionRequest,
    CompactionResult,
    Compactor,
    ContextHooks,
    ExploreDeps,
    ExploreTool,
    HistorySizer,
    Hooks,
    LoopState,
    Masker,
    PolicyApprovalGate,
    PromptSlot,
    QueuedMessage,
    SessionHeader,
    SessionLog,
    SessionMemory,
    SessionStore,
    StoredSession,
    TurnLimits,
    TurnResult,
    build_prefix,
)
from atrox.events import ErrorEvent, EventBus, Subscription, WarningEvent, format_ts
from atrox.extensions.plugins import PluginCommand
from atrox.goals.store import GoalStore
from atrox.goals.watchdog import NoticeKind, WatchdogNotice
from atrox.providers import ModelProfile, Provider, build_provider
from atrox.providers.health import ServerProbe, probe_server, start_hint
from atrox.safety import (
    ApprovalResponder,
    AuditLog,
    DurableFiles,
    IntegrityManifest,
    Policy,
    PolicyGate,
    QuarantinedFile,
    QuarantineListing,
    SafetyError,
    SandboxPathResolver,
    StartReport,
    TaintSource,
    TaintSources,
    TaintTracker,
    UnattendedResponder,
    check_at_start,
    inbox_occupied,
    restore_quarantined,
    workspace_id_for,
)
from atrox.sandbox import (
    AsyncioProcessRunner,
    DockerBackend,
    ExecBackend,
    HostBackend,
    JobIdentity,
    JobNotFound,
    ProcessRunner,
)
from atrox.tools import (
    BashTool,
    GlobTool,
    GrepTool,
    ReadTool,
    Tool,
    ToolContext,
    ToolLimits,
    ToolRegistry,
    default_registry,
)
from atrox.tracing import Tracer, read_trace

__all__ = [
    "SESSION_MACHINE_NAME",
    "SESSION_TRANSITIONS",
    "TRACER_QUEUE_SIZE",
    "Contribution",
    "Extension",
    "Notice",
    "Session",
    "SessionOptions",
    "SessionParts",
    "SessionState",
    "Wiring",
    "WorkspaceHold",
    "build_session",
    "resume_seq",
]

SESSION_MACHINE_NAME: Final[str] = "session"
TRACER_QUEUE_SIZE: Final[int] = 8192
"""Queue of the tracer's subscription: large, so stream deltas are never merged."""

_TAIL_BYTES: Final[int] = 256 * 1024
_NEWLINE: Final[bytes] = b"\n"
_LIMIT_REASONS: Final[frozenset[str]] = frozenset({"step_limit", "token_limit", "time_limit"})
_SINGLE_SLOTS: Final[tuple[str, ...]] = (
    "compactor",
    "masker",
    "sizer",
    "approval",
    "agents_md",
    "skills",
    "memory_index",
    "memory",
    "mcp_status",
    "skills_summary",
    "plugins_summary",
    "tool_approvals",
    "hooks",
    "reload_hooks",
    "jobs",
)
"""Contributions only one extension may make."""

_HANDOFF_BY_MODEL: Final[str] = "model"
_MODEL_STATUS_CODES: Final[Mapping[NoticeKind, str]] = MappingProxyType(
    {
        NoticeKind.WAITING: "model.waiting",
        NoticeKind.BACK: "model.back",
        NoticeKind.RESTARTING: "model.restart",
        NoticeKind.RESTARTED: "model.restarted",
        NoticeKind.RESTART_FAILED: "model.restart_failed",
        NoticeKind.RESTART_SKIPPED: "model.restart_skipped",
        NoticeKind.GAVE_UP: "model.gave_up",
    }
)
"""The ``warning`` codes of the watchdog's steps in a session (``tell_model_status``)."""
_JOBS_AT_END_S: Final[float] = 10.0
"""How long the session end waits for the list of background jobs."""
_T = TypeVar("_T")

StatusCallback = Callable[[str], None]
"""Receives one-line progress messages while a session starts."""


class SessionState(Enum):
    """Where a :class:`Session` is in its life."""

    NEW = "new"
    STARTING = "starting"
    READY = "ready"
    CLOSING = "closing"
    CLOSED = "closed"
    FAILED = "failed"


SESSION_TRANSITIONS: Final[Mapping[SessionState, frozenset[SessionState]]] = MappingProxyType(
    {
        SessionState.NEW: frozenset({SessionState.STARTING, SessionState.CLOSED}),
        SessionState.STARTING: frozenset({SessionState.READY, SessionState.FAILED}),
        SessionState.READY: frozenset({SessionState.CLOSING}),
        SessionState.CLOSING: frozenset({SessionState.CLOSED}),
        SessionState.FAILED: frozenset({SessionState.CLOSED}),
        SessionState.CLOSED: frozenset(),
    }
)
"""Legal moves: ``start`` goes NEW -> STARTING -> READY (or FAILED, after which
everything has been closed again); ``close`` goes READY -> CLOSING -> CLOSED, and
straight to CLOSED from NEW or FAILED."""


ServerProber = Callable[[ProviderConfig], Awaitable[ServerProbe]]
"""Asks a model server for its models (``atrox.providers.health.probe_server``)."""


@dataclass(frozen=True, slots=True)
class Wiring:
    """Replacements for what :func:`build_session` would construct itself.

    For tests (``ScriptedProvider``, ``FakeBackend``, a fake clock) and for programs
    that embed ATROX. Everything left ``None`` is built from the configuration.

    Attributes:
        provider: The model client to use. With one given, the model server is not
            probed and the session owns the client (it is closed with the session).
        backend: The execution backend to use. With one given, Docker is neither
            checked nor started.
        clock: The time source.
        ids: The id generator.
        runner: Runs the ``docker`` commands of the checks and of the backend.
        prober: Asks the model server for its models.
        sink: Where raw tool output is spilled.
        system_prompt: The base system prompt of a new session.
    """

    provider: Provider | None = None
    backend: ExecBackend | None = None
    clock: Clock | None = None
    ids: IdGenerator | None = None
    runner: ProcessRunner | None = None
    prober: ServerProber | None = None
    sink: OutputSink | None = None
    system_prompt: str | None = None


class _CompactOnRequest:
    """A compactor that is also due at the next safe point after :meth:`request`.

    Wraps the session's compactor so that ``Session.compact_now`` needs nothing
    from the engine: the loop asks ``due`` at every safe point and compacts
    through the same path as at the threshold.
    """

    def __init__(self, inner: Compactor) -> None:
        self._inner: Final[Compactor] = inner
        self._requests = 0

    def request(self) -> None:
        """Make the next ``due`` say yes (requests do not add up)."""
        self._requests = 1

    def due(self, history_tokens: int, history_budget_tokens: int) -> bool:
        """Yes once after a request; otherwise whatever the wrapped compactor says."""
        if self._requests:
            self._requests = 0
            return True
        return self._inner.due(history_tokens, history_budget_tokens)

    async def compact(self, request: CompactionRequest) -> CompactionResult | None:
        """Compact through the wrapped compactor."""
        return await self._inner.compact(request)


class WorkspaceHold(Enum):
    """Whether a session writes its workspace or has handed it to a goal."""

    HOLDING = "holding"
    """The session may run turns (the normal case)."""
    ASIDE = "aside"
    """A goal's sessions write the workspace; this one runs no turn (``step_aside``)."""


_HOLD_TRANSITIONS: Final[Mapping[WorkspaceHold, frozenset[WorkspaceHold]]] = MappingProxyType(
    {
        WorkspaceHold.HOLDING: frozenset({WorkspaceHold.ASIDE}),
        WorkspaceHold.ASIDE: frozenset({WorkspaceHold.HOLDING}),
    }
)


@dataclass(frozen=True, slots=True)
class SessionOptions:
    """What a session was built with besides its configuration (:attr:`Session.options`).

    Attributes:
        ignored: Settings the configuration loader skipped.
        env: The process environment.
        wiring: The replacements the session was built with.
        project_permissions: The trusted project's permission rules.
        project_trusted: Whether the user trusts the project.
        extensions: The extensions; ``None`` is the standard set.
        mode_chosen: Whether the user set ``permissions.mode`` explicitly (goals
            supervised next to the session use ``accept-edits`` otherwise).
    """

    ignored: tuple[IgnoredSetting, ...]
    env: Mapping[str, str]
    wiring: Wiring
    project_permissions: ProjectPermissions | None
    project_trusted: bool
    extensions: tuple[Extension, ...] | None
    mode_chosen: bool = False


@dataclass(frozen=True, slots=True)
class _Live:
    """Everything a started session holds."""

    agent: Agent
    bus: EventBus
    stack: AsyncExitStack
    model: str
    profile: ModelProfile | None
    context: ContextConfig
    backend: ExecBackend
    trace_path: Path | None
    session_path: Path
    resumed: bool
    policy: PolicyGate | None
    memory: SessionMemory | None
    after_turn: tuple[Callable[[], None], ...]
    deps: AgentDeps
    compaction: _CompactOnRequest | None
    mcp_status: Callable[[], tuple[McpServerState, ...]] | None
    skills_summary: SkillsSummary | None
    tool_approvals: ToolApprovals | None
    reload_hooks: HookReload | None = None
    plugins_summary: PluginsSummary | None = None
    manifest: IntegrityManifest | None = None


@dataclass(slots=True)
class _Slots:
    """The single-valued contributions, merged over all extensions."""

    tools: list[Tool] = field(default_factory=list)
    compactor: Compactor | None = None
    masker: Masker | None = None
    sizer: HistorySizer | None = None
    approval: ApprovalGate | None = None
    agents_md: PromptSlot | None = None
    skills: PromptSlot | None = None
    memory_index: PromptSlot | None = None
    memory: SessionMemory | None = None
    mcp_status: Callable[[], tuple[McpServerState, ...]] | None = None
    skills_summary: SkillsSummary | None = None
    plugins_summary: PluginsSummary | None = None
    tool_approvals: ToolApprovals | None = None
    hooks: Hooks | None = None
    reload_hooks: HookReload | None = None
    jobs: JobKeeper | None = None
    host_executed_paths: list[str] = field(default_factory=list)
    wrappers: list[Callable[[ApprovalGate], ApprovalGate]] = field(default_factory=list)
    after_turn: list[Callable[[], None]] = field(default_factory=list)


class Session:
    """One wired session: provider, sandbox, tools, bus, tracer, store and agent.

    Create it with :func:`build_session`, then ``await start()`` (or use it as an
    async context manager), subscribe a front end, and call :meth:`run`.

    One task drives the session (``start``, ``run``, ``close``); :meth:`interrupt`,
    :meth:`inject` and :meth:`queue` may be called from other tasks of the same
    event loop.

    Attributes:
        workspace: The project directory on this machine.
        paths: Where ATROX keeps its own files.
    """

    def __init__(  # noqa: PLR0913 - the composition root takes everything once
        self,
        config: AtroxConfig,
        *,
        workspace: Path,
        resume: SessionId | None,
        ignored: Sequence[IgnoredSetting],
        env: Mapping[str, str],
        extensions: Sequence[Extension] | None,
        wiring: Wiring,
        project_permissions: ProjectPermissions | None = None,
        responder: ApprovalResponder | None = None,
        project_trusted: bool = False,
        taint: TaintSource | None = None,
        mode_chosen: bool = False,
    ) -> None:
        """Remember what to build. Use :func:`build_session` instead."""
        self._inherited_taint: Final[TaintSource | None] = taint
        self._mode_chosen: Final[bool] = mode_chosen
        self._project_permissions: Final[ProjectPermissions | None] = project_permissions
        self._project_trusted: Final[bool] = project_trusted
        self._responder: Final[ApprovalResponder | None] = responder
        self.workspace: Final[Path] = workspace
        self.paths: Final[AppPaths] = AppPaths.from_config(config)
        self._config: Final[AtroxConfig] = config
        self._resume: Final[SessionId | None] = resume
        self._ignored: Final[tuple[IgnoredSetting, ...]] = tuple(ignored)
        self._env: Final[Mapping[str, str]] = env
        self._extensions: Final[tuple[Extension, ...] | None] = (
            tuple(extensions) if extensions is not None else None
        )
        self._wiring: Final[Wiring] = wiring
        self._clock: Final[Clock] = wiring.clock if wiring.clock is not None else SystemClock()
        self._ids: Final[IdGenerator] = wiring.ids if wiring.ids is not None else IdGenerator()
        self._machine: Final[StateMachine[SessionState]] = StateMachine(
            SessionState.NEW, SESSION_TRANSITIONS, name=SESSION_MACHINE_NAME
        )
        self._turn_lock: Final[asyncio.Lock] = asyncio.Lock()
        # Whether the session writes the workspace or has handed it to a goal.
        self._hold: Final[StateMachine[WorkspaceHold]] = StateMachine(
            WorkspaceHold.HOLDING, _HOLD_TRANSITIONS, name="session workspace"
        )
        self._notices: list[Notice] = []
        self._unpublished: list[Notice] = []
        self._live: _Live | None = None
        self._last: TurnResult | None = None
        # How the latest turn ended if it did not return a result: cancelled
        # ("interrupted") or raised ("error"). None after a turn that returned.
        self._abandoned: str | None = None
        self._trace_error: str | None = None

    # --- inspection -------------------------------------------------------------------

    @property
    def state(self) -> SessionState:
        """The current lifecycle state."""
        return self._machine.state

    @property
    def policy(self) -> PolicyGate | None:
        """The session's policy gate once started: mode, master switch, status.

        ``None`` before ``start`` and when an extension supplied its own approval
        gate. A front end reads ``policy.status.indicator`` for the persistent
        "GUARDRAILS OFF" label and calls ``policy.set_mode`` to change the mode.
        """
        return self._live.policy if self._live is not None else None

    @property
    def machine(self) -> StateMachine[SessionState]:
        """The lifecycle state machine (for observers and transition tests)."""
        return self._machine

    @property
    def config(self) -> AtroxConfig:
        """The configuration the session was built from."""
        return self._config

    @property
    def notices(self) -> tuple[Notice, ...]:
        """Everything found while wiring that the user should be told, in order."""
        return tuple(self._notices)

    @property
    def session_id(self) -> SessionId:
        """Id of the session. Available once started."""
        return self._started().agent.session_id

    @property
    def model(self) -> str:
        """The model id requests are made with. Available once started."""
        return self._started().model

    @property
    def profile(self) -> ModelProfile | None:
        """The model profile in use, if the provider has one. Available once started."""
        return self._started().profile

    @property
    def context(self) -> ContextConfig:
        """The context budget in effect (the window may have been lowered)."""
        return self._started().context

    @property
    def backend(self) -> ExecBackend:
        """The execution backend. Available once started."""
        return self._started().backend

    @property
    def agent(self) -> Agent:
        """The agent loop, for front ends that need more than this class offers."""
        return self._started().agent

    @property
    def history(self) -> tuple[Message, ...]:
        """The conversation so far, without the system message."""
        return self._started().agent.history

    @property
    def resumed(self) -> bool:
        """Whether this run continues a stored session."""
        return self._started().resumed

    @property
    def session_path(self) -> Path:
        """The session file. Available once started."""
        return self._started().session_path

    @property
    def trace_path(self) -> Path | None:
        """The event trace of this session, or ``None`` if tracing is off."""
        return self._started().trace_path

    @property
    def trace_error(self) -> str | None:
        """Why the tracer stopped early, if it did."""
        return self._trace_error

    @property
    def last_result(self) -> TurnResult | None:
        """How the most recent turn ended, if one has run."""
        return self._last

    @property
    def tools(self) -> tuple[ToolSpec, ...]:
        """The tools of the session, in the order the model sees them. Once started.

        Fixed for the whole session (``docs/ARCHITECTURE.md`` 6.2): extension tools
        that are not loaded are found with ``tool_search`` and run through
        ``call_tool``.
        """
        return self._started().deps.registry.specs()

    @property
    def taint_source(self) -> TaintSource | None:
        """What tainted the session (also a stored or untrusted-workspace taint), or ``None``.

        Available once started, before the first turn announces it.
        """
        taint = self._started().deps.taint
        return taint.source if taint is not None else None

    @property
    def integrity_witness(self) -> FileWitness | None:
        """The workspace's integrity manifest as this session holds it.

        Harness code that writes protected files *while this session is open* (the
        goal files of ``/goal new``) reports its writes here, so the session does
        not take them for foreign changes.
        """
        return self._started().manifest

    @property
    def memory(self) -> SessionMemory | None:
        """The session's memory (``.agent/``), or ``None`` without one. Once started."""
        return self._started().memory

    @property
    def options(self) -> "SessionOptions":
        """What the session was built with besides the configuration and workspace.

        For harness code that builds more sessions like this one: the goal
        supervisor a front end runs (``atrox.app.goalctl.Goals.for_session``).
        """
        return SessionOptions(
            ignored=self._ignored,
            env=self._env,
            wiring=self._wiring,
            project_permissions=self._project_permissions,
            project_trusted=self._project_trusted,
            extensions=self._extensions,
            mode_chosen=self._mode_chosen,
        )

    # --- one writer per workspace -----------------------------------------------------

    @property
    def stepped_aside(self) -> bool:
        """Whether the session has handed the workspace over (:meth:`step_aside`)."""
        return self._hold.state is WorkspaceHold.ASIDE

    def step_aside(self) -> None:
        """Hand the workspace over to a goal while this session stays open.

        For a front end that lets a goal's work sessions (in this process or
        another) write the workspace while it shows them: the session gives up its
        lease on the integrity manifest's session record, so the goal's sessions
        record theirs, and its own end no longer checks the files or ends the
        agent's processes, which would be the goal's then. Until
        :meth:`take_back`, the session starts no turn: there is one writer per
        workspace.

        Raises:
            IllegalTransition: If the session is not started.
            AtroxError: If a turn is running.
        """
        live = self._ready()
        if self._turn_lock.locked():
            raise AtroxError("a turn is running: the workspace cannot be handed over now")
        if self._hold.state is WorkspaceHold.ASIDE:
            return
        manifest = live.manifest
        if manifest is not None and manifest.holds_session:
            # A turn may have left background jobs: say so, the next start is careful.
            manifest.close_session(jobs_running=self._last is not None)
        self._hold.transition(WorkspaceHold.ASIDE, reason="handed to a goal")

    def active_goal(self) -> GoalId | None:
        """The goal a supervisor runs in this workspace right now (any process), if any."""
        store = GoalStore(goals_root(self.paths, self.workspace), self.workspace)
        goal: GoalId | None = store.active_goal()
        return goal

    def take_back(self) -> None:
        """Take the workspace back after :meth:`step_aside`, once no goal runs in it.

        The files are checked against the manifest as it is on disk then (with the
        goal's witnessed writes in it) at the start of the next turn.

        Raises:
            IllegalTransition: If the session is not started.
            AtroxError: If a goal's supervisor still runs in the workspace.
        """
        live = self._ready()
        if self._hold.state is not WorkspaceHold.ASIDE:
            return
        goal = self.active_goal()
        if goal is not None:
            raise AtroxError(
                f"goal {goal} runs in this workspace and is its only writer: this session "
                "starts no turn until the goal is paused or has ended"
            )
        manifest = live.manifest
        if manifest is not None:
            manifest.open_session(str(live.agent.session_id))
        self._hold.transition(WorkspaceHold.HOLDING, reason="taken back")

    # --- controls for front ends (slash commands) -------------------------------------
    #
    # Thin wrappers over the subsystems, for the TUI's /compact, /undo, /rewind,
    # /snapshots, /mcp, /memory, /skills and /trust. The same operations back the
    # `atrox` subcommands (atrox.app.safetyctl, mcpctl, memoryctl, skillsctl).

    def compact_now(self) -> bool:
        """Ask for a compaction at the next safe point.

        The engine compacts only at a safe point of a turn (before a model
        request), through the same path as at the threshold: if no turn is
        running, the compaction happens when the next one starts. Asking twice
        before it happens asks once.

        Returns:
            ``False`` if the session has no compactor, ``True`` otherwise.

        Raises:
            IllegalTransition: If the session is not started.
        """
        compaction = self._ready().compaction
        if compaction is None:
            return False
        compaction.request()
        return True

    async def undo(self, *, force: bool = False) -> RewindOutcome:
        """Take back the last write step of the agent (``atrox undo``); see :meth:`rewind`."""
        return await self.rewind(1, force=force)

    async def rewind(self, steps: int, *, force: bool = False) -> RewindOutcome:
        """Restore the workspace to before the last ``steps`` write steps (``atrox rewind``).

        The steps of every session on this workspace count, newest first. The
        state replaced is snapshotted first, so the rewind can itself be undone,
        and the restore is recorded in the audit log as the user's act. The
        conversation history is not changed: tell the model what was undone.

        Args:
            steps: How many write steps (at least 1).
            force: Also overwrite files that are in the way although no snapshot
                holds them (their content is lost).

        Raises:
            IllegalTransition: If the session is not started.
            AtroxError: If a turn is running (interrupt it first).
            NothingToUndo: If fewer than ``steps`` steps can be undone.
            SafetyError: If the restore fails; the workspace is then unchanged.
        """
        self._ready()
        if self._turn_lock.locked():
            raise AtroxError("a turn is running: interrupt it before undoing")
        # Held for the whole restore: a turn asked for meanwhile is refused (as
        # a second turn is), so no tool writes while files are put back.
        async with self._turn_lock:
            result, restored, problem = await rewind_workspace(
                self._config,
                self.workspace,
                steps,
                force=force,
                env=self._env,
                session_id=self.session_id,
            )
        return RewindOutcome(result=result, restored=restored, audit_problem=problem)

    def quarantined(self) -> QuarantineListing:
        """The rejected versions of protected files kept for this workspace, oldest first.

        Raises:
            IllegalTransition: If the session is not started.
            SafetyError: If the quarantine index is damaged.
        """
        manifest = self._started().manifest
        if manifest is None:  # pragma: no cover - every started session has one
            raise SafetyError("this session keeps no integrity manifest")
        return manifest.quarantine.listing()

    async def restore_quarantined(self, file_id: str) -> QuarantinedFile:
        r"""Put the rejected version ``file_id`` back at its path: the user's act.

        Recorded in the audit log first (``integrity.quarantine_restored``), then
        written in place and taken into the session's manifest as approved, so the
        integrity check keeps it. Tell the model if it should know.

        Raises:
            IllegalTransition: If the session is not started.
            AtroxError: If a turn is running (interrupt it first).
            SafetyError: If there is no such version or it cannot be restored.
        """
        live = self._started()
        if self._turn_lock.locked():
            raise AtroxError("a turn is running: interrupt it before restoring a file")
        manifest = live.manifest
        if manifest is None:  # pragma: no cover - every started session has one
            raise SafetyError("this session keeps no integrity manifest")
        async with self._turn_lock:
            return await asyncio.to_thread(
                restore_quarantined,
                manifest,
                file_id,
                audit=self._audit_log(),
                session_id=self.session_id,
            )

    async def snapshots(self) -> SnapshotsOverview:
        """List the workspace's snapshots and which ones undo would restore.

        Raises:
            SafetyError: If git fails or the store is busy for too long.
        """
        return await snapshots_overview(self._config, self.workspace, env=self._env)

    def mcp_status(self) -> tuple[McpServerState, ...]:
        """The live state of the session's MCP servers, by name; empty without any.

        Raises:
            IllegalTransition: If the session is not started.
        """
        status = self._started().mcp_status
        return status() if status is not None else ()

    async def memory_overview(self) -> MemoryOverview:
        """The workspace's memory: index, note and inbox counts, handoff entries.

        Read from disk, so a note written in this session is counted (the index
        in this session's prompt stays as it was at the start).

        Raises:
            MemoryStoreError: If the files cannot be read.
        """
        return await asyncio.to_thread(memory_overview, self.workspace, clock=self._clock)

    def skills_overview(self) -> SkillsSummary:
        """The skills of this session: listed ones, those held back, problems.

        Empty when skills are off or the search timed out.

        Raises:
            IllegalTransition: If the session is not started.
        """
        summary = self._started().skills_summary
        return summary if summary is not None else SkillsSummary()

    def plugins_overview(self) -> PluginsSummary:
        """The plugins of this session: loaded ones, their commands and agents.

        Raises:
            IllegalTransition: If the session is not started.
        """
        summary = self._started().plugins_summary
        return summary if summary is not None else PluginsSummary()

    def render_command(self, text: str) -> str | None:
        """Return the prompt of a plugin slash command, or ``None`` if ``text`` is none.

        ``text`` is what the user typed, e.g. ``/review-kit:review the parser``;
        the front end sends the returned prompt with :meth:`run`.

        Raises:
            IllegalTransition: If the session is not started.
        """
        found = self._plugin_command(text)
        return found[0].render(found[1]) if found is not None else None

    def plugin_message(self, text: str) -> str | None:
        """Return the message to send for a plugin slash command, or ``None`` if ``text`` is none.

        The command's rendered prompt is third-party text, so it is never sent as
        the user's own words: the message says which command the user ran and
        quotes the prompt in a fence (:func:`atrox.app.pluginsctl.plugin_command_message`),
        and it is kept like that in the history, so a resumed session shows the
        same provenance. Running one also taints the session (source
        ``plugin_command:<plugin>:<command>``; ``permissions.trusted_sources``
        can lift it, e.g. ``plugin_command:kit:*``). Send the message with :meth:`run`.

        Raises:
            IllegalTransition: If the session is not started.
        """
        found = self._plugin_command(text)
        if found is None:
            return None
        command, arguments = found
        taint = self._started().deps.taint
        if taint is not None:
            taint.observe(plugin_command_source(command), {"arguments": arguments})
        return plugin_command_message(command, arguments)

    def _plugin_command(self, text: str) -> tuple[PluginCommand, str] | None:
        """The plugin command ``text`` runs and its arguments, if it runs one."""
        if not text.startswith("/"):
            return None
        name, _, arguments = text[1:].partition(" ")
        for command in self.plugins_overview().commands:
            if command.name == name:
                return command, arguments.strip()
        return None

    async def pending_mcp_servers(self) -> tuple[ServerRow, ...]:
        """The project MCP servers waiting for approval, with their definitions.

        Show each ``definition`` and ``fingerprint``; approve with
        :meth:`approve_mcp_servers` passing the fingerprints that were shown.
        """
        return await asyncio.to_thread(pending_servers, self._config, self.workspace, env=self._env)

    async def approve_mcp_servers(self, approvals: Mapping[str, str]) -> TrustOutcome:
        """Approve project MCP servers exactly as they were shown (``atrox mcp trust``).

        The definitions are read again; a server whose fingerprint is not the
        one shown is not approved (``TrustOutcome.mismatched``): show it again.
        Takes effect from the next session on: this one's tool list is fixed.

        Args:
            approvals: ``{server name: fingerprint shown}``.

        Raises:
            OSError: If the approvals file cannot be written.
        """
        return await asyncio.to_thread(
            approve_servers, self._config, self.workspace, approvals, env=self._env
        )

    async def pending_hooks(self) -> tuple[HookRow, ...]:
        """The project hooks waiting for approval (``atrox hooks trust``), for a front end.

        Show each ``command``, ``scripts`` and ``fingerprint``; approve with
        :meth:`approve_hooks`, passing the fingerprints that were shown.
        """
        return await asyncio.to_thread(pending_hooks, self._config, self.workspace, env=self._env)

    async def approve_hooks(self, approvals: Mapping[str, str]) -> TrustOutcome:
        """Approve project hooks exactly as they were shown.

        The definitions and scripts are read again; a hook whose fingerprint is
        not the one shown is not approved (``TrustOutcome.mismatched``). In a
        started session the approved hooks run from the next hook event on.

        Args:
            approvals: ``{hook id: fingerprint shown}``.

        Raises:
            OSError: If the approvals file cannot be written.
        """
        outcome = await asyncio.to_thread(
            approve_hooks, self._config, self.workspace, approvals, env=self._env
        )
        live = self._live
        if outcome.changed and live is not None and live.reload_hooks is not None:
            gate = live.policy

            async def protect(paths: tuple[str, ...]) -> None:
                # Audited by the gate; a script of a newly approved hook is
                # always-ask from here on, like those known at the start.
                if gate is not None:
                    await gate.add_host_executed_paths(paths, by=HOOK_APPROVED_ACTION)

            await live.reload_hooks(protect)
        return outcome

    def pending_tool_changes(self) -> tuple[ToolChange, ...]:
        """MCP tools whose definition changed and that are disabled until approved.

        Raises:
            IllegalTransition: If the session is not started.
        """
        approvals = self._started().tool_approvals
        return approvals.pending() if approvals is not None else ()

    def approve_tool_change(self, tool: str, definition_hash: str) -> bool:
        """Re-enable ``tool`` with the new definition whose hash the user was shown.

        The approval is kept for later sessions.

        Returns:
            ``False`` if ``tool`` has no pending change with that hash (it
            changed again: show it again).

        Raises:
            IllegalTransition: If the session is not started.
        """
        approvals = self._started().tool_approvals
        return approvals.approve(tool, definition_hash) if approvals is not None else False

    async def revoke_mcp_servers(
        self, names: Sequence[str] = (), *, everything: bool = False
    ) -> TrustOutcome:
        """Take back approvals of project MCP servers, from the next session on.

        Raises:
            OSError: If the approvals file cannot be written.
        """
        return await asyncio.to_thread(
            revoke_servers, self._config, self.workspace, names, everything=everything
        )

    async def trust_project(self) -> TrustedProject:
        """Trust the workspace as it is now (``atrox trust``), from the next session on.

        Trust is pinned to the bytes of ``.atrox/config.toml``: if the file
        changes, the project must be trusted again. Project skills and the
        project's security-sensitive settings apply to sessions started after
        this one.

        Raises:
            AtroxError: If the trust store cannot be written.
            OSError: If the project file cannot be read.
        """

        def trust() -> TrustedProject:
            content = read_project_config(self.workspace)
            store = TrustStore(self.paths.trust_file)
            return store.trust(
                self.workspace.resolve(), format_ts(self._clock.now()), fingerprint(content)
            )

        return await asyncio.to_thread(trust)

    async def revoke_project_trust(self) -> bool:
        """Stop trusting the workspace (``atrox trust --revoke``); ``False`` if it was not."""
        store = TrustStore(self.paths.trust_file)
        return await asyncio.to_thread(store.revoke, self.workspace.resolve())

    # --- lifecycle --------------------------------------------------------------------

    async def start(self, on_status: StatusCallback | None = None) -> None:
        """Wire everything; see the module docstring for the order.

        Args:
            on_status: Called with a one-line message before each slow step (asking
                the model server, starting the sandbox), for front ends that show
                progress. No event can be subscribed to before this returns.

        Raises:
            IllegalTransition: If the session was started or closed before.
            ConfigError: If the workspace does not exist or the configuration cannot
                be used (unknown profile, missing API key ...).
            ProviderError: If the model server cannot be reached or has no model;
                the message says how to start it.
            SandboxError: If Docker is missing or the sandbox cannot be started;
                the message says what to do.
            SessionError: If the session to resume does not exist or is damaged.
            FileLockedError: If another process has the session open.
        """
        self._machine.transition(SessionState.STARTING, reason="start")
        stack = AsyncExitStack()
        try:
            live = await self._wire(stack, on_status if on_status is not None else _silent)
        except BaseException as exc:
            # Includes cancellation: an interrupted start is a failed start.
            self._machine.transition(SessionState.FAILED, reason=type(exc).__name__)
            await stack.aclose()
            raise
        self._live = live
        self._machine.transition(SessionState.READY, reason="started")

    async def close(self, reason: str | None = None, detail: str | None = None) -> None:
        """End the session and release everything it holds. Idempotent.

        A running turn is interrupted first and allowed to finish its clean-up, so
        the stored session stays valid and can be resumed.

        Args:
            reason: The ``session.ended`` reason. By default it follows the last
                turn: ``completed``, ``interrupted``, ``limit`` or ``error``; a
                turn that was cancelled counts as ``interrupted`` and one that
                raised as ``error``.
            detail: Optional human-readable detail for ``session.ended``.

        Raises:
            IllegalTransition: If the session is still starting (cancel the task
                that awaits ``start`` instead).
        """
        state = self._machine.state
        if state in (SessionState.CLOSED, SessionState.CLOSING):
            return
        live = self._live
        if live is None:
            self._machine.transition(SessionState.CLOSED, reason="never started")
            return
        self._machine.transition(SessionState.CLOSING, reason="close")
        try:
            live.agent.interrupt("the session is closing")
            async with self._turn_lock:
                ending = reason if reason is not None else self._end_reason()
                # Writes the memory handoff first (if the session has a memory),
                # and closes the agent whatever happens to it.
                await live.agent.end_session(
                    ending, detail, ask_model=self._ask_for_handoff(live, ending)
                )
        finally:
            try:
                await live.stack.aclose()
            finally:
                self._machine.transition(SessionState.CLOSED, reason="closed")

    async def __aenter__(self) -> "Session":
        """Start the session and return it."""
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the session; an exception leaving the block ends it with ``error``."""
        failed = exc is not None and not isinstance(exc, asyncio.CancelledError)
        await self.close("error" if failed else None, str(exc) if failed else None)

    # --- running ----------------------------------------------------------------------

    def subscribe(self, *, name: str = "subscriber", maxsize: int | None = None) -> Subscription:
        """Add a subscriber to the session's events; see ``EventBus.subscribe``.

        Subscribe before the first turn to receive the startup notices and
        ``session.started``.
        """
        return self._started().bus.subscribe(name=name, maxsize=maxsize)

    async def run(self, text: str) -> TurnResult:
        """Run a turn for the user message ``text``, then the queued messages.

        Messages queued with :meth:`queue` (before or during the turn) each get a
        turn of their own afterwards, in order, as long as each turn completes;
        after one that does not, the rest stay queued for the next call.

        Returns:
            How the last turn that ran ended (also :attr:`last_result`).

        Raises:
            IllegalTransition: If the session is not started, or a turn is running.
            asyncio.CancelledError: If the calling task is cancelled; the turn has
                then ended as ``interrupted`` and the session can be resumed.
        """
        live = self._ready()
        async with self._turn(live):
            self._last = await live.agent.run_turn(text)
            await self._run_queued(live)
        return self._last

    async def resume_turn(self, *, limits: TurnLimits | None = None) -> TurnResult:
        """Carry on without a new user message, after an interrupted turn.

        Args:
            limits: The turn's caps instead of ``[engine]``'s: what is left of an
                interrupted turn's budgets when a front end carries it on after an
                outage (``Agent.resume_turn``).

        Raises:
            IllegalTransition: If the session is not started, or a turn is running.
            asyncio.CancelledError: As for :meth:`run`.
        """
        live = self._ready()
        async with self._turn(live):
            self._last = await live.agent.resume_turn(limits=limits)
            await self._run_queued(live)
        return self._last

    async def _run_queued(self, live: _Live) -> None:
        """Run the queued messages after a turn that completed (see :meth:`run`)."""
        last = self._last
        if last is None or not last.completed:
            return
        results = await live.agent.run_queued()
        if results:
            self._last = results[-1]

    def interrupt(self, reason: str | None = None) -> bool:
        """Stop the running turn cleanly; it ends as ``interrupted``.

        Returns:
            ``True`` if a turn was running, ``False`` if there was nothing to stop.
        """
        live = self._live
        if live is None or self._machine.state is not SessionState.READY:
            return False
        return live.agent.interrupt(reason)

    def tell_model_status(self, notice: WatchdogNotice) -> None:
        """Publish a step of the model-server watchdog as a ``warning`` of this session.

        The front end that waits for the server (``atrox -p`` with
        ``[watchdog] interactive_wait_s``) passes this as the watchdog's ``notify``,
        so the renderer and the trace show ``model.waiting``, ``model.restart`` ...
        """
        live = self._started()
        self._warn(
            live.bus,
            _MODEL_STATUS_CODES[notice.kind],
            notice.message,
            {"attempt": notice.attempt, "problem": notice.problem, "wait_s": notice.wait_s},
        )

    def inject(self, text: str) -> None:
        """Hand the agent a message to read at its next safe point."""
        self._ready().agent.inject(text)

    def queue(self, text: str) -> QueuedMessage:
        """Hold a message for a turn of its own after the current one.

        It runs when the running turn completes (see :meth:`run`); with no turn
        running, after the next turn that :meth:`run` starts. A
        ``steering.queued`` event is published.

        Returns:
            The message with its id, for :meth:`withdraw`.
        """
        return self._ready().agent.queue(text)

    def queued(self) -> tuple[QueuedMessage, ...]:
        """The messages waiting for a turn, in the order they will run."""
        return self._started().agent.queued_messages

    def withdraw(self, message_id: str) -> bool:
        """Take a queued message back before its turn starts.

        Returns:
            ``True`` if it was still waiting, ``False`` otherwise.
        """
        return self._started().agent.withdraw(message_id)

    # --- wiring -----------------------------------------------------------------------

    async def _wire(self, stack: AsyncExitStack, status: StatusCallback) -> _Live:
        config, wiring, clock = self._config, self._wiring, self._clock
        workspace = self.workspace
        if not workspace.is_dir():
            raise ConfigError(f"workspace directory does not exist: {workspace}")
        self._note_configuration()

        # 1. The model server.
        provider, provider_config, context = await self._open_provider(status)
        stack.push_async_callback(provider.close)
        profile = _profile_of(provider)
        model = provider_config.model or "unknown"
        config = config.model_copy(update={"provider": provider_config, "context": context})

        # 2. The sandbox backend (checked, not started yet).
        runner = wiring.runner if wiring.runner is not None else AsyncioProcessRunner(self._clock)
        sandbox = config.sandbox.model_copy(update={"workspace": workspace})
        backend = await self._open_backend(sandbox, runner, guardrails=config.guardrails.enabled)

        # 3. The stored session, the bus and the tracer.
        store = SessionStore(self.paths.sessions)
        stored: StoredSession | None = None
        log: SessionLog | None = None
        first_seq = 1
        if self._resume is not None:
            stored, log = _resume_stored(store, self._resume)
            stack.callback(log.close)
            first_seq = resume_seq(stored.next_seq, self.paths.traces / f"{self._resume}.jsonl")
            self._note_resumed(stored, model)
        session_id = stored.header.session_id if stored is not None else self._ids.session_id()
        bus = EventBus(session_id, clock, first_seq=first_seq)
        trace_path = await self._open_tracer(stack, bus, session_id)

        # The protected files are checked against their manifest before any
        # extension reads them into the prompt (memory index, AGENTS.md, skills).
        manifest = await self._check_durable_files(stack, config, session_id)

        # 4. and 5. The sandbox container and, meanwhile, the extensions.
        parts = SessionParts(
            config=config,
            workspace=workspace,
            paths=self.paths,
            session_id=session_id,
            provider=provider,
            profile=profile,
            backend=backend,
            bus=bus,
            clock=clock,
            ids=self._ids,
            env=self._env,
            project_trusted=self._project_trusted,
            resumed=stored is not None,
            warn=lambda code, message, details: self._warn(bus, code, message, details),
            witness=manifest,
            # Hashed once here; the plugin, skills, hooks and MCP extensions share it.
            plugins=await asyncio.to_thread(active_plugins, self.paths.home, self._env, workspace),
        )
        registry: ToolRegistry = default_registry()
        loading = self._load_extensions(
            stack,
            parts,
            (*registry.names, EXPLORE_TOOL_NAME) if config.explore.enabled else registry.names,
        )
        if isinstance(backend, DockerBackend):
            backend.subscribe(bus.state_observer("sandbox"))
            slots = await _alongside(
                self._start_container(backend, sandbox, runner, status), loading
            )
        else:
            slots = await loading

        # 6. Context manager, pipeline, gate, tools, prompt prefix, session file, agent.
        compaction = _compaction(
            stack, slots, lambda: ContextManager(provider, bus, clock, context)
        )
        sink = (
            wiring.sink
            if wiring.sink is not None
            else FileOutputSink(
                workspace, shown_directory=f"{backend.workspace_root}/{DEFAULT_SPILL_DIR}"
            )
        )
        taint = self._taint(config, bus, session_id, stored)
        gate, approval = self._approval(
            slots.approval,
            config,
            backend,
            bus,
            session_id,
            tuple(slots.host_executed_paths),
            taint=taint,
        )
        approval = _wrapped(approval, slots.wrappers)
        registry, subagents = self._with_helpers(
            registry,
            slots,
            stored,
            plugin_agents=config.plugins.agents,
            base=ExploreDeps(
                provider=provider,
                bus=bus,
                clock=clock,
                ids=self._ids,
                pipeline=OutputPipeline(context, sink),
                tools=(),
                parent_session_id=session_id,
                model=model,
                settings=config.explore,
                engine=config.engine,
                context=context,
                profile=profile,
                approval=approval,
                store=store,
                workspace=str(workspace),
                agents_md=slots.agents_md,
                taint=taint,
                # Without a container the helper gets no shell at all.
                shell=not isinstance(backend, HostBackend),
                hooks=slots.hooks,
                hook_recorder=(
                    AuditHookRecorder(
                        audit_log(config, workspace=workspace, clock=clock), session_id
                    )
                    if slots.hooks is not None
                    else None
                ),
            ),
        )
        deps = AgentDeps(
            provider=provider,
            registry=registry,
            tool_context=ToolContext(
                backend=backend,
                clock=clock,
                limits=ToolLimits(**config.tools.model_dump()),
                workspace_root=backend.workspace_root,
                subagents=subagents,
                jobs=slots.jobs,
            ),
            pipeline=OutputPipeline(context, sink),
            bus=bus,
            clock=clock,
            ids=self._ids,
            config=config.engine,
            context=context,
            profile=profile,
            approval=approval,
            compactor=compaction,
            masker=slots.masker,
            sizer=slots.sizer,
            memory=slots.memory,
            hooks=slots.hooks,
            hook_recorder=(
                AuditHookRecorder(audit_log(config, workspace=workspace, clock=clock), session_id)
                if slots.hooks is not None
                else None
            ),
            taint=taint,
            durable=self._durable_files(
                stack,
                manifest,
                backend,
                bus,
                session_id,
                gate,
                taint,
                slots.host_executed_paths,
                slots.jobs,
            ),
        )
        if stored is not None:
            # A fork that never ran is a new session with a history, not a resumed one.
            resumed = bool(stored.turns) or stored.header.parent_relation != "fork"
            agent = Agent(
                deps,
                stored.header,
                history=stored.messages,
                log=log,
                resumed=resumed,
                goal=stored.goal,
            )
        else:
            header = SessionHeader(
                session_id=session_id,
                created_at=format_ts(clock.now()),
                model=model,
                prefix=build_prefix(
                    registry.specs(),
                    system_prompt=(
                        wiring.system_prompt
                        if wiring.system_prompt is not None
                        else DEFAULT_SYSTEM_PROMPT
                    ),
                    agents_md=slots.agents_md,
                    memory_index=slots.memory_index,
                    skills=slots.skills,
                ),
                profile=profile.name if profile is not None else None,
                workspace=str(workspace),
            )
            log = await run_blocking(store.create, header)
            stack.callback(log.close)
            resumed = False
            agent = Agent(deps, header, log=log)
        return _Live(
            agent=agent,
            bus=bus,
            stack=stack,
            model=model,
            profile=profile,
            context=context,
            backend=backend,
            trace_path=trace_path,
            session_path=store.path(session_id),
            resumed=resumed,
            policy=gate,
            memory=slots.memory,
            after_turn=tuple(slots.after_turn),
            deps=deps,
            compaction=compaction,
            mcp_status=slots.mcp_status,
            skills_summary=slots.skills_summary,
            tool_approvals=slots.tool_approvals,
            reload_hooks=slots.reload_hooks,
            plugins_summary=slots.plugins_summary,
            manifest=manifest,
        )

    @staticmethod
    def _with_helpers(
        registry: ToolRegistry,
        slots: _Slots,
        stored: StoredSession | None,
        *,
        base: ExploreDeps,
        plugin_agents: bool,
    ) -> tuple[ToolRegistry, AgentRunner | None]:
        """Return the session's registry and the runner of the plugins' agents.

        The registry is the built-in tools, ``explore`` (unless it is switched
        off) and the extensions' tools. The runner (``None`` without runnable
        plugin agents, or with ``plugins.agents`` off) reaches the plugins'
        ``agent`` tool through ``ToolContext.subagents``.
        """
        helpers, helper_slots = _helpers(base)
        if helpers.settings.enabled:
            registry = registry.extended((ExploreTool(helpers, slots=helper_slots),))
        runner = (
            _plugin_agents(helpers, helper_slots, slots.plugins_summary) if plugin_agents else None
        )
        return _session_registry(registry, slots.tools, stored), runner

    def _approval(  # noqa: PLR0913, PLR0917 - the parts of the gate
        self,
        contributed: ApprovalGate | None,
        config: AtroxConfig,
        backend: ExecBackend,
        bus: EventBus,
        session_id: SessionId,
        host_executed: tuple[str, ...] = (),
        taint: TaintTracker | None = None,
    ) -> tuple[PolicyGate | None, ApprovalGate | None]:
        """Return the session's policy gate (if it has one) and the engine's approval gate."""
        if contributed is not None:
            # An extension's own gate. Guardrails off: nothing may deny a call.
            if taint is not None:
                taint.set_gating(config.guardrails.enabled)
            return None, contributed if config.guardrails.enabled else None
        gate = self._open_policy(config, backend, bus, session_id, host_executed, taint)
        # `session.started` must stay the first event, so the starting state is
        # published just before the gate's first decision. The session's own
        # notice says "guardrails off" (and more, such as the host backend).
        gate.announce_before_first_decision(warn=False)
        return gate, PolicyApprovalGate(gate)

    def _taint(
        self,
        config: AtroxConfig,
        bus: EventBus,
        session_id: SessionId,
        stored: StoredSession | None,
    ) -> TaintTracker:
        """Build the session's taint tracker (``atrox.safety.taint``).

        A stored session that was tainted stays tainted, and so does a new one
        given a taint to inherit (a goal's later work sessions, ``atrox.goals``). A
        session in a workspace the user has not trusted starts tainted
        (``permissions.workspace`` = ``auto``), or as ``permissions.workspace`` says.
        """
        sources = TaintSources(config.permissions.trusted_sources)
        initial = stored.taint.source if stored is not None and stored.taint else None
        if initial is None:
            initial = self._inherited_taint
        inherited = initial is not None
        if initial is None and self._workspace_untrusted(config):
            initial = TaintSources.workspace(str(self.workspace))
        return TaintTracker(
            sources,
            bus=bus,
            session_id=session_id,
            audit=self._audit_log(),
            initial=initial,
            inherited=inherited,
            inbox_occupied=inbox_occupied(self.workspace),
        )

    def _workspace_untrusted(self, config: AtroxConfig) -> bool:
        setting = config.permissions.workspace
        if setting == "auto":
            return not self._project_trusted
        return setting == "untrusted"

    def _durable_files(  # noqa: PLR0913, PLR0917 - the collaborators of the check
        self,
        stack: AsyncExitStack,
        manifest: IntegrityManifest,
        backend: ExecBackend,
        bus: EventBus,
        session_id: SessionId,
        gate: PolicyGate | None,
        taint: TaintTracker | None,
        scripts: Sequence[str],
        jobs: JobKeeper | None = None,
    ) -> DurableFiles:
        """The session's check of the memory, instruction and host-executed files.

        It checks once more when the session ends, then (guardrails on) ends what
        the agent left running and records whether anything survived
        (``_end_durable_files``).
        """
        enabled = self._config.guardrails.enabled
        hook_scripts = tuple(scripts)
        durable_guardrails: Callable[[], bool] = (
            (lambda: gate.status.guardrails) if gate is not None else (lambda: enabled)
        )
        durable = DurableFiles(
            manifest,
            bus=bus,
            session_id=session_id,
            ids=self._ids,
            guardrails=durable_guardrails,
            audit=self._audit_log(),
            taint=taint,
            gate=gate,
            # The scripts of the configured hooks, and of hooks approved meanwhile.
            host_paths=(
                (lambda: (*hook_scripts, *gate.host_executed_paths))
                if gate is not None
                else (lambda: hook_scripts)
            ),
        )
        stack.push_async_callback(
            _end_durable_files,
            manifest,
            durable,
            backend,
            durable_guardrails,
            jobs.spared if jobs is not None else frozenset,
            lambda: self._hold.state is WorkspaceHold.ASIDE,
        )
        return durable

    async def _check_durable_files(
        self, stack: AsyncExitStack, config: AtroxConfig, session_id: SessionId
    ) -> IntegrityManifest:
        """Open the workspace's integrity manifest and verify the files against it.

        What changed since the last session is reported as notices (published with
        the first turn); see ``atrox.safety.integrity.check_at_start``. The scan
        and the manifest's saves run in a worker thread; the start awaits them, so
        nothing is loaded before the files are checked.

        Raises:
            SafetyError: If the stored manifest is damaged.
        """
        manifest, report = await run_blocking(self._open_manifest, config, session_id)
        # A start that fails later still ends the session record (no jobs then).
        stack.push_async_callback(run_blocking, manifest.close_session, jobs_running=False)
        if report.host_changed:
            # One line, whatever happened to them; the notices below say what.
            self._note(
                "integrity.host_changed",
                f"host-executed files changed since the last session: "
                f"{', '.join(report.host_changed)}",
                paths=list(report.host_changed),
            )
        if report.restored:
            why = "; ".join(report.unsettled) or "a background job or another program"
            self._note(
                "integrity.restored",
                f"{', '.join(report.restored)} changed outside ATROX since the last session "
                f"({why}); the change was undone before anything was loaded",
                paths=list(report.restored),
                unsettled=list(report.unsettled),
                quarantined=list(report.quarantined),
            )
        if report.kept:
            self._note(
                "integrity.changed",
                f"{', '.join(report.kept)} changed since the last session; taken as your edit",
                paths=list(report.kept),
            )
        if report.failed:
            self._note(
                "integrity.unrestorable",
                f"{', '.join(report.failed)} changed since the last session and could not "
                "be restored",
                paths=list(report.failed),
            )
        return manifest

    def _open_manifest(
        self, config: AtroxConfig, session_id: SessionId
    ) -> tuple[IntegrityManifest, StartReport]:
        """Open the manifest, record the session in it and check the files (blocking)."""
        manifest = IntegrityManifest(
            self.paths.integrity / workspace_id_for(self.workspace),
            self.workspace,
            limits=scan_limits(config),
        )
        manifest.open_session(session_id)
        try:
            report = check_at_start(
                manifest,
                guardrails=config.guardrails.enabled,
                audit=self._audit_log(),
                session_id=session_id,
            )
        except BaseException:
            manifest.close_session(jobs_running=False)
            raise
        return manifest, report

    def _audit_log(self) -> AuditLog:
        return AuditLog(
            self.paths.audit, clock=self._clock, workspace_id=workspace_id_for(self.workspace)
        )

    def _open_policy(  # noqa: PLR0913, PLR0917 - the parts of the gate
        self,
        config: AtroxConfig,
        backend: ExecBackend,
        bus: EventBus,
        session_id: SessionId,
        host_executed: tuple[str, ...] = (),
        taint: TaintTracker | None = None,
    ) -> PolicyGate:
        """Build the policy gate: rules, audit log, responder, path resolver.

        Raises:
            ConfigError: If a permission rule in the configuration is not valid.
        """
        # A backend handed in (tests, embedders) is taken to isolate; the host
        # backend this session builds itself does not.
        on_host = isinstance(backend, HostBackend)
        policy = Policy(
            config.permissions,
            self._project_permissions,
            sandboxed=not on_host,
            host_executed_paths=host_executed,
        )
        responder = (
            self._responder
            if self._responder is not None
            else UnattendedResponder(config.permissions.unattended)
        )
        return PolicyGate(
            policy,
            audit=self._audit_log(),
            bus=bus,
            session_id=session_id,
            responder=responder,
            resolver=SandboxPathResolver(backend),
            guardrails=config.guardrails.enabled,
            taint=taint,
        )

    def _note_configuration(self) -> None:
        """Record the notices that follow from the configuration alone."""
        config = self._config
        for setting in self._ignored:
            self._note(
                "config.ignored_setting",
                f"ignored {setting.key} from {setting.source}: {setting.reason}",
                key=setting.key,
                source=setting.source,
                reason=setting.reason,
            )
        if (
            config.guardrails.enabled
            and config.permissions.workspace == "auto"
            and not self._project_trusted
        ):
            self._note(
                "taint.untrusted_workspace",
                "this workspace is not trusted, so the session starts tainted: every "
                "outward-facing or host-executed action needs your approval each time "
                "(denied in a headless run) and memory writes go to .agent/inbox/. "
                f"If you trust this project, run `atrox trust {self.workspace}`.",
                workspace=str(self.workspace),
            )
        host = config.sandbox.backend == "host" and self._wiring.backend is None
        if not config.guardrails.enabled:
            self._note(
                "guardrails.off",
                "GUARDRAILS OFF: approval prompts, taint gating and the policy engine are "
                "bypassed; every tool call runs without asking. "
                + (
                    "The sandbox is off too (host backend): the agent has your user's "
                    "full access to this machine."
                    if host
                    else "The sandbox, loop guards and resource caps stay active."
                ),
                sandbox=config.sandbox.backend,
            )
        if host:
            self._note(
                "sandbox.host",
                "host backend: commands run directly on this machine as your user, with "
                "no isolation"
                + (
                    "; on native Windows only `bash` works (the file and search tools "
                    "need a POSIX shell)"
                    if os.name == "nt"
                    else ""
                ),
                workspace=str(self.workspace),
            )

    async def _open_provider(
        self, status: StatusCallback
    ) -> tuple[Provider, ProviderConfig, ContextConfig]:
        """Build the model client; the context configuration as the model profile completes it."""
        provider, config, context = await self._probe_provider(status)
        return provider, config, _profile_context(context, _profile_of(provider))

    async def _probe_provider(
        self, status: StatusCallback
    ) -> tuple[Provider, ProviderConfig, ContextConfig]:
        """Probe the model server, resolve the model id and build the client."""
        config = self._config.provider
        context = self._config.context
        if self._wiring.provider is not None:
            return self._wiring.provider, config, context
        status(f"checking the model server at {config.base_url}")
        prober = self._wiring.prober
        probe = (
            await prober(config)
            if prober is not None
            else await probe_server(config, env=self._env)
        )
        if config.kind == "anthropic":
            # The API key check and the default model are the factory's business; an
            # unreachable API is reported when the first request fails, with retries.
            if probe.unauthorized:
                raise ProviderError(
                    f"the Claude API refused the key in {config.api_key_env} ({probe.detail})"
                )
            return build_provider(config, self._clock, env=self._env), config, context
        if probe.unauthorized:
            raise ProviderError(
                f"the model server at {config.base_url} refused the request ({probe.detail}); "
                "set provider.api_key_env to the environment variable holding its API key"
            )
        if not probe.reachable:
            detail = f" ({probe.detail})" if probe.detail else ""
            raise ProviderUnavailable(f"{start_hint(config.base_url)}{detail}")
        chosen = probe.find(config.model) if config.model else probe.pick_model()
        if config.model is None:
            if chosen is None:
                raise ProviderUnavailable(
                    f"the model server at {config.base_url} lists no chat model; load one "
                    "(LM Studio: `lms load <model>`) or name it with --model"
                )
            config = config.model_copy(update={"model": chosen.id})
        elif chosen is None and probe.models:
            listed = ", ".join(model.id for model in probe.models)
            self._note(
                "provider.model_not_listed",
                f"the model server does not list {config.model!r} (it has: {listed}); "
                "some servers answer with whatever model is loaded",
                model=config.model,
                listed=[model.id for model in probe.models],
            )
        if chosen is not None:
            if chosen.loaded is False:
                self._note(
                    "provider.model_not_loaded",
                    f"{chosen.id} is not loaded; the server loads it on the first request, "
                    "which can take a while",
                    model=chosen.id,
                )
            context = self._fit_context(context, chosen.id, chosen.context_length)
        return build_provider(config, self._clock, env=self._env), config, context

    def _fit_context(
        self, context: ContextConfig, model: str, loaded_tokens: int | None
    ) -> ContextConfig:
        """Lower the context window to what the model is loaded with, if it is less."""
        if loaded_tokens is None or loaded_tokens >= context.window_tokens:
            return context
        if loaded_tokens <= context.output_reserve:
            raise ConfigError(
                f"{model} is loaded with a context of {loaded_tokens} tokens, which is not "
                f"more than context.output_reserve ({context.output_reserve}); load it with "
                "a larger context or lower the reserve"
            )
        self._note(
            "context.window_lowered",
            f"context.window_tokens is {context.window_tokens} but {model} is loaded with "
            f"{loaded_tokens}; using {loaded_tokens}",
            configured=context.window_tokens,
            loaded=loaded_tokens,
        )
        return context.model_copy(update={"window_tokens": loaded_tokens})

    async def _open_backend(
        self, sandbox: SandboxConfig, runner: ProcessRunner, *, guardrails: bool
    ) -> ExecBackend:
        """Build the backend the configuration asks for; Docker is checked first.

        With guardrails on, the container mounts the files the host runs read-only.
        """
        if self._wiring.backend is not None:
            return self._wiring.backend
        if sandbox.backend == "host":
            return HostBackend.from_config(sandbox, runner=runner, clock=self._clock)
        await check_docker(runner)
        return DockerBackend(
            sandbox,
            runner=runner,
            clock=self._clock,
            new_id=self._ids.ulid,
            protect_host_paths=guardrails,
        )

    async def _start_container(
        self,
        backend: DockerBackend,
        sandbox: SandboxConfig,
        runner: ProcessRunner,
        status: StatusCallback,
    ) -> None:
        if not await image_exists(sandbox, runner):
            status(
                f"building the sandbox image {sandbox.image} (first start only; this can "
                "take several minutes)"
            )
        else:
            status(f"starting the sandbox container {backend.container_name}")
        try:
            await backend.ensure_running()
        except SandboxError as exc:
            raise SandboxError(
                f"the sandbox could not be started: {exc}\n"
                "Try `atrox sandbox up --build`, see `atrox doctor`, or run with "
                "`--sandbox host` (no isolation)."
            ) from exc

    async def _open_tracer(
        self, stack: AsyncExitStack, bus: EventBus, session_id: SessionId
    ) -> Path | None:
        """Start tracing ``bus``; register closing the bus and waiting for the tracer."""
        if not self._config.tracing.enabled:
            stack.callback(bus.close)
            return None
        tracer = Tracer(self.paths.traces, session_id, max_bytes=self._config.tracing.max_bytes)
        subscription = bus.subscribe(name="tracer", maxsize=TRACER_QUEUE_SIZE)
        task = asyncio.create_task(tracer.run(subscription), name=f"tracer:{session_id}")
        task.add_done_callback(lambda done: self._tracer_done(done, bus))
        stack.push_async_callback(_close_bus, bus, task)
        # Let the tracer open its files, so a locked or unwritable trace fails the
        # start instead of going unnoticed.
        await asyncio.sleep(0)
        if task.done():
            task.result()
        return tracer.events_path

    def _tracer_done(self, task: "asyncio.Task[None]", bus: EventBus) -> None:
        """Say on the bus that the tracer died; nothing else would."""
        if task.cancelled():
            return
        error = task.exception()
        if error is None:
            return
        self._trace_error = f"{type(error).__name__}: {error}"
        with contextlib.suppress(AtroxError):
            bus.publish(
                ErrorEvent(
                    code="trace.failed",
                    message=f"the tracer stopped: {error}",
                    error_type=type(error).__name__,
                )
            )

    async def _load_extensions(
        self, stack: AsyncExitStack, parts: SessionParts, builtin: Sequence[str]
    ) -> _Slots:
        """Ask every extension for its contribution, in order, and merge them."""
        slots = _Slots()
        extensions = self._extensions if self._extensions is not None else standard_extensions()
        for extension in extensions:
            names = (*builtin, *(tool.spec.name for tool in slots.tools))
            contribution = await extension(dataclasses.replace(parts, tool_names=names))
            if contribution.close is not None:
                stack.push_async_callback(contribution.close)
            slots.tools.extend(contribution.tools)
            slots.host_executed_paths.extend(contribution.host_executed_paths)
            if contribution.approval_wrapper is not None:
                slots.wrappers.append(contribution.approval_wrapper)
            if contribution.after_turn is not None:
                slots.after_turn.append(contribution.after_turn)
            for name in _SINGLE_SLOTS:
                value = getattr(contribution, name)
                if value is None:
                    continue
                if getattr(slots, name) is not None:
                    raise ConfigError(f"two extensions provide a {name.replace('_', ' ')}")
                setattr(slots, name, value)
        return slots

    def _note_resumed(self, stored: StoredSession, model: str) -> None:
        header = stored.header
        if stored.torn:
            self._note(
                "session.torn_line",
                "the session file ended in a half-written line (a crash); it was removed",
                session_id=header.session_id,
            )
        if header.workspace is not None and workspace_key(header.workspace) != workspace_key(
            self.workspace
        ):
            self._note(
                "session.workspace_changed",
                f"this session was started in {header.workspace}; continuing it in "
                f"{self.workspace}",
                stored=header.workspace,
                current=str(self.workspace),
            )
        if header.model != model:
            self._note(
                "session.model_changed",
                f"this session was started with {header.model}; continuing with {model}",
                stored=header.model,
                current=model,
            )

    # --- helpers ----------------------------------------------------------------------

    def _note(self, code: str, message: str, **details: Any) -> None:
        notice = Notice(code=code, message=message, details=MappingProxyType(details))
        self._notices.append(notice)
        self._unpublished.append(notice)

    def _warn(self, bus: EventBus, code: str, message: str, details: Mapping[str, Any]) -> None:
        """Tell the user something that stops nothing (``SessionParts.warn``).

        Until the session is ready nobody can be subscribed, so it becomes a
        notice (published when the first turn starts); afterwards it is
        published at once. A closing bus is not an error: the words are lost.
        """
        if self._machine.state is SessionState.STARTING:
            self._note(code, message, **details)
            return
        with contextlib.suppress(AtroxError):
            bus.publish(WarningEvent(code=code, message=message, details=dict(details)))

    def _ask_for_handoff(self, live: _Live, ending: str) -> bool:
        """Whether the model may be asked for the handoff entry at session end."""
        memory = live.memory
        if memory is None or ending not in ("completed", "limit"):
            return False  # nobody to hand over to, or the user is waiting to leave
        if self._config.memory.session_end_handoff != _HANDOFF_BY_MODEL:
            return False
        # A session that ran no tool has nothing a model request would be worth.
        return bool(getattr(memory, "actions", ()))

    def _publish_notices(self, bus: EventBus) -> None:
        pending, self._unpublished = self._unpublished, []
        for notice in pending:
            bus.publish(
                WarningEvent(code=notice.code, message=notice.message, details=dict(notice.details))
            )

    @contextlib.asynccontextmanager
    async def _turn(self, live: _Live) -> AsyncIterator[None]:
        """Hold the turn lock for one turn, publishing pending notices first."""
        if self._turn_lock.locked():
            # A second turn must fail at once, as the engine's own check does, not
            # queue up behind the running one.
            raise IllegalTransition(LOOP_MACHINE_NAME, live.agent.state, LoopState.AWAITING_MODEL)
        async with self._turn_lock:
            # One writer per workspace: no turn while a goal holds it (raises).
            self.take_back()
            self._publish_notices(live.bus)
            try:
                yield
            except asyncio.CancelledError:
                # The engine has ended the turn as interrupted; no TurnResult
                # reached us, so remember it for `session.ended`.
                self._abandoned = "interrupted"
                raise
            except BaseException:
                self._abandoned = "error"
                raise
            else:
                self._abandoned = None
            finally:
                for callback in live.after_turn:
                    callback()

    def _end_reason(self) -> str:
        if self._abandoned is not None:
            return self._abandoned
        last = self._last
        if last is None or last.completed:
            return "completed"
        if last.reason == "interrupted":
            return "interrupted"
        return "limit" if last.reason in _LIMIT_REASONS else "error"

    def _started(self) -> _Live:
        if self._live is None:
            raise IllegalTransition(SESSION_MACHINE_NAME, self._machine.state, SessionState.READY)
        return self._live

    def _ready(self) -> _Live:
        live = self._live
        if live is None or self._machine.state is not SessionState.READY:
            raise IllegalTransition(SESSION_MACHINE_NAME, self._machine.state, SessionState.READY)
        return live


def build_session(  # noqa: PLR0913 - independent keyword options
    config: AtroxConfig,
    *,
    workspace: Path,
    resume: SessionId | None = None,
    ignored: Sequence[IgnoredSetting] = (),
    env: Mapping[str, str] | None = None,
    extensions: Sequence[Extension] | None = None,
    wiring: Wiring | None = None,
    project_permissions: ProjectPermissions | None = None,
    responder: ApprovalResponder | None = None,
    project_trusted: bool = False,
    taint: TaintSource | None = None,
    mode_chosen: bool = False,
) -> Session:
    """Describe a session for ``config``; nothing is opened until it is started.

    Args:
        config: The loaded configuration.
        workspace: The project directory the agent works on. It is what the sandbox
            mounts at ``/workspace`` (``sandbox.workspace`` in the configuration is
            replaced by it).
        resume: Id of a stored session to continue; ``None`` starts a new one.
        ignored: Settings the configuration loader skipped
            (``LoadedConfig.ignored``); each becomes a warning.
        env: The environment API keys are read from. Defaults to ``os.environ``.
        extensions: Functions that add tools, prompt slots, memory, a compactor
            or an approval gate; see the module docstring. ``None`` (the default)
            is the standard set of ``atrox.app.standard``: memory, skills and
            ``AGENTS.md``, snapshots and MCP servers. An empty sequence gives a
            bare session.
        wiring: Replacements for what would be constructed (tests).
        project_permissions: The permission rules of a trusted project file
            (``LoadedConfig.project_permissions``).
        responder: Puts approval requests before a person (the TUI). ``None``
            for a run where nobody can be asked: what needs approval is then
            denied, or approved if ``permissions.unattended`` says so.
        project_trusted: Whether the user has trusted the project (``atrox trust``
            or ``--trust-project``); project skills load only then.
        taint: A taint the new session starts with, as if inherited (the sticky
            taint of a goal whose earlier session was tainted).
        mode_chosen: Whether the user set ``permissions.mode`` explicitly
            (``SessionOptions.mode_chosen``; read by goals supervised alongside).

    Returns:
        The session, in state ``NEW``. ``await session.start()`` wires it.
    """
    return Session(
        config,
        workspace=workspace.resolve(),
        resume=resume,
        ignored=ignored,
        env=os.environ if env is None else env,
        extensions=extensions,
        wiring=wiring if wiring is not None else Wiring(),
        project_permissions=project_permissions,
        responder=responder,
        project_trusted=project_trusted,
        taint=taint,
        mode_chosen=mode_chosen,
    )


async def _alongside(first: Coroutine[Any, Any, None], second: Coroutine[Any, Any, _T]) -> _T:
    """Run two start-up steps at the same time and return the second one's result.

    If either fails (or the caller is cancelled), the other is cancelled and
    awaited, so it can clean up, before the failure is raised. With both failing
    the first step's error wins.
    """
    one: asyncio.Task[None] = asyncio.ensure_future(first)
    two: asyncio.Task[_T] = asyncio.ensure_future(second)
    try:
        await asyncio.wait({one, two}, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        for task in (one, two):
            if not task.done():
                task.cancel()
        await asyncio.gather(one, two, return_exceptions=True)
    for task in (one, two):
        if not task.cancelled():
            error = task.exception()
            if error is not None:
                raise error
    return two.result()


def _resume_stored(store: SessionStore, session_id: SessionId) -> tuple[StoredSession, SessionLog]:
    """Open a stored session to continue it; a subagent's session is refused.

    A subagent's session only exists inside its parent's tool call.

    Raises:
        SessionError: If the session does not exist, is damaged or open elsewhere,
            or is a subagent's.
    """
    header = store.header(session_id)
    if header.parent_relation == "subagent":
        raise SessionError(
            f"{session_id} is the session of a subagent of {header.parent_session_id}; "
            "it cannot be resumed on its own (resume its parent instead)"
        )
    return store.resume(session_id)


def _helpers(base: ExploreDeps) -> tuple[ExploreDeps, asyncio.Semaphore]:
    """What the session's read-only helpers (``explore``, plugin agents) are built from.

    ``base`` holds the session's parts; the helpers get new instances of the
    read-only built-ins and ``bash`` (which they restrict), and a context manager
    of their own for each run. They share one semaphore of ``explore.concurrency``
    slots, so on a single-slot server one helper runs at a time.
    """
    provider, clock, context = base.provider, base.clock, base.context
    deps = dataclasses.replace(
        base,
        tools=(ReadTool(), GrepTool(), GlobTool(), BashTool()),
        context_hooks=lambda child_bus: ContextHooks(
            ContextManager(provider, child_bus, clock, context)
        ),
    )
    return deps, asyncio.Semaphore(base.settings.concurrency)


def _plugin_agents(
    helpers: ExploreDeps, helper_slots: asyncio.Semaphore, summary: PluginsSummary | None
) -> AgentRunner | None:
    """The runner of the plugins' read-only agents, if the session has any to run."""
    if summary is None:
        return None
    definitions = agent_definitions(summary.agents)
    if not definitions:
        return None
    return AgentRunner(helpers, definitions, slots=helper_slots)


def _session_registry(
    builtin: ToolRegistry, tools: Sequence[Tool], stored: StoredSession | None
) -> ToolRegistry:
    """The built-in tools and the extensions'; for a resume, as the stored prefix has them."""
    registry = builtin.extended(tools) if tools else builtin
    if stored is not None:
        # The stored prefix wins: the same tool definitions, whatever connected.
        registry = frozen_registry(registry, stored.header.prefix.tools)
    return registry


def _compaction(
    stack: AsyncExitStack, slots: _Slots, manager: Callable[[], ContextManager]
) -> _CompactOnRequest | None:
    """Give the session the context manager unless an extension brought a compactor."""
    if slots.compactor is None:
        _add_context_manager(stack, slots, manager())
    return _CompactOnRequest(slots.compactor) if slots.compactor is not None else None


def _add_context_manager(stack: AsyncExitStack, slots: _Slots, manager: ContextManager) -> None:
    """Make ``manager`` the session's compactor, masker and sizer."""
    # The handoff before a compaction is the engine loop's (it needs the loop's
    # model request), so the manager was given no hook of its own.
    stack.callback(manager.close)
    hooks = ContextHooks(manager)
    slots.compactor, slots.masker, slots.sizer = hooks, hooks, hooks
    # Cache warnings about a turn's last request appear with the turn, not the next.
    slots.after_turn.append(manager.poll)


def _wrapped(
    approval: ApprovalGate | None, wrappers: Sequence[Callable[[ApprovalGate], ApprovalGate]]
) -> ApprovalGate | None:
    """Apply the extensions' gate wrappers, the first extension's outermost."""
    if not wrappers:
        return approval
    # Something must happen between approval and execution (a snapshot), also
    # when nothing decides: the allow-everything gate is wrapped then.
    gate: ApprovalGate = approval if approval is not None else AllowAll()
    for wrap in reversed(wrappers):
        gate = wrap(gate)
    return gate


def resume_seq(stored_next_seq: int, trace_path: str | os.PathLike[str]) -> int:
    """Return the ``seq`` a resumed session's first new event must get.

    The higher of the number the session file recorded and the last ``seq`` in the
    session's trace plus one (see the module docstring). A missing, empty or
    unreadable trace leaves the stored number.
    """
    last = _last_trace_seq(Path(trace_path))
    return max(stored_next_seq, last + 1) if last is not None else stored_next_seq


def _last_trace_seq(path: Path) -> int | None:
    """Return the ``seq`` of the last complete line of a trace, reading only its end."""
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _TAIL_BYTES))
            tail = handle.read()
    except OSError:
        return None
    lines = tail.split(_NEWLINE)[:-1]  # what follows the last newline is a torn line
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            seq = json.loads(line).get("seq")
        except (ValueError, AttributeError):
            break
        if isinstance(seq, int) and not isinstance(seq, bool):
            return seq
        break
    # The end did not hold one whole line (a very long event): read it all.
    try:
        return max((envelope.seq for envelope in read_trace(path)), default=None)
    except (AtroxError, OSError):
        return None


async def _end_durable_files(  # noqa: PLR0913, PLR0917 - the collaborators of the end
    manifest: IntegrityManifest,
    durable: DurableFiles,
    backend: ExecBackend,
    guardrails: Callable[[], bool],
    spared: Callable[[], frozenset[JobIdentity]] = frozenset,
    aside: Callable[[], bool] = lambda: False,
) -> None:
    """At session end: a last check of the protected files, then the session record.

    Whether anything the agent started is still alive decides how the next session
    start treats the changes it finds (``IntegrityManifest.unsettled``). It is
    found out from the host, never from files the agent can write: for the Docker
    sandbox with ``docker top``. With guardrails on, the agent's processes are
    killed first (the container keeps running), and the session counts as ended
    cleanly only if none survived. When it cannot be found out, they are assumed
    to run.

    Args:
        manifest: The workspace's manifest; gets the session record.
        durable: The session's integrity check (one last run).
        backend: The sandbox.
        guardrails: Whether guardrails are on now.
        spared: The seam for goals (#30): background jobs the *harness* recorded,
            host-side, as owned by a goal, which may outlive the session. Never
            filled from anything the agent can write. A spared job is not killed,
            but it counts as running: the session did not end cleanly, so every
            change it makes to a protected file before the next session is
            foreign unless a person approves it. A goal's work session fills it
            from its :class:`~atrox.app.parts.JobKeeper`; the default spares none.
        aside: Whether the session has handed the workspace to a goal
            (``Session.step_aside``): then nothing is checked or ended here.
    """
    if aside():
        # The session stepped aside (``Session.step_aside``): the workspace and the
        # agent's processes are a goal's now.
        return
    with contextlib.suppress(AtroxError, OSError):
        durable.verify("as the session ends")
        durable.restore_pending()  # nobody is left to ask about an instruction change
    try:
        running = await asyncio.wait_for(
            _still_running(backend, guardrails(), spared()), _JOBS_AT_END_S
        )
    except (AtroxError, OSError, TimeoutError):
        running = True
    await run_blocking(manifest.close_session, jobs_running=running)


async def _still_running(
    backend: ExecBackend, stop: bool, spared: frozenset[JobIdentity] = frozenset()
) -> bool:
    """Whether the agent left anything running in ``backend`` (killing it first if ``stop``).

    With ``spared`` jobs (owned by a goal, see :func:`_end_durable_files`) the
    other jobs are killed one by one, and then (Docker) every other process of the
    agent's user: only the processes in the session of a spared job whose leader
    still runs with its recorded start time survive, and count as running.
    """
    if isinstance(backend, DockerBackend):
        if not stop:
            return bool(await backend.agent_processes())
        if spared:
            ids = {identity.job_id for identity in spared}
            for job in await backend.list_jobs():
                if not job.done and job.job_id not in ids:
                    with contextlib.suppress(JobNotFound):
                        await backend.kill_job(job.job_id)
        # Job records live in the workspace; only the host's view decides.
        return bool(await backend.end_agent_processes(spare=spared))
    ids = {identity.job_id for identity in spared}
    jobs = [job for job in await backend.list_jobs() if not job.done]
    if stop:
        for job in jobs:
            if job.job_id not in ids:
                await backend.kill_job(job.job_id)
        jobs = [job for job in await backend.list_jobs() if not job.done]
    return bool(jobs)


async def _close_bus(bus: EventBus, tracer_task: "asyncio.Task[None]") -> None:
    """Close the bus and wait until the tracer has written everything."""
    bus.close()
    # The tracer's own failure was reported by its done-callback; a cancellation of
    # this task must still get through.
    with contextlib.suppress(AtroxError, OSError):
        await tracer_task


def _profile_context(context: ContextConfig, profile: ModelProfile | None) -> ContextConfig:
    """Fill in what the context configuration leaves to the model profile.

    The handoff summary size: ``context.summary_max_tokens`` if set, else the
    profile's, else left to the context layer (derived from the window).
    """
    if context.summary_max_tokens is not None or profile is None:
        return context
    if profile.summary_max_tokens is None:
        return context
    return context.model_copy(update={"summary_max_tokens": profile.summary_max_tokens})


def _profile_of(provider: Provider) -> ModelProfile | None:
    """Return the model profile of a provider that has one."""
    profile = getattr(provider, "profile", None)
    return profile if isinstance(profile, ModelProfile) else None


def _silent(message: str) -> None:
    del message
