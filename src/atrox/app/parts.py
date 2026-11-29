"""The extension hook of a session: what an extension receives and what it gives back.

Later layers plug into a session without :mod:`atrox.app.session` naming them: an
:data:`Extension` is an async function that receives the :class:`SessionParts`
built so far and returns a :class:`Contribution`. The standard set (memory,
plugins, skills and ``AGENTS.md``, snapshots, MCP servers) is in :mod:`atrox.app.standard`.

These types live in a module of their own so that both the session and the
modules that build extensions can import them without importing each other.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from atrox.app.paths import AppPaths
from atrox.core import AtroxConfig, Clock, FileWitness, IdGenerator, SessionId
from atrox.engine import (
    ApprovalGate,
    Compactor,
    HistorySizer,
    Hooks,
    Masker,
    PromptSlot,
    SessionMemory,
)
from atrox.events import EventBus
from atrox.extensions.plugins import ActivePlugins, PluginAgent, PluginCommand
from atrox.providers import ModelProfile, Provider
from atrox.sandbox import ExecBackend, JobIdentity
from atrox.tools import JobObserver, Tool

__all__ = [
    "Contribution",
    "Extension",
    "HookReload",
    "JobKeeper",
    "McpServerState",
    "Notice",
    "PluginsSummary",
    "SessionParts",
    "SkillsSummary",
    "ToolApprovals",
    "ToolChange",
    "Warn",
]

Warn = Callable[[str, str, Mapping[str, Any]], None]
"""Tells the user something that stops nothing: ``warn(code, message, details)``.

While the session starts, what is said is held back as a :class:`Notice` and
published as a ``warning`` event at the beginning of the first turn (no subscriber
exists earlier); once the session is ready it is published at once."""


@dataclass(frozen=True, slots=True)
class Notice:
    """Something found while wiring that the user should be told.

    Published as a ``warning`` event with the same fields.

    Attributes:
        code: Stable machine-readable code, e.g. ``guardrails.off``.
        message: The text to show.
        details: Extra JSON data.
    """

    code: str
    message: str
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class McpServerState:
    """One MCP server of a running session, as ``Session.mcp_status`` reports it.

    Attributes:
        name: The server's name.
        state: Its connection state (``ready``, ``connecting``, ``failed`` ...).
        tools: Number of tools it lists.
        error: Why the last attempt failed, if it did; empty otherwise.
    """

    name: str
    state: str
    tools: int = 0
    error: str = ""


@dataclass(frozen=True, slots=True)
class ToolChange:
    """An MCP tool whose definition changed; disabled until the user approves it.

    Attributes:
        tool: The model-facing tool name.
        server: The server offering it.
        approved_hash: The definition hash approved before (empty if unknown).
        definition_hash: The hash of the new definition; approving binds to it.
    """

    tool: str
    server: str
    approved_hash: str
    definition_hash: str


@dataclass(frozen=True, slots=True)
class ToolApprovals:
    """What a session can do about changed tool definitions.

    Attributes:
        pending: Lists the changes waiting for approval.
        approve: ``approve(tool, definition_hash)``: accept that exact new
            definition; ``False`` if it is not (or no longer) the pending one.
    """

    pending: Callable[[], tuple[ToolChange, ...]]
    approve: Callable[[str, str], bool]


@dataclass(frozen=True, slots=True)
class SkillsSummary:
    """The skills of a session, as ``Session.skills_overview`` reports them.

    Attributes:
        active: Names of the skills the session lists and can load.
        pending_trust: Names of project skills held back (untrusted project).
        problems: Skipped or doubtful skill directories, as sentences.
    """

    active: tuple[str, ...] = ()
    pending_trust: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PluginsSummary:
    """The plugins of a session, as ``Session.plugins_overview`` reports them.

    Attributes:
        plugins: Names of the loaded plugins.
        commands: Their slash commands (``/<plugin>:<command>``), in a fixed order.
        agents: Their subagent definitions; ``support`` says which can run.
        disabled: Installed plugins the user turned off.
        changed: Plugins left off because their files changed since approval.
    """

    plugins: tuple[str, ...] = ()
    commands: tuple[PluginCommand, ...] = ()
    agents: tuple[PluginAgent, ...] = ()
    disabled: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()


def _unheard(code: str, message: str, details: Mapping[str, Any]) -> None:
    del code, message, details


@dataclass(frozen=True, slots=True)
class SessionParts:
    """What is already built when the extensions are asked for their contribution.

    Attributes:
        config: The configuration, with the model id and context window resolved.
        workspace: The project directory on this machine.
        paths: Where ATROX keeps its own files.
        session_id: Id of the session being started.
        provider: The model client.
        profile: The model profile, if the provider has one.
        backend: The execution backend. Extensions load while its container
            starts, so it may only be *used* later (from a tool, in a turn).
        bus: The session's event bus.
        clock: The time source.
        ids: The id generator.
        env: The environment of the process (``${VAR}`` expansion, the user's
            home directory).
        project_trusted: Whether the user has trusted the project
            (``atrox trust`` or ``--trust-project``).
        resumed: Whether the session continues a stored one. Its prompt prefix is
            then the stored one, so prompt slots are not rendered again.
        tool_names: Names of the tools registered so far: the built-in ones and
            those of the extensions that ran earlier.
        warn: Tells the user something that stops nothing; see :data:`Warn`.
        witness: Told the exact bytes of every memory write (the integrity
            manifest, ``atrox.safety.integrity``); ``None`` tells nobody.
        plugins: The installed plugins, verified once while the session starts
            (``atrox.app.pluginsctl.active_plugins``); the plugin, skills, hooks
            and MCP extensions share them. ``None``: each loads them itself.
    """

    config: AtroxConfig
    workspace: Path
    paths: AppPaths
    session_id: SessionId
    provider: Provider
    profile: ModelProfile | None
    backend: ExecBackend
    bus: EventBus
    clock: Clock
    ids: IdGenerator
    env: Mapping[str, str] = field(default_factory=dict)
    project_trusted: bool = False
    resumed: bool = False
    tool_names: tuple[str, ...] = ()
    warn: Warn = _unheard
    witness: FileWitness | None = None
    plugins: ActivePlugins | None = None


class JobKeeper(JobObserver, Protocol):
    """Records the background jobs a session starts and says which may outlive it.

    A goal's work session gets one (``atrox.goals.jobs``): its jobs belong to the
    goal, recorded under the ATROX home, and are spared by the kill at session end
    (``atrox.app.session._end_durable_files``). Never filled from anything the
    agent can write.
    """

    def spared(self) -> frozenset[JobIdentity]:
        """The jobs that may outlive the session (asked as it ends), by identity."""
        ...


@dataclass(frozen=True, slots=True)
class Contribution:
    """What an extension adds to a session.

    Attributes:
        tools: Tools appended to the registry after the built-in ones, in order.
        compactor: Shrinks a history that no longer fits. Without one from an
            extension the session uses ``atrox.context.ContextManager``.
        masker: Replaces old tool results by stubs (only with ``compactor``).
        sizer: Scales token estimates by reported usage (only with ``compactor``).
        approval: Decides whether tool calls may run. Not used while guardrails are
            off.
        approval_wrapper: Wraps the session's approval gate, whichever it is (also
            the allow-everything gate of a session without guardrails). For what
            must happen between a call's approval and its execution, such as the
            snapshot before a write step. Wrappers nest in extension order, the
            first extension's outermost.
        agents_md: Provider of the project instructions in the prompt prefix.
        skills: Provider of the skills list in the prompt prefix.
        memory_index: Provider of the memory index in the prompt prefix.
        memory: The session's memory (per-turn block, action log, handoff).
        after_turn: Called after every turn, whatever its outcome.
        mcp_status: Reports the live state of the session's MCP servers.
        skills_summary: What the session's skill discovery found.
        plugins_summary: The session's plugins, their commands and agents.
        tool_approvals: Lists and approves changed MCP tool definitions.
        hooks: Runs the session's lifecycle hooks (``atrox.extensions.hooks``).
        reload_hooks: Reads the hooks configuration again (after an approval), so
            newly approved hooks run from the next event on. It is given a
            function that it awaits with the scripts of every hook *before* any
            of them can run (the session protects them in the policy).
        host_executed_paths: Workspace-relative files the host runs (the scripts
            hooks run); the policy treats a write to one as host-executed. Added
            up over the extensions.
        jobs: Told about every background job ``bash`` starts, and asked at
            session end which of them may survive it (a goal's work session).
        close: Awaited when the session closes (extensions close in reverse order).
    """

    tools: tuple[Tool, ...] = ()
    compactor: Compactor | None = None
    masker: Masker | None = None
    sizer: HistorySizer | None = None
    approval: ApprovalGate | None = None
    approval_wrapper: Callable[[ApprovalGate], ApprovalGate] | None = None
    agents_md: PromptSlot | None = None
    skills: PromptSlot | None = None
    memory_index: PromptSlot | None = None
    memory: SessionMemory | None = None
    after_turn: Callable[[], None] | None = None
    mcp_status: Callable[[], tuple[McpServerState, ...]] | None = None
    skills_summary: SkillsSummary | None = None
    plugins_summary: PluginsSummary | None = None
    tool_approvals: ToolApprovals | None = None
    hooks: Hooks | None = None
    reload_hooks: "HookReload | None" = None
    host_executed_paths: tuple[str, ...] = ()
    jobs: JobKeeper | None = None
    close: Callable[[], Awaitable[None]] | None = None


HookReload = Callable[[Callable[[tuple[str, ...]], Awaitable[None]]], Awaitable[None]]
"""``reload_hooks(protect)``: reload, ``await protect(script paths)``, then run them."""

Extension = Callable[[SessionParts], Awaitable[Contribution]]
"""An async function that builds one extension's :class:`Contribution`.

It must clean up after itself when it raises or is cancelled: only the ``close``
of a contribution that was returned is called by the session."""
