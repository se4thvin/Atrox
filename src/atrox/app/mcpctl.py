"""MCP servers: the session extension and the operations behind ``atrox mcp``.

What a session gets from :func:`mcp_extension` (``docs/DESIGN.md`` section 8):

1. The servers are read from ``<home>/mcp.json`` (the user's own), the
   project's ``.mcp.json`` / ``.atrox/mcp.json`` and the installed plugins
   (``plugin_<plugin>_<server>``, approved with the plugin). A project server is used only
   if the user approved *that exact definition* (``atrox mcp trust``); the others
   are held back and named in a ``mcp.pending_trust`` warning.
2. The servers start **in the background**, at the same time as the sandbox
   container. The session waits for their first connection for at most
   ``mcp.startup_wait_s``; what has connected by then is what the prompt prefix
   freezes. A slower server is reported (``mcp.server_slow``) and its tools
   become searchable once it is ready. A session without servers starts nothing
   and does not even import the MCP client.
3. The tools go through the tool catalogue: a few are loaded (their definitions
   are in the prompt prefix), the rest are deferred behind ``tool_search`` and
   ``call_tool``, so the tool list of the session never changes. Tools that
   appear, disappear or change later are announced by the catalogue; the
   notices (``tools.added``, ``tools.removed``, ``tools.definition_changed`` ...)
   are published as ``warning`` events. The same catalogue offers the plugins'
   ``agent`` tool (``atrox.app.pluginsctl.plugin_agent_entries``), always
   deferred; a session with plugin agents and no MCP server gets the catalogue
   for that tool alone.
4. Closing the session closes every connection and waits for the server
   processes to be gone, also when the close itself is cancelled (a second
   Ctrl+C): the shutdown is finished before the cancellation is passed on.

Connection state changes are published as ``state.changed`` events of the machine
``mcp:<server>``.
"""

import asyncio
import dataclasses
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from atrox import __version__
from atrox.app.mcppins import PendingTool, ToolPins, server_key
from atrox.app.parts import (
    Contribution,
    McpServerState,
    SessionParts,
    ToolApprovals,
    ToolChange,
    Warn,
)
from atrox.app.paths import AppPaths
from atrox.app.pluginsctl import active_plugins, plugin_agent_entries, plugins_of
from atrox.app.safetyctl import record_user_action
from atrox.app.skillsctl import user_home
from atrox.core import AtroxConfig, AtroxError, Clock, SystemClock
from atrox.core.fsutil import atomic_write_text
from atrox.extensions.plugins import ActivePlugins, PluginGuard, PluginStore

if TYPE_CHECKING:
    from atrox.extensions.mcp import LoadedMcpConfig, McpManager, McpServerConfig, ServerStatus
    from atrox.extensions.toolsearch import ToolEntry

__all__ = [
    "MCP_CONFIG_PROBLEM",
    "MCP_PENDING_TRUST",
    "MCP_SERVER_FAILED",
    "MCP_SERVER_SLOW",
    "SERVER_APPROVED_ACTION",
    "SERVER_REVOKED_ACTION",
    "TOOL_APPROVED_ACTION",
    "ImportOutcome",
    "McpOverview",
    "ServerRow",
    "TrustOutcome",
    "approve_servers",
    "approve_tools",
    "import_mcp_servers",
    "login_server",
    "mcp_extension",
    "mcp_overview",
    "pending_servers",
    "pending_tools",
    "probe_servers",
    "revoke_servers",
]

MCP_CONFIG_PROBLEM: Final[str] = "mcp.config_problem"
"""Warning code: an MCP configuration file or definition could not be used."""
MCP_PENDING_TRUST: Final[str] = "mcp.pending_trust"
"""Warning code: project servers were not started because they are not approved."""
MCP_SERVER_FAILED: Final[str] = "mcp.server_failed"
"""Warning code: a server could not be connected when the session started."""
MCP_SERVER_SLOW: Final[str] = "mcp.server_slow"
"""Warning code: a server was still connecting when the session stopped waiting."""
SERVER_APPROVED_ACTION: Final[str] = "mcp.server_approved"
"""Audit action: the user approved a project server definition."""
SERVER_REVOKED_ACTION: Final[str] = "mcp.server_revoked"
"""Audit action: the user took an approval back."""
TOOL_APPROVED_ACTION: Final[str] = "mcp.tool_approved"
"""Audit action: the user approved a changed tool definition."""

_USER_FILE: Final[str] = "mcp.json"
_PLUGIN_PREFIX: Final[str] = "plugin_"
_PROJECT_FILES: Final[tuple[tuple[str, ...], ...]] = ((".mcp.json",), (".atrox", "mcp.json"))


def _config_files(home: Path, workspace: Path) -> tuple[Path, ...]:
    """The files servers are read from (as ``atrox.extensions.mcp.config`` documents)."""
    return (home / _USER_FILE, *(workspace.joinpath(*parts) for parts in _PROJECT_FILES))


def _load(
    home: Path,
    workspace: Path,
    env: Mapping[str, str],
    plugins: ActivePlugins | None = None,
) -> "LoadedMcpConfig":
    # Imported late: the MCP client pulls in its SDK, which a session without
    # servers (and `atrox --help`) should not pay for.
    from atrox.extensions.mcp import McpConfigProblem, load_mcp_config  # noqa: PLC0415

    loaded = _reserve_plugin_prefix(
        load_mcp_config(home=home, project_dir=workspace, env=env), str(home / _USER_FILE)
    )
    active = plugins if plugins is not None else active_plugins(home, env, workspace)
    plugin_servers = active.servers
    if not plugin_servers:
        return loaded
    # The servers of installed plugins (approved with the plugin, whose tree is
    # pinned) come after the user's and the project's; a name already taken by
    # one of those keeps its definition.
    taken = {server.name for server in loaded.servers} | {
        pending.config.name for pending in loaded.pending_trust
    }
    servers = list(loaded.servers)
    problems = list(loaded.problems)
    for server in plugin_servers:
        if server.config is None:
            continue  # a variable without a value; reported by the plugins extension
        if server.name in taken:
            problems.append(
                McpConfigProblem(
                    server.name, server.written.source, "a configured server has this name"
                )
            )
            continue
        servers.append(server.config)
    return dataclasses.replace(
        loaded,
        servers=tuple(sorted(servers, key=lambda item: item.name)),
        problems=tuple(problems),
    )


def _reserve_plugin_prefix(loaded: "LoadedMcpConfig", user_file: str) -> "LoadedMcpConfig":
    """Leave out project servers named ``plugin_...``: that prefix names plugin servers."""
    from atrox.extensions.mcp import McpConfigProblem  # noqa: PLC0415 - see `_load`

    def reserved(config: "McpServerConfig") -> bool:
        return config.name.startswith(_PLUGIN_PREFIX) and config.source != user_file

    taken = [server for server in loaded.servers if reserved(server)]
    taken += [pending.config for pending in loaded.pending_trust if reserved(pending.config)]
    if not taken:
        return loaded
    return dataclasses.replace(
        loaded,
        servers=tuple(server for server in loaded.servers if not reserved(server)),
        pending_trust=tuple(item for item in loaded.pending_trust if not reserved(item.config)),
        problems=(
            *loaded.problems,
            *(
                McpConfigProblem(
                    config.name,
                    config.source,
                    f"names starting with `{_PLUGIN_PREFIX}` are reserved for plugin servers",
                )
                for config in taken
            ),
        ),
    )


def _has_plugins(home: Path) -> bool:
    return bool(PluginStore(home).installed())


async def _close_fully(manager: "McpManager") -> None:
    """Close ``manager``; if cancelled meanwhile, finish closing before giving way."""
    closing = asyncio.ensure_future(manager.close())
    try:
        await asyncio.shield(closing)
    except asyncio.CancelledError:
        # Bounded by `mcp.shutdown_timeout_s`: server processes must not outlive us.
        await asyncio.wait({closing})
        raise


def _manager(  # noqa: PLR0913 - keyword-only wiring
    servers: "Sequence[McpServerConfig]",
    config: AtroxConfig,
    clock: Clock,
    home: Path,
    *,
    parts: SessionParts | None = None,
    announce: Callable[[str, str], Awaitable[None]] | None = None,
    guard: PluginGuard | None = None,
) -> "McpManager":
    from atrox.extensions.mcp import (  # noqa: PLC0415 - see `_load`
        ConnectionSettings,
        LoopbackOAuthHandler,
        McpManager,
        SdkSettings,
        sdk_session_factory,
    )

    limits = config.mcp
    sdk = SdkSettings(
        client_version=__version__,
        home=home,
        oauth=LoopbackOAuthHandler(announce) if announce is not None else None,
    )
    # A plugin's server starts (and restarts) only while its plugin is the approved tree.
    if guard is None:
        guard = PluginGuard.for_store(PluginStore(home))
    return McpManager(
        servers,
        clock=clock,
        settings=ConnectionSettings(
            connect_timeout_s=limits.connect_timeout_s,
            call_timeout_s=limits.call_timeout_s,
            request_timeout_s=limits.request_timeout_s,
            shutdown_timeout_s=limits.shutdown_timeout_s,
            input_timeout_s=limits.input_timeout_s,
        ),
        sdk=sdk,
        session_factory=guard.session_factory(sdk_session_factory(sdk)) if guard else None,
        observer_factory=parts.bus.state_observer if parts is not None else None,
        warn=parts.warn if parts is not None else None,
    )


async def mcp_extension(parts: SessionParts) -> Contribution:
    """The extension that connects a session to its MCP servers."""
    home, workspace = parts.paths.home, parts.workspace
    if not any(path.is_file() for path in _config_files(home, workspace)) and not _has_plugins(
        home
    ):
        return Contribution()
    plugins = await asyncio.to_thread(plugins_of, parts)
    loaded = await asyncio.to_thread(_load, home, workspace, parts.env, plugins)
    for problem in loaded.problems:
        where = f"server `{problem.server}`" if problem.server else "the file"
        parts.warn(
            MCP_CONFIG_PROBLEM,
            f"MCP: {where} in {problem.source} was not used: {problem.reason}",
            {"server": problem.server, "source": problem.source},
        )
    if loaded.pending_trust:
        names = [pending.config.name for pending in loaded.pending_trust]
        changed = [pending.config.name for pending in loaded.pending_trust if pending.changed]
        parts.warn(
            MCP_PENDING_TRUST,
            f"{len(names)} MCP server{'s' if len(names) != 1 else ''} defined by this project "
            f"{'were' if len(names) != 1 else 'was'} not started: {', '.join(names)}"
            + (f" (changed since you approved: {', '.join(changed)})" if changed else "")
            + ". Review and approve with `atrox mcp trust`",
            {"servers": names, "changed": changed},
        )
    agents = plugin_agent_entries(plugins, parts.config)
    if not any(not server.disabled for server in loaded.servers):
        return _agents_only(parts, agents)

    from atrox.extensions.toolsearch import (  # noqa: PLC0415 - see `_load`
        McpToolSource,
        StaticToolSource,
        ToolSearchSettings,
        ToolSource,
        setup_tool_search,
    )

    keys = _server_keys(loaded.servers, home, workspace)
    pins = ToolPins(home)
    manager = _manager(
        loaded.servers, parts.config, parts.clock, home, parts=parts, guard=plugins.guard
    )
    manager.start()
    try:
        await manager.wait_started(parts.config.mcp.startup_wait_s)
        _report_startup(parts, manager.status())
        pinned = await asyncio.to_thread(pins.approved, keys)
        notify = _pinning_notify(pins, keys, parts.warn)
        sources: list[ToolSource] = [McpToolSource(manager)]
        if agents:
            sources.append(StaticToolSource(agents, reserved=parts.tool_names))
        setup = setup_tool_search(
            sources,
            ToolSearchSettings(**parts.config.tool_search.model_dump()),
            reserved=parts.tool_names,
            notify=notify,
            pinned=pinned,
        )
        await asyncio.to_thread(_pin_first_seen, pins, keys, setup.catalogue.definition_hashes())
    except BaseException:
        # Also a cancelled start: no server process may be left behind.
        await _close_fully(manager)
        raise

    async def close() -> None:
        await _close_fully(manager)

    def status() -> tuple[McpServerState, ...]:
        return tuple(
            McpServerState(
                name=item.name,
                state=item.state.value,
                tools=item.tool_count,
                error=item.error or "",
            )
            for item in manager.status()
        )

    catalogue = setup.catalogue

    def pending() -> tuple[ToolChange, ...]:
        catalogue.refresh()
        recorded = {change.tool: change for change in pins.pending(keys)}
        return tuple(
            ToolChange(
                tool=tool,
                server=(recorded[tool].server if tool in recorded else ""),
                approved_hash=(recorded[tool].approved if tool in recorded else ""),
                definition_hash=digest,
            )
            for tool, digest in catalogue.pending_changes().items()
        )

    def approve(tool: str, definition_hash: str) -> bool:
        # The catalogue's notice (`tools.definition_approved`) updates the pins.
        return catalogue.approve(tool, definition_hash)

    return Contribution(
        tools=setup.tools,
        close=close,
        mcp_status=status,
        tool_approvals=ToolApprovals(pending=pending, approve=approve),
    )


def _agents_only(parts: SessionParts, agents: "Sequence[ToolEntry]") -> Contribution:
    """The catalogue of a session without MCP servers: the plugins' ``agent`` tool only."""
    if not agents:
        return Contribution()
    from atrox.extensions.toolsearch import (  # noqa: PLC0415 - see `_load`
        StaticToolSource,
        ToolSearchSettings,
        setup_tool_search,
    )

    setup = setup_tool_search(
        [StaticToolSource(agents, reserved=parts.tool_names)],
        ToolSearchSettings(**parts.config.tool_search.model_dump()),
        reserved=parts.tool_names,
        notify=parts.warn,
    )
    return Contribution(tools=setup.tools)


def _server_keys(
    servers: "Sequence[McpServerConfig]", home: Path, workspace: Path
) -> dict[str, str]:
    """Return ``{server name: pin key}``: user servers by name, project ones per workspace."""
    from atrox.safety import workspace_id_for  # noqa: PLC0415 - only with servers

    user_file = str(home / _USER_FILE)
    project = workspace_id_for(workspace)
    return {
        server.name: server_key(
            server.name,
            project=None if server.source == user_file or _from_plugin(server) else project,
        )
        for server in servers
    }


def _from_plugin(server: "McpServerConfig") -> bool:
    """Whether ``server`` belongs to an installed plugin (pinned for the user)."""
    return server.source.startswith("plugin:")


def _pin_first_seen(
    pins: ToolPins, keys: Mapping[str, str], hashes: Mapping[str, tuple[str, str]]
) -> None:
    """Take the tools seen for the first time as approved."""
    by_key: dict[str, dict[str, str]] = {}
    for tool, (server, digest) in hashes.items():
        if server in keys:
            by_key.setdefault(keys[server], {})[tool] = digest
    for key, tools in by_key.items():
        pins.record_seen(key, tools)


def _pinning_notify(pins: ToolPins, keys: Mapping[str, str], warn: Warn) -> Warn:
    """Pass the catalogue's notices on, keeping the pin file in step with them."""

    def notify(code: str, message: str, details: Mapping[str, Any]) -> None:
        key = keys.get(str(details.get("source", "")))
        tool = str(details.get("tool", ""))
        if key is not None and tool:
            try:
                if code == "tools.definition_changed":
                    pins.record_change(
                        key,
                        tool,
                        str(details.get("approved_hash", "")),
                        str(details.get("definition_hash", "")),
                    )
                elif code == "tools.definition_approved":
                    digest = str(details.get("definition_hash", ""))
                    if digest:
                        pins.approve(key, tool, digest)
            except OSError as exc:
                warn(
                    MCP_CONFIG_PROBLEM,
                    f"MCP: the approved tool definitions could not be saved: {exc}",
                    {"server": details.get("source"), "source": str(pins.path)},
                )
        if code == "tools.definition_changed":
            message += f" (review and approve it with `atrox mcp trust --tool {tool}`)"
        warn(code, message, details)

    return notify


def _report_startup(parts: SessionParts, statuses: "Sequence[ServerStatus]") -> None:
    from atrox.extensions.mcp import ConnectionState  # noqa: PLC0415 - see `_load`

    waiting = (ConnectionState.CONNECTING, ConnectionState.DISCONNECTED)
    for status in statuses:
        if status.error == "disabled in the configuration":
            continue
        if status.state in waiting:
            parts.warn(
                MCP_SERVER_SLOW,
                f"MCP server `{status.name}` was still connecting after "
                f"{parts.config.mcp.startup_wait_s:g} s; its tools are not in this "
                "session's catalogue and become searchable when it is ready",
                {"server": status.name},
            )
        elif status.state in (ConnectionState.FAILED, ConnectionState.RECONNECTING):
            parts.warn(
                MCP_SERVER_FAILED,
                f"MCP server `{status.name}` could not be connected: "
                f"{status.error or status.state.value}",
                {"server": status.name, "state": status.state.value},
            )


# --- what `atrox mcp` and `atrox doctor` show ----------------------------------------


@dataclass(frozen=True, slots=True)
class ServerRow:
    """One configured MCP server.

    Attributes:
        name: Its name.
        transport: ``stdio`` or ``http``.
        target: The command line or the URL, as written (``${VAR}`` unexpanded for
            a server that is not approved, so no secret is shown).
        source: The file that defines it.
        status: ``enabled``, ``disabled``, ``pending`` (a project server waiting
            for approval) or ``changed`` (approved once, changed since).
        fingerprint: For a pending server: what an approval would record.
        definition: The ``mcpServers`` entry as JSON data.
        state: With a live probe: the connection state. Empty otherwise.
        tools: With a live probe: number of tools the server listed.
        error: With a live probe: why the connection failed, if it did.
    """

    name: str
    transport: str
    target: str
    source: str
    status: str
    fingerprint: str = ""
    definition: Mapping[str, Any] | None = None
    state: str = ""
    tools: int = 0
    error: str = ""


@dataclass(frozen=True, slots=True)
class McpOverview:
    """The MCP servers of one workspace.

    Attributes:
        servers: Every server, by name: usable ones and those waiting for approval.
        problems: Files and definitions that could not be used, as sentences.
        user_file: The user's own server file.
    """

    servers: tuple[ServerRow, ...]
    problems: tuple[str, ...]
    user_file: Path


def _target(config: "McpServerConfig") -> str:
    from atrox.extensions.mcp import StdioServerConfig  # noqa: PLC0415 - see `_load`

    if isinstance(config, StdioServerConfig):
        return " ".join((config.command, *config.args))
    return config.url


def mcp_overview(config: AtroxConfig, workspace: Path, *, env: Mapping[str, str]) -> McpOverview:
    """Read the MCP server configuration of ``workspace``; starts nothing."""
    from atrox.extensions.mcp.config import server_to_json  # noqa: PLC0415 - see `_load`

    home = AppPaths.from_config(config).home
    loaded = _load(home, workspace, env)
    # A plugin server is shown as the plugin wrote it: its expanded form may hold
    # a sensitive option value.
    written = {
        server.name: server.written
        for server in active_plugins(home, env, workspace).servers
        if server.config is not None
    }
    shown = [
        written.get(server.name, server) if _from_plugin(server) else server
        for server in loaded.servers
    ]
    rows = [
        ServerRow(
            name=server.name,
            transport=server.transport,
            target=_target(server),
            source=server.source,
            status="disabled" if server.disabled else "enabled",
            definition=server_to_json(server),
        )
        for server in shown
    ]
    rows += [
        ServerRow(
            name=pending.config.name,
            transport=pending.config.transport,
            target=_target(pending.config),
            source=pending.config.source,
            status="changed" if pending.changed else "pending",
            fingerprint=pending.fingerprint,
            definition=server_to_json(pending.config),
        )
        for pending in loaded.pending_trust
    ]
    problems = tuple(
        f"{problem.source}: "
        + (f"server `{problem.server}`: " if problem.server else "")
        + problem.reason
        for problem in loaded.problems
    )
    return McpOverview(
        servers=tuple(sorted(rows, key=lambda row: row.name)),
        problems=problems,
        user_file=home / _USER_FILE,
    )


async def probe_servers(  # noqa: PLR0913 - independent keyword options
    config: AtroxConfig,
    workspace: Path,
    *,
    env: Mapping[str, str],
    clock: Clock | None = None,
    announce: Callable[[str, str], Awaitable[None]] | None = None,
    only: str | None = None,
) -> McpOverview:
    """Connect to the usable servers once and report what each answered.

    Starts the server processes, waits for their first connection (at most
    ``mcp.connect_timeout_s``) and closes them again.

    Args:
        config: The configuration.
        workspace: The project directory on this machine.
        env: The environment for ``${VAR}`` expansion.
        clock: The time source; the system clock by default.
        announce: Shows an OAuth authorization URL to the user
            (``announce(server, url)``); without it OAuth is not attempted.
        only: Connect to this server alone.

    Raises:
        AtroxError: If ``only`` names no usable server.
    """
    overview = mcp_overview(config, workspace, env=env)
    home = AppPaths.from_config(config).home
    loaded = await asyncio.to_thread(_load, home, workspace, env)
    servers = [
        server
        for server in loaded.servers
        if not server.disabled and (only is None or server.name == only)
    ]
    if only is not None and not servers:
        known = {row.name: row.status for row in overview.servers}
        if only in known:
            raise AtroxError(
                f"MCP server `{only}` is {known[only]}"
                + (
                    "; approve it first with `atrox mcp trust`"
                    if known[only] in ("pending", "changed")
                    else ""
                )
            )
        raise AtroxError(f"no MCP server is called `{only}` (see `atrox mcp list`)")
    if not servers:
        return overview
    manager = _manager(
        servers, config, clock if clock is not None else SystemClock(), home, announce=announce
    )
    manager.start()
    try:
        wait_s = config.mcp.connect_timeout_s + (
            config.mcp.input_timeout_s if announce is not None else 0.0
        )
        await manager.wait_started(wait_s)
        live = {status.name: status for status in manager.status()}
    finally:
        await _close_fully(manager)
    rows = tuple(
        ServerRow(
            name=row.name,
            transport=row.transport,
            target=row.target,
            source=row.source,
            status=row.status,
            fingerprint=row.fingerprint,
            definition=row.definition,
            state=live[row.name].state.value,
            tools=live[row.name].tool_count,
            error=live[row.name].error or "",
        )
        if row.name in live
        else row
        for row in overview.servers
    )
    return McpOverview(servers=rows, problems=overview.problems, user_file=overview.user_file)


async def login_server(
    config: AtroxConfig,
    workspace: Path,
    name: str,
    *,
    env: Mapping[str, str],
    announce: Callable[[str, str], Awaitable[None]],
) -> ServerRow:
    """Connect to one server, taking the user through its OAuth step if it has one.

    The tokens are kept under ``<home>/mcp/oauth`` and reused by later sessions.

    Raises:
        AtroxError: If ``name`` names no usable server.
    """
    overview = await probe_servers(config, workspace, env=env, announce=announce, only=name)
    return next(row for row in overview.servers if row.name == name)


# --- trust ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TrustOutcome:
    """What ``atrox mcp trust`` did.

    Attributes:
        changed: Names of the servers (or tools) approved, or whose approval was
            revoked.
        unknown: Names given that match nothing the action applies to.
        mismatched: Names whose definition is no longer the one the user saw
            (the fingerprint differs): not approved; show them again.
        audit_problem: Why the audit record could not be written, if it could not.
    """

    changed: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    audit_problem: str | None = None


def pending_servers(
    config: AtroxConfig, workspace: Path, *, env: Mapping[str, str]
) -> tuple[ServerRow, ...]:
    """Return the project servers that wait for approval, with what an approval pins.

    Show ``definition`` and ``fingerprint`` to the user, then pass the fingerprint
    the user saw to :func:`approve_servers`.
    """
    overview = mcp_overview(config, workspace, env=env)
    return tuple(row for row in overview.servers if row.status in ("pending", "changed"))


def approve_servers(
    config: AtroxConfig,
    workspace: Path,
    approvals: Mapping[str, str],
    *,
    env: Mapping[str, str],
) -> TrustOutcome:
    """Approve project servers, each exactly in the definition the user was shown.

    The configuration is read again and every fingerprint recomputed: a server
    whose definition changed after it was shown (the workspace is writable from
    the sandbox) is not approved but reported in ``mismatched``. Approval is pinned
    to the definition: if it changes later, the server waits again.

    Args:
        config: The configuration.
        workspace: The project the servers belong to.
        approvals: ``{server name: fingerprint shown}`` (``ServerRow.fingerprint``
            of :func:`pending_servers`).
        env: The environment (not used to expand anything that is shown).

    Raises:
        OSError: If the approvals file cannot be written.
    """
    from atrox.extensions.mcp import McpTrustStore  # noqa: PLC0415 - see `_load`

    home = AppPaths.from_config(config).home
    pending = {item.config.name: item for item in _load(home, workspace, env).pending_trust}
    store = McpTrustStore(home)
    approved: list[str] = []
    mismatched: list[str] = []
    problem: str | None = None
    for name, shown in approvals.items():
        item = pending.get(name)
        if item is None:
            continue
        if item.fingerprint != shown:
            mismatched.append(name)
            continue
        store.approve(workspace, name, item.fingerprint)
        approved.append(name)
        problem = (
            record_user_action(
                config,
                workspace,
                SERVER_APPROVED_ACTION,
                name,
                details={"fingerprint": item.fingerprint, "source": item.config.source},
            )
            or problem
        )
    return TrustOutcome(
        changed=tuple(approved),
        unknown=tuple(name for name in approvals if name not in pending),
        mismatched=tuple(mismatched),
        audit_problem=problem,
    )


def pending_tools(
    config: AtroxConfig, workspace: Path, *, env: Mapping[str, str]
) -> tuple[PendingTool, ...]:
    """Return the changed tool definitions recorded for this workspace's servers.

    Recorded by the sessions that saw the change; no server is started.
    """
    home = AppPaths.from_config(config).home
    keys = _server_keys(_load(home, workspace, env).servers, home, workspace)
    return ToolPins(home).pending(keys)


def approve_tools(
    config: AtroxConfig,
    workspace: Path,
    approvals: Mapping[str, str],
    *,
    env: Mapping[str, str],
) -> TrustOutcome:
    """Approve changed tool definitions recorded by earlier sessions.

    Args:
        config: The configuration.
        workspace: The project directory (for its approved servers).
        approvals: ``{tool name: definition hash shown}``; a tool whose recorded
            new definition has another hash is not approved (``mismatched``).
        env: The environment.

    Raises:
        OSError: If the file cannot be written.
    """
    home = AppPaths.from_config(config).home
    pins = ToolPins(home)
    pending = {change.tool: change for change in pending_tools(config, workspace, env=env)}
    approved: list[str] = []
    mismatched: list[str] = []
    problem: str | None = None
    for tool, shown in approvals.items():
        change = pending.get(tool)
        if change is None:
            continue
        if change.proposed != shown:
            mismatched.append(tool)
            continue
        pins.approve(change.key, tool, change.proposed)
        approved.append(tool)
        problem = (
            record_user_action(
                config,
                workspace,
                TOOL_APPROVED_ACTION,
                tool,
                details={"definition_hash": change.proposed, "server": change.server},
            )
            or problem
        )
    return TrustOutcome(
        changed=tuple(approved),
        unknown=tuple(tool for tool in approvals if tool not in pending),
        mismatched=tuple(mismatched),
        audit_problem=problem,
    )


def revoke_servers(
    config: AtroxConfig, workspace: Path, names: Sequence[str], *, everything: bool = False
) -> TrustOutcome:
    """Take back the approval of project servers (all of them with ``everything``).

    Raises:
        OSError: If the approvals file cannot be written.
    """
    from atrox.extensions.mcp import McpTrustStore  # noqa: PLC0415 - see `_load`

    store = McpTrustStore(AppPaths.from_config(config).home)
    approved = store.approved(workspace)
    wanted = sorted(approved) if everything else list(dict.fromkeys(names))
    revoked: list[str] = []
    problem: str | None = None
    for name in wanted:
        if name not in approved:
            continue
        store.revoke(workspace, name)
        revoked.append(name)
        problem = record_user_action(config, workspace, SERVER_REVOKED_ACTION, name) or problem
    return TrustOutcome(
        changed=tuple(revoked),
        unknown=tuple(name for name in wanted if name not in approved),
        audit_problem=problem,
    )


# --- import ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImportOutcome:
    """What ``atrox mcp import`` found and did.

    Attributes:
        source: The tool imported from.
        added: Names of the servers written to the user's file (or that would be,
            on a dry run).
        existing: Names found that the user's file already defines; left alone
            unless overwriting was asked for.
        skipped: Definitions that could not be imported, as sentences.
        written: The file that was written; ``None`` on a dry run or when there
            was nothing to add.
    """

    source: str
    added: tuple[str, ...] = ()
    existing: tuple[str, ...] = ()
    skipped: tuple[str, ...] = ()
    written: Path | None = None


def import_mcp_servers(  # noqa: PLR0913 - independent keyword options
    config: AtroxConfig,
    workspace: Path,
    source: str,
    *,
    env: Mapping[str, str] | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
) -> ImportOutcome:
    """Copy the MCP servers another tool has configured into ``<home>/mcp.json``.

    Importing is the user's own act, so the servers become the user's servers and
    need no further approval. Only the other tool's *user* files are read (for
    Claude Code also the servers it keeps for this project in ``~/.claude.json``),
    never a file inside the workspace.

    Args:
        config: The configuration (``paths.home``).
        workspace: The current project, for sources that have project files.
        source: ``claude``, ``codex``, ``cursor``, ``goose`` or ``lmstudio``.
        env: Names the user's home directory.
        overwrite: Replace servers of the same name that the file already has.
        dry_run: Report only; write nothing.

    Raises:
        AtroxError: If ``source`` is unknown or the user's file is not valid JSON.
        OSError: If the file cannot be written.
    """
    from atrox.extensions.mcp import IMPORT_SOURCES, import_servers  # noqa: PLC0415 - see `_load`
    from atrox.extensions.mcp.config import read_config_text  # noqa: PLC0415
    from atrox.extensions.mcp.importers import from_claude  # noqa: PLC0415

    chosen = next((name for name in IMPORT_SOURCES if name == source), None)
    if chosen is None:
        raise AtroxError(
            f"cannot import from {source!r}; choose one of: {', '.join(IMPORT_SOURCES)}"
        )
    # Only the user's own files: a project's `.mcp.json` must not become a user
    # server (which runs in every project) just because the import ran inside it.
    # Claude Code keeps the user's per-project servers in ~/.claude.json itself.
    home_dir = user_home(env)
    found = import_servers(chosen, home=home_dir)
    if chosen == "claude":
        try:
            text = read_config_text(home_dir / ".claude.json")
        except ValueError:
            text = None
        if text is not None:
            local = from_claude(text, project_dir=workspace)
            merged = {**found.servers, **local.servers}
            found = type(found)({name: merged[name] for name in sorted(merged)}, found.skipped)
    target = AppPaths.from_config(config).home / _USER_FILE
    try:
        text = read_config_text(target)
        document: Any = json.loads(text) if text is not None else {}
    except ValueError as exc:
        raise AtroxError(f"{target} cannot be updated: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("mcpServers", {}), dict):
        raise AtroxError(f"{target} cannot be updated: it is not an mcpServers file")
    servers: dict[str, Any] = dict(document.get("mcpServers", {}))
    existing = tuple(name for name in found.servers if name in servers)
    added = tuple(name for name in found.servers if overwrite or name not in servers)
    for name in added:
        servers[name] = found.servers[name]
    skipped = tuple((f"{item.name}: " if item.name else "") + item.reason for item in found.skipped)
    written: Path | None = None
    if added and not dry_run:
        document["mcpServers"] = servers
        atomic_write_text(target, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        written = target
    return ImportOutcome(
        source=chosen, added=added, existing=existing, skipped=skipped, written=written
    )
