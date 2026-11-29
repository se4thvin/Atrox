"""MCP servers: the session extension and the operations behind ``atrox mcp``.

What a session gets from :func:`mcp_extension` (``docs/DESIGN.md`` section 8):

1. The servers are read from ``<home>/mcp.json`` (the user's own) and the
   project's ``.mcp.json`` / ``.atrox/mcp.json``. A project server is used only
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
   are published as ``warning`` events.
4. Closing the session closes every connection and waits for the server
   processes to be gone, also when the close itself is cancelled (a second
   Ctrl+C): the shutdown is finished before the cancellation is passed on.

Connection state changes are published as ``state.changed`` events of the machine
``mcp:<server>``.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from atrox import __version__
from atrox.app.parts import Contribution, McpServerState, SessionParts
from atrox.app.paths import AppPaths
from atrox.app.safetyctl import record_user_action
from atrox.app.skillsctl import user_home
from atrox.core import AtroxConfig, AtroxError, Clock, SystemClock
from atrox.core.fsutil import atomic_write_text

if TYPE_CHECKING:
    from atrox.extensions.mcp import LoadedMcpConfig, McpManager, McpServerConfig, ServerStatus

__all__ = [
    "MCP_CONFIG_PROBLEM",
    "MCP_PENDING_TRUST",
    "MCP_SERVER_FAILED",
    "MCP_SERVER_SLOW",
    "SERVER_APPROVED_ACTION",
    "SERVER_REVOKED_ACTION",
    "ImportOutcome",
    "McpOverview",
    "ServerRow",
    "TrustOutcome",
    "approve_servers",
    "import_mcp_servers",
    "login_server",
    "mcp_extension",
    "mcp_overview",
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

_USER_FILE: Final[str] = "mcp.json"
_PROJECT_FILES: Final[tuple[tuple[str, ...], ...]] = ((".mcp.json",), (".atrox", "mcp.json"))


def _config_files(home: Path, workspace: Path) -> tuple[Path, ...]:
    """The files servers are read from (as ``atrox.extensions.mcp.config`` documents)."""
    return (home / _USER_FILE, *(workspace.joinpath(*parts) for parts in _PROJECT_FILES))


def _load(home: Path, workspace: Path, env: Mapping[str, str]) -> "LoadedMcpConfig":
    # Imported late: the MCP client pulls in its SDK, which a session without
    # servers (and `atrox --help`) should not pay for.
    from atrox.extensions.mcp import load_mcp_config  # noqa: PLC0415

    return load_mcp_config(home=home, project_dir=workspace, env=env)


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
) -> "McpManager":
    from atrox.extensions.mcp import (  # noqa: PLC0415 - see `_load`
        ConnectionSettings,
        LoopbackOAuthHandler,
        McpManager,
        SdkSettings,
    )

    limits = config.mcp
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
        sdk=SdkSettings(
            client_version=__version__,
            home=home,
            oauth=LoopbackOAuthHandler(announce) if announce is not None else None,
        ),
        observer_factory=parts.bus.state_observer if parts is not None else None,
        warn=parts.warn if parts is not None else None,
    )


async def mcp_extension(parts: SessionParts) -> Contribution:
    """The extension that connects a session to its MCP servers."""
    home, workspace = parts.paths.home, parts.workspace
    if not any(path.is_file() for path in _config_files(home, workspace)):
        return Contribution()
    loaded = await asyncio.to_thread(_load, home, workspace, parts.env)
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
    if not any(not server.disabled for server in loaded.servers):
        return Contribution()

    from atrox.extensions.toolsearch import (  # noqa: PLC0415 - see `_load`
        McpToolSource,
        ToolSearchSettings,
        setup_tool_search,
    )

    manager = _manager(loaded.servers, parts.config, parts.clock, home, parts=parts)
    manager.start()
    try:
        await manager.wait_started(parts.config.mcp.startup_wait_s)
        _report_startup(parts, manager.status())
        setup = setup_tool_search(
            [McpToolSource(manager)],
            ToolSearchSettings(**parts.config.tool_search.model_dump()),
            reserved=parts.tool_names,
            notify=parts.warn,
        )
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

    return Contribution(tools=setup.tools, close=close, mcp_status=status)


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
    rows = [
        ServerRow(
            name=server.name,
            transport=server.transport,
            target=_target(server),
            source=server.source,
            status="disabled" if server.disabled else "enabled",
            definition=server_to_json(server),
        )
        for server in loaded.servers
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
        changed: Names of the servers approved (or whose approval was revoked).
        unknown: Names given that match no server the action applies to.
        audit_problem: Why the audit record could not be written, if it could not.
    """

    changed: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()
    audit_problem: str | None = None


def approve_servers(
    config: AtroxConfig,
    workspace: Path,
    names: Sequence[str],
    *,
    env: Mapping[str, str],
    everything: bool = False,
) -> TrustOutcome:
    """Approve the current definitions of project servers that wait for approval.

    Approval is pinned to the definition: if it changes, the server waits again.

    Args:
        config: The configuration.
        workspace: The project the servers belong to.
        names: The servers to approve.
        env: The environment (not used to expand anything that is shown).
        everything: Approve every waiting server.

    Raises:
        OSError: If the approvals file cannot be written.
    """
    from atrox.extensions.mcp import McpTrustStore  # noqa: PLC0415 - see `_load`

    home = AppPaths.from_config(config).home
    pending = {item.config.name: item for item in _load(home, workspace, env).pending_trust}
    wanted = sorted(pending) if everything else list(dict.fromkeys(names))
    store = McpTrustStore(home)
    approved: list[str] = []
    problem: str | None = None
    for name in wanted:
        item = pending.get(name)
        if item is None:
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
        unknown=tuple(name for name in wanted if name not in pending),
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
