"""The MCP client manager: every configured server of a session behind one object.

:class:`McpManager` creates one :class:`~atrox.extensions.mcp.connection.McpConnection`
per enabled server, starts them together, and offers the session-wide views the
engine and the front ends need:

* :meth:`McpManager.tools`: every tool as an :class:`~atrox.extensions.mcp.tools.McpTool`,
  ordered by server name and then tool name, so the tool block of the prompt is
  the same on every start no matter which server connected first;
* :meth:`McpManager.tool_hashes`: the definition hash of each tool, for the safety
  layer to pin and compare;
* resources and prompts, addressed by server name (prompts also get a
  ``mcp__server__prompt`` command name for slash commands);
* :meth:`McpManager.status`: one line of state per server for the UI.

It is built by the composition root (``atrox.app``) and holds no global state::

    manager = McpManager(loaded.servers, clock=clock, sdk=SdkSettings(home=home))
    async with manager:                      # starts, and closes on the way out
        await manager.wait_started(10)
        registry_tools = manager.tools()
"""

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import TracebackType
from typing import Any, Final

from atrox.core.clock import Clock
from atrox.core.errors import AtroxError
from atrox.core.statemachine import TransitionObserver
from atrox.extensions.mcp._sdk import SdkSettings, sdk_session_factory
from atrox.extensions.mcp.config import McpServerConfig
from atrox.extensions.mcp.connection import ConnectionSettings, McpConnection, SessionFactory
from atrox.extensions.mcp.errors import McpError, McpUnavailable
from atrox.extensions.mcp.lifecycle import ConnectionState
from atrox.extensions.mcp.model import (
    PromptArgument,
    PromptResult,
    RemoteResource,
    RemoteTool,
    ResourceContent,
)
from atrox.extensions.mcp.naming import qualified_names
from atrox.extensions.mcp.tools import McpTool
from atrox.extensions.mcp.userinput import UserInputHandler

__all__ = [
    "WARNING_TOOL_REJECTED",
    "McpManager",
    "McpPrompt",
    "McpResource",
    "ServerStatus",
    "ToolProblem",
]

WARNING_TOOL_REJECTED: Final[str] = "mcp.tool_rejected"
"""Warning code: a server listed a tool whose definition cannot be advertised."""

_MAX_REASON_CHARS: Final[int] = 300


@dataclass(frozen=True, slots=True)
class ServerStatus:
    """One server's state, for display.

    Attributes:
        name: The configured server name.
        state: Its lifecycle state.
        transport: ``stdio`` or ``http``.
        tool_count: Number of tools it listed.
        protocol_version: The negotiated protocol version, once connected.
        error: Why the last attempt or session failed, if one did.
    """

    name: str
    state: ConnectionState
    transport: str
    tool_count: int = 0
    protocol_version: str | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ToolProblem:
    """A tool that a server listed but that was left out.

    Attributes:
        server: The configured server name.
        tool: The tool's name on the server.
        reason: What is wrong with its definition.
    """

    server: str
    tool: str
    reason: str


def _definition_problem(remote: RemoteTool, caller: McpConnection) -> str | None:
    """Return why ``remote`` cannot be turned into a tool, or ``None`` if it can.

    The definition comes from a server and may be malformed or hostile, so
    building the adapter is tried here, once, for each tool on its own.
    """
    if remote.rejected is not None:
        return remote.rejected
    try:
        McpTool(name="mcp__check__check", server=caller.name, remote=remote, caller=caller)
    except (AtroxError, ValueError, TypeError) as exc:
        text = f"{type(exc).__name__}: {exc}"
        return text[:_MAX_REASON_CHARS]
    return None


@dataclass(frozen=True, slots=True)
class McpResource:
    """A resource together with the server that offers it."""

    server: str
    resource: RemoteResource


@dataclass(frozen=True, slots=True)
class McpPrompt:
    """A server's prompt template, ready to be offered as a slash command.

    Attributes:
        command: Unique command name, ``mcp__server__prompt``.
        server: The configured server name.
        name: The prompt's name on the server.
        description: What the prompt is for, if the server says.
        arguments: The template's arguments, in the server's order.
    """

    command: str
    server: str
    name: str
    description: str | None = None
    arguments: tuple[PromptArgument, ...] = ()


class McpManager:
    """Owns the MCP connections of one session."""

    def __init__(  # noqa: PLR0913 - keyword-only wiring done once by the composition root
        self,
        servers: Sequence[McpServerConfig],
        *,
        clock: Clock,
        settings: ConnectionSettings | None = None,
        sdk: SdkSettings | None = None,
        input_handler: UserInputHandler | None = None,
        session_factory: SessionFactory | None = None,
        observer_factory: Callable[[str], TransitionObserver[ConnectionState]] | None = None,
        warn: Callable[[str, str, Mapping[str, Any]], None] | None = None,
    ) -> None:
        """Create the connections (not started) for every enabled server.

        Args:
            servers: The definitions to use (``LoadedMcpConfig.servers``).
                Disabled ones are kept for :meth:`status` but never started.
            clock: Time source for backoff delays.
            settings: Time limits and restart policy for every connection.
            sdk: Client identity, ATROX home directory and OAuth handler for the
                SDK-backed sessions.
            input_handler: The front end's way of answering servers' questions.
            session_factory: Replaces the SDK-backed sessions (tests).
            observer_factory: Called with ``"mcp:<server>"`` for each connection;
                the returned observer is subscribed to its state machine
                (``EventBus.state_observer`` fits).
            warn: Called as ``warn(code, message, details)`` for things the user
                should know about but that stop nothing, such as a tool that was
                disabled. The app publishes them as ``WarningEvent``.

        Raises:
            ValueError: Two definitions share a name.
        """
        names = [config.name for config in servers]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate MCP server names: {', '.join(duplicates)}")
        factory = session_factory or sdk_session_factory(sdk)
        self._settings: Final[ConnectionSettings] = settings or ConnectionSettings()
        self._warn: Final[Callable[[str, str, Mapping[str, Any]], None] | None] = warn
        self._warned: Final[set[ToolProblem]] = set()
        self._tool_problems: tuple[ToolProblem, ...] = ()
        self._disabled: Final[tuple[McpServerConfig, ...]] = tuple(
            config for config in servers if config.disabled
        )
        self._connections: Final[dict[str, McpConnection]] = {
            config.name: McpConnection(
                config,
                session_factory=factory,
                clock=clock,
                settings=self._settings,
                input_handler=input_handler,
                observers=((observer_factory(f"mcp:{config.name}"),) if observer_factory else ()),
            )
            for config in sorted(servers, key=lambda config: config.name)
            if not config.disabled
        }

    # --- lifecycle ------------------------------------------------------------------

    @property
    def connections(self) -> Mapping[str, McpConnection]:
        """The connections by server name, in name order (enabled servers only)."""
        return self._connections

    def start(self) -> None:
        """Start connecting to every enabled server, in the background."""
        for connection in self._connections.values():
            connection.start()

    async def wait_started(self, timeout_s: float) -> None:
        """Wait until every server's first connection attempt has an outcome.

        Returns after ``timeout_s`` at the latest; servers still connecting then
        simply have no tools yet.
        """
        if self._connections:
            await asyncio.gather(
                *(connection.wait_started(timeout_s) for connection in self._connections.values())
            )

    async def close(self) -> None:
        """Close every connection, concurrently, and wait for all of them."""
        if self._connections:
            await asyncio.gather(
                *(connection.close() for connection in self._connections.values()),
                return_exceptions=True,
            )

    async def __aenter__(self) -> "McpManager":
        """Start the connections."""
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the connections."""
        await self.close()

    def status(self) -> tuple[ServerStatus, ...]:
        """Return one status per configured server (disabled ones included), by name."""
        statuses = [
            ServerStatus(
                name=connection.name,
                state=connection.state,
                transport=connection.config.transport,
                tool_count=len(connection.tools),
                protocol_version=(
                    connection.identity.protocol_version if connection.identity else None
                ),
                error=connection.last_error,
            )
            for connection in self._connections.values()
        ]
        statuses += [
            ServerStatus(
                name=config.name,
                state=ConnectionState.DISCONNECTED,
                transport=config.transport,
                error="disabled in the configuration",
            )
            for config in self._disabled
        ]
        return tuple(sorted(statuses, key=lambda status: status.name))

    # --- tools ----------------------------------------------------------------------

    def tools(self) -> tuple[McpTool, ...]:
        """Return every known tool, ordered by server name, then tool name.

        The snapshot reflects the tool lists as last fetched; a server that is
        reconnecting keeps its tools (calls fail fast until it is back). Call it
        again after :meth:`wait_started` or a refresh to pick up changes.

        A definition that cannot be advertised (a schema holding ``NaN``, nested
        beyond what can be serialised, ...) disables that one tool: it is left
        out, listed by :meth:`tool_problems` and reported once through ``warn``.
        The other tools, of the same server and of every other, are unaffected.
        """
        usable: dict[str, dict[str, RemoteTool]] = {}
        problems: list[ToolProblem] = []
        for server, connection in self._connections.items():
            by_name: dict[str, RemoteTool] = {}
            for remote in connection.tools:
                if remote.name in by_name:
                    continue  # listed twice: one tool, the first definition wins
                reason = _definition_problem(remote, connection)
                if reason is None:
                    by_name[remote.name] = remote
                else:
                    problems.append(ToolProblem(server, remote.name, reason))
            usable[server] = by_name
        self._record(problems)
        names = qualified_names(
            (server, name) for server, by_name in usable.items() for name in by_name
        )
        return tuple(
            McpTool(
                name=names[(server, remote_name)],
                server=server,
                remote=by_name[remote_name],
                caller=self._connections[server],
                always_load=self._connections[server].config.always_load,
            )
            for server, by_name in usable.items()
            for remote_name in sorted(by_name)
        )

    def tool_problems(self) -> tuple[ToolProblem, ...]:
        """Return the tools left out of the last :meth:`tools` call, and why."""
        return self._tool_problems

    def _record(self, problems: list[ToolProblem]) -> None:
        self._tool_problems = tuple(problems)
        for problem in problems:
            if problem in self._warned or self._warn is None:
                continue
            self._warned.add(problem)
            self._warn(
                WARNING_TOOL_REJECTED,
                f"MCP server `{problem.server}`: tool `{problem.tool}` is disabled: "
                f"{problem.reason}",
                {"server": problem.server, "tool": problem.tool, "reason": problem.reason},
            )

    def tool_hashes(self) -> dict[str, str]:
        """Return ``{model-facing tool name: definition hash}`` for every known tool."""
        return {tool.spec.name: tool.definition_hash for tool in self.tools()}

    def instructions(self) -> dict[str, str]:
        """Return the usage instructions servers offered, by server name."""
        return {
            name: connection.identity.instructions
            for name, connection in self._connections.items()
            if connection.identity is not None and connection.identity.instructions
        }

    # --- resources and prompts ------------------------------------------------------

    async def list_resources(self) -> tuple[McpResource, ...]:
        """List the resources of every connected server, by server name then URI.

        Servers that are not connected, or that fail to answer, are left out.
        """
        result: list[McpResource] = []
        for server, connection in self._connections.items():
            try:
                resources = await connection.list_resources()
            except McpError:
                continue
            result.extend(
                McpResource(server, resource)
                for resource in sorted(resources, key=lambda resource: resource.uri)
            )
        return tuple(result)

    async def read_resource(self, server: str, uri: str) -> tuple[ResourceContent, ...]:
        """Read one resource from ``server``.

        Raises:
            McpUnavailable: Unknown server, or not connected.
            McpError: The read failed (see ``McpConnection.read_resource``).
        """
        return await self._connection(server).read_resource(uri)

    async def list_prompts(self) -> tuple[McpPrompt, ...]:
        """List the prompts of every connected server, by server name then prompt name.

        Servers that are not connected, or that fail to answer, are left out.
        """
        found: list[tuple[str, str, str | None, tuple[PromptArgument, ...]]] = []
        for server, connection in self._connections.items():
            try:
                prompts = await connection.list_prompts()
            except McpError:
                continue
            found.extend(
                (server, prompt.name, prompt.description or prompt.title, prompt.arguments)
                for prompt in sorted(prompts, key=lambda prompt: prompt.name)
            )
        commands = qualified_names((server, name) for server, name, _, _ in found)
        return tuple(
            McpPrompt(commands[(server, name)], server, name, description, arguments)
            for server, name, description, arguments in found
        )

    async def get_prompt(
        self, server: str, name: str, arguments: Mapping[str, str] | None = None
    ) -> PromptResult:
        """Render one prompt of ``server``.

        Raises:
            McpUnavailable: Unknown server, or not connected.
            McpError: The request failed (see ``McpConnection.get_prompt``).
        """
        return await self._connection(server).get_prompt(name, arguments or {})

    def _connection(self, server: str) -> McpConnection:
        connection = self._connections.get(server)
        if connection is None:
            raise McpUnavailable(f"there is no enabled MCP server named `{server}`")
        return connection
