"""One MCP server connection: a supervised session with restarts and time limits.

:class:`McpConnection` owns everything about one configured server. A single
supervisor task opens the session, keeps it for as long as it works, and reopens
it with exponential backoff when it does not; the state machine in
``lifecycle.py`` records where it is. Requests from any other task
(:meth:`McpConnection.call_tool` and friends) go to the current session under a
time limit and report back what they learn about the connection's health:

* a request that times out moves ``READY`` to ``DEGRADED``; ``degraded_limit``
  timeouts in a row make the supervisor reconnect;
* a request that finds the connection gone makes the supervisor reconnect at once;
* any answer from the server, including a protocol error, is a sign of life.

How a session is opened is injected (:data:`SessionFactory`): production uses the
official SDK (``_sdk.py``), tests script a fake. The session is entered and exited
by the supervisor task only, as the SDK's transports require, and shutting down
waits for that exit, so a stdio child process is gone when :meth:`close` returns.

Waiting for the user (a form, an OAuth browser step) does not count against a
request's time limit: the deadlines of the requests in flight are pushed back by
the time the user took, up to ``input_timeout_s``.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final, TypeVar

from atrox.core.clock import Clock
from atrox.core.errors import ObserverError
from atrox.core.statemachine import StateMachine, TransitionObserver
from atrox.extensions.mcp.config import McpServerConfig
from atrox.extensions.mcp.errors import (
    McpAuthorizationError,
    McpConnectionLost,
    McpError,
    McpTimeout,
    McpUnavailable,
)
from atrox.extensions.mcp.lifecycle import (
    BackoffPolicy,
    ConnectionState,
    new_connection_machine,
)
from atrox.extensions.mcp.model import (
    CallResult,
    McpSession,
    PromptResult,
    RemotePrompt,
    RemoteResource,
    RemoteTool,
    ResourceContent,
    ServerIdentity,
)
from atrox.extensions.mcp.userinput import UserInputHandler, UserInputRequest, UserInputResponse

__all__ = [
    "ConnectionSettings",
    "McpConnection",
    "SessionContext",
    "SessionFactory",
]

T = TypeVar("T")

_CONNECTED: Final[frozenset[ConnectionState]] = frozenset(
    {ConnectionState.READY, ConnectionState.DEGRADED}
)
_STARTING: Final[frozenset[ConnectionState]] = frozenset(
    {ConnectionState.DISCONNECTED, ConnectionState.CONNECTING}
)
# Slack on top of `shutdown_timeout_s` before `close` stops waiting for the supervisor.
_CLOSE_MARGIN_S: Final[float] = 2.0


@dataclass(frozen=True, slots=True)
class ConnectionSettings:
    """Time limits and restart policy shared by the connections of a session.

    Attributes:
        connect_timeout_s: Limit for starting the server, negotiating the protocol
            and listing its tools (a server's ``startupTimeoutSec`` overrides it).
        call_timeout_s: Limit for one tool call (a server's ``toolTimeoutSec``
            overrides it).
        request_timeout_s: Limit for every other request (lists, resource reads,
            prompts).
        shutdown_timeout_s: Limit for closing a session; past it the supervisor is
            cancelled.
        input_timeout_s: Longest wait for the user (a form or an OAuth browser
            step) that is not counted against a request's own limit.
        degraded_limit: Timeouts in a row after which the connection is reopened.
        backoff: Delays between reconnect attempts and the restart budget.
    """

    connect_timeout_s: float = 30.0
    call_timeout_s: float = 60.0
    request_timeout_s: float = 30.0
    shutdown_timeout_s: float = 15.0
    input_timeout_s: float = 300.0
    degraded_limit: int = 3
    backoff: BackoffPolicy = field(default_factory=BackoffPolicy)

    def __post_init__(self) -> None:
        """Reject limits that are not positive: no call may wait forever."""
        limits = (
            self.connect_timeout_s,
            self.call_timeout_s,
            self.request_timeout_s,
            self.shutdown_timeout_s,
            self.input_timeout_s,
        )
        if any(not 0 < limit < float("inf") for limit in limits):
            raise ValueError("every timeout must be a finite number greater than zero")
        if self.degraded_limit < 1:
            raise ValueError("degraded_limit must be at least 1")


@dataclass(frozen=True, slots=True)
class SessionContext:
    """What a connection gives the session it opens.

    Attributes:
        on_input: Puts a server's question to the user, or ``None`` when no front
            end can (the capability is then not advertised).
        user_wait: An async context manager to wrap any other wait for the user
            (the OAuth browser step): it pauses the time limits of the requests in
            flight and raises ``TimeoutError`` after ``input_timeout_s``.
        on_tools_changed: Called when the server announces a changed tool list.
    """

    on_input: Callable[[UserInputRequest], Awaitable[UserInputResponse]] | None
    user_wait: Callable[[], AbstractAsyncContextManager[None]]
    on_tools_changed: Callable[[], None]


SessionFactory = Callable[
    [McpServerConfig, SessionContext], AbstractAsyncContextManager[McpSession]
]
"""Opens a session to a configured server. Entering connects (start the process,
negotiate the protocol version) and raises ``McpError`` or ``OSError`` on failure;
exiting disconnects and, for a stdio server, ends the child process."""


class _Kind(Enum):
    STOP = "stop"
    RESTART = "restart"
    LOST = "lost"
    REFRESH = "refresh"
    CONNECT_FAILED = "connect_failed"


@dataclass(frozen=True, slots=True)
class _Command:
    """A message to the supervisor. ``generation`` ties LOST/REFRESH to one session."""

    kind: _Kind
    generation: int = 0
    reason: str = ""


@dataclass(frozen=True, slots=True)
class _Outcome:
    """How one session ended, and whether it had been up long enough to count as healthy."""

    kind: _Kind
    reason: str = ""
    stable: bool = False
    fatal: bool = False


@dataclass(slots=True)
class _Live:
    """The current session and its health counter."""

    session: McpSession
    generation: int
    timeouts: int = 0


class McpConnection:
    """A supervised connection to one MCP server.

    Create it, call :meth:`start` from a running event loop, and :meth:`close` it
    when the session ends. Everything else can be called at any time; requests made
    while the server is not connected raise ``McpUnavailable`` at once.
    """

    def __init__(  # noqa: PLR0913 - keyword-only dependencies
        self,
        config: McpServerConfig,
        *,
        session_factory: SessionFactory,
        clock: Clock,
        settings: ConnectionSettings | None = None,
        input_handler: UserInputHandler | None = None,
        observers: tuple[TransitionObserver[ConnectionState], ...] = (),
    ) -> None:
        """Create the connection in ``DISCONNECTED``; nothing is started yet.

        Args:
            config: The server's definition.
            session_factory: How to open a session to it.
            clock: Time source for backoff delays and uptime.
            settings: Time limits and restart policy; defaults apply if omitted.
            input_handler: The front end's way of asking the user, if any.
            observers: State-machine observers subscribed from the start, e.g.
                ``bus.state_observer("mcp:" + name)``.
        """
        self._config: Final[McpServerConfig] = config
        self._factory: Final[SessionFactory] = session_factory
        self._clock: Final[Clock] = clock
        self._settings: Final[ConnectionSettings] = settings or ConnectionSettings()
        self._input_handler: Final[UserInputHandler | None] = input_handler
        self._machine: Final[StateMachine[ConnectionState]] = new_connection_machine(config.name)
        self._changed: Final[asyncio.Event] = asyncio.Event()
        self._machine.subscribe(lambda old, new, reason: self._changed.set())
        for observer in observers:
            self._machine.subscribe(observer)
        self._commands: Final[asyncio.Queue[_Command]] = asyncio.Queue()
        self._deadlines: Final[set[asyncio.Timeout]] = set()
        self._task: asyncio.Task[None] | None = None
        self._connect_deadline: asyncio.Timeout | None = None
        self._live: _Live | None = None
        self._generation = 0
        self._tools: tuple[RemoteTool, ...] = ()
        self._tools_revision = 0
        self._identity: ServerIdentity | None = None
        self._last_error: str | None = None

    # --- read-only views ------------------------------------------------------------

    @property
    def name(self) -> str:
        """The server's configured name."""
        return self._config.name

    @property
    def config(self) -> McpServerConfig:
        """The server's definition."""
        return self._config

    @property
    def state(self) -> ConnectionState:
        """The current lifecycle state."""
        return self._machine.state

    @property
    def identity(self) -> ServerIdentity | None:
        """What the server said about itself the last time it connected."""
        return self._identity

    @property
    def last_error(self) -> str | None:
        """Why the last connection attempt or session failed, if one did."""
        return self._last_error

    @property
    def tools(self) -> tuple[RemoteTool, ...]:
        """The server's tools as last listed, in the server's order.

        The list survives a lost connection, so the tools advertised to the model
        do not vanish while the server restarts.
        """
        return self._tools

    @property
    def tools_revision(self) -> int:
        """A counter that goes up each time the listed tool definitions change."""
        return self._tools_revision

    def subscribe(self, observer: TransitionObserver[ConnectionState]) -> Callable[[], None]:
        """Register a state-machine observer; returns the function that removes it."""
        return self._machine.subscribe(observer)

    # --- lifecycle ------------------------------------------------------------------

    def start(self) -> None:
        """Start the supervisor task. Does nothing if already started or closed."""
        if self._task is not None or self._machine.state is not ConnectionState.DISCONNECTED:
            return
        loop = asyncio.get_running_loop()
        self._task = loop.create_task(self._supervise(), name=f"mcp:{self.name}")

    async def wait_started(self, timeout_s: float) -> ConnectionState:
        """Wait until the first connection attempt has an outcome, and return the state.

        Returns as soon as the state is anything but ``DISCONNECTED`` or
        ``CONNECTING`` (so ``READY``, or ``RECONNECTING`` after a failed attempt),
        or when ``timeout_s`` has passed.
        """
        try:
            async with asyncio.timeout(timeout_s):
                while self._machine.state in _STARTING:
                    self._changed.clear()
                    await self._changed.wait()
        except TimeoutError:
            pass
        return self._machine.state

    def restart(self) -> None:
        """Ask the supervisor to reconnect now, with a fresh restart budget.

        This is the way out of ``FAILED``. Has no effect before :meth:`start` or
        after :meth:`close`.
        """
        self._commands.put_nowait(_Command(_Kind.RESTART))

    def request_refresh(self) -> None:
        """Ask the supervisor to list the server's tools again."""
        self._commands.put_nowait(_Command(_Kind.REFRESH, self._generation))

    async def close(self) -> None:
        """Shut the connection down and wait until its session is closed.

        Idempotent. For a stdio server the child process (and its descendants) has
        exited when this returns. If the caller is cancelled while waiting, the
        shutdown still runs to its end in the background.
        """
        task = self._task
        if task is None:
            if self._machine.state is ConnectionState.DISCONNECTED:
                self._move(ConnectionState.CLOSED, "closed before it was started")
            return
        if task.done():
            return
        self._commands.put_nowait(_Command(_Kind.STOP))
        attempt = self._connect_deadline
        if attempt is not None and not attempt.expired():
            # A connection attempt reads no commands. Ending its time limit now
            # makes it fail the ordinary way, with the session's own cleanup,
            # and the supervisor then finds the STOP.
            attempt.reschedule(asyncio.get_running_loop().time())
        limit = self._settings.shutdown_timeout_s + _CLOSE_MARGIN_S
        done, _ = await asyncio.wait({task}, timeout=limit)
        if not done:
            # Last resort. The cancelled supervisor still leaves its session, which
            # is bounded by the same limit, so wait that long again.
            task.cancel()
            await asyncio.wait({task}, timeout=limit)

    # --- requests -------------------------------------------------------------------

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout_s: float | None = None
    ) -> CallResult:
        """Call a tool by the server's own name.

        Args:
            name: The tool's name on the server.
            arguments: The arguments object.
            timeout_s: Time limit; defaults to the server's ``toolTimeoutSec`` or
                the settings' ``call_timeout_s``.

        Raises:
            McpUnavailable: The server is not connected, or the connection was lost
                during the call.
            McpTimeout: The call did not finish in time (it is cancelled).
            McpCallError: The server answered with a protocol error.
        """
        limit = timeout_s or self._config.tool_timeout_s or self._settings.call_timeout_s
        return await self._request(
            lambda session: session.call_tool(name, arguments), limit, f"tool `{name}`"
        )

    async def list_resources(self) -> tuple[RemoteResource, ...]:
        """List the server's resources. Raises like :meth:`call_tool`."""
        return await self._request(
            lambda session: session.list_resources(),
            self._settings.request_timeout_s,
            "resources/list",
        )

    async def read_resource(self, uri: str) -> tuple[ResourceContent, ...]:
        """Read one resource. Raises like :meth:`call_tool`."""
        return await self._request(
            lambda session: session.read_resource(uri),
            self._settings.request_timeout_s,
            f"resource `{uri}`",
        )

    async def list_prompts(self) -> tuple[RemotePrompt, ...]:
        """List the server's prompt templates. Raises like :meth:`call_tool`."""
        return await self._request(
            lambda session: session.list_prompts(),
            self._settings.request_timeout_s,
            "prompts/list",
        )

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> PromptResult:
        """Render one prompt template. Raises like :meth:`call_tool`."""
        return await self._request(
            lambda session: session.get_prompt(name, arguments),
            self._settings.request_timeout_s,
            f"prompt `{name}`",
        )

    async def _request(
        self, send: Callable[[McpSession], Awaitable[T]], limit: float, what: str
    ) -> T:
        live = self._live
        if live is None or self._machine.state not in _CONNECTED:
            detail = f": {self._last_error}" if self._last_error else ""
            raise McpUnavailable(f"MCP server `{self.name}` is {self._machine.state.value}{detail}")
        try:
            async with self._limit(limit):
                result = await send(live.session)
        except TimeoutError:
            self._note_timeout(live, f"{what} timed out after {limit:g}s")
            raise McpTimeout(
                f"MCP server `{self.name}`: {what} timed out after {limit:g}s", timeout_s=limit
            ) from None
        except McpConnectionLost as exc:
            self._mark_lost(live, str(exc))
            raise
        except McpError:
            self._note_alive(live)
            raise
        self._note_alive(live)
        return result

    def _note_timeout(self, live: _Live, reason: str) -> None:
        if live is not self._live:
            return
        live.timeouts += 1
        if self._machine.state is ConnectionState.READY:
            self._move(ConnectionState.DEGRADED, reason)
        if live.timeouts >= self._settings.degraded_limit:
            self._mark_lost(live, f"{live.timeouts} requests in a row timed out")

    def _mark_lost(self, live: _Live, reason: str) -> None:
        """Retire a session that turned out to be dead, and wake the supervisor.

        The state changes here, in the task that noticed, so that the very next
        request fails fast instead of being sent into the dead session.
        """
        if live is not self._live:
            return
        self._live = None
        self._last_error = reason
        self._move(ConnectionState.RECONNECTING, reason)
        self._commands.put_nowait(_Command(_Kind.LOST, live.generation, reason))

    def _note_alive(self, live: _Live) -> None:
        if live is not self._live:
            return
        live.timeouts = 0
        if self._machine.state is ConnectionState.DEGRADED:
            self._move(ConnectionState.READY, "the server answered again")

    # --- time limits and waiting for the user ---------------------------------------

    @asynccontextmanager
    async def _limit(self, seconds: float) -> AsyncIterator[asyncio.Timeout]:
        """Apply a time limit that :meth:`_user_wait` can push back."""
        async with asyncio.timeout(seconds) as deadline:
            self._deadlines.add(deadline)
            try:
                yield deadline
            finally:
                self._deadlines.discard(deadline)

    def _shift(self, deadlines: list[asyncio.Timeout], seconds: float) -> None:
        for deadline in deadlines:
            when = deadline.when()
            # Only limits that are still running: a finished request's deadline is
            # no longer in the set, an expired one must stay expired.
            if deadline in self._deadlines and when is not None and not deadline.expired():
                deadline.reschedule(when + seconds)

    @asynccontextmanager
    async def _user_wait(self) -> AsyncIterator[None]:
        """Pause the limits of the requests in flight while the user is asked something."""
        allowance = self._settings.input_timeout_s
        loop = asyncio.get_running_loop()
        started = loop.time()
        # Exactly the requests in flight now are paused. One that starts while the
        # user is still thinking was never given the extra time, so nothing is
        # taken back from it afterwards.
        paused = list(self._deadlines)
        self._shift(paused, allowance)
        try:
            async with asyncio.timeout(allowance):
                yield
        finally:
            # Take back what was not used: the net effect is "the wait did not count".
            self._shift(paused, min(loop.time() - started, allowance) - allowance)

    async def _ask_user(self, request: UserInputRequest) -> UserInputResponse:
        handler = self._input_handler
        if handler is None:
            return UserInputResponse(action="cancel")
        try:
            async with self._user_wait():
                return await handler.request_input(request)
        except Exception:
            # Boundary to the front end: a form that timed out or broke is a
            # cancelled form, and the server is told so.
            return UserInputResponse(action="cancel")

    def _context(self) -> SessionContext:
        return SessionContext(
            on_input=self._ask_user if self._input_handler is not None else None,
            user_wait=self._user_wait,
            on_tools_changed=self.request_refresh,
        )

    # --- the supervisor -------------------------------------------------------------

    def _move(self, to: ConnectionState, reason: str) -> None:
        # A failing observer must not derail the lifecycle: the state has changed
        # (StateMachine commits before it notifies) and that is what matters here.
        with contextlib.suppress(ObserverError):
            self._machine.transition(to, reason=reason)

    async def _supervise(self) -> None:
        failures = 0
        reason = "starting"
        closing = "closed"
        try:
            while True:
                self._move(ConnectionState.CONNECTING, reason)
                outcome = await self._run_session()
                if outcome.kind is _Kind.STOP:
                    return
                if outcome.kind is _Kind.RESTART:
                    failures = 0
                    reason = "restart requested"
                    self._enter_reconnecting(reason)
                    continue
                if outcome.stable:
                    failures = 0
                failures += 1
                self._last_error = outcome.reason
                self._enter_reconnecting(outcome.reason)
                command = await self._next_command(self._retry_delay(outcome, failures))
                if command is _Kind.STOP:
                    return
                if command is _Kind.RESTART:
                    failures = 0
                    reason = "restart requested"
                else:
                    reason = f"reconnecting (attempt {failures + 1})"
        except Exception as exc:
            # Task boundary: a bug in a session implementation ends this
            # connection (visibly, through the transition's reason) and nothing else.
            self._last_error = closing = f"internal error: {type(exc).__name__}: {exc}"
        finally:
            self._live = None
            if not self._machine.is_terminal:
                self._move(ConnectionState.CLOSED, closing)

    def _retry_delay(self, outcome: _Outcome, failures: int) -> float | None:
        """Return how long to wait before the next attempt; ``None`` after giving up.

        Giving up moves the connection to ``FAILED``.
        """
        backoff = self._settings.backoff
        if outcome.fatal:
            # Trying again would only put the same question to the user.
            self._move(ConnectionState.FAILED, outcome.reason)
            return None
        if backoff.exhausted(failures):
            self._move(
                ConnectionState.FAILED,
                f"gave up after {failures} failed attempts: {outcome.reason}",
            )
            return None
        return backoff.delay(failures)

    def _enter_reconnecting(self, reason: str) -> None:
        # A request that found the session dead has already made this move.
        if self._machine.state is not ConnectionState.RECONNECTING:
            self._move(ConnectionState.RECONNECTING, reason)

    async def _run_session(self) -> _Outcome:
        """Open one session, serve it until it ends, and close it. Never raises ``McpError``.

        The session's context manager is left the way ``async with`` would leave
        it, exception included: the SDK's transports run in task groups that end a
        broken session by cancelling this task, and only their own exit can turn
        that cancellation back into the error that caused it.
        """
        stack = AsyncExitStack()
        outcome: _Outcome | None = None
        try:
            outcome = await self._connect_and_serve(stack)
        except BaseException as exc:
            if not await self._leave_session(stack, exc):
                raise
        else:
            await self._leave_session(stack, None)
        finally:
            self._live = None
        if outcome is None:
            # The session ended underneath `_serve`.
            reason = self._last_error or "the session ended unexpectedly"
            outcome = _Outcome(_Kind.LOST, reason)
        return outcome

    async def _connect_and_serve(self, stack: AsyncExitStack) -> _Outcome:
        limit = self._config.startup_timeout_s or self._settings.connect_timeout_s
        try:
            async with self._limit(limit) as deadline:
                self._connect_deadline = deadline
                session = await stack.enter_async_context(
                    self._factory(self._config, self._context())
                )
                tools = await session.list_tools()
        except TimeoutError:
            return _Outcome(_Kind.CONNECT_FAILED, f"timed out after {limit:g}s while connecting")
        except McpAuthorizationError as exc:
            return _Outcome(_Kind.CONNECT_FAILED, str(exc), fatal=True)
        except (McpError, OSError) as exc:
            return _Outcome(_Kind.CONNECT_FAILED, str(exc) or type(exc).__name__)
        finally:
            self._connect_deadline = None
        connected_at = self._clock.monotonic()
        self._generation += 1
        live = _Live(session, self._generation)
        self._live = live
        self._identity = session.identity
        self._set_tools(tools)
        self._last_error = None
        self._move(
            ConnectionState.READY,
            f"connected (protocol {session.identity.protocol_version}, {len(tools)} tools)",
        )
        outcome = await self._serve(live)
        uptime = self._clock.monotonic() - connected_at
        stable = uptime >= self._settings.backoff.stable_after_s
        return _Outcome(outcome.kind, outcome.reason, stable)

    async def _leave_session(self, stack: AsyncExitStack, exc: BaseException | None) -> bool:
        """Exit the session's context, bounded in time; return whether ``exc`` is dealt with.

        ``True`` means the caller carries on (the session is over, for a reason now
        in ``last_error`` if it was a bad one); ``False`` means ``exc`` must be
        raised again: it is a real cancellation of the supervisor, or a bug.
        """
        limit = self._settings.shutdown_timeout_s
        absorbed = False
        try:
            async with asyncio.timeout(limit):
                absorbed = bool(
                    await stack.__aexit__(
                        type(exc) if exc is not None else None,
                        exc,
                        exc.__traceback__ if exc is not None else None,
                    )
                )
        except TimeoutError:
            self._last_error = f"closing the session timed out after {limit:g}s"
        except (McpError, OSError) as error:
            # The exit's own verdict on how the session ended replaces `exc`.
            self._last_error = str(error) or type(error).__name__
            absorbed = True
        if exc is None:
            return True
        if isinstance(exc, asyncio.CancelledError):
            # A cancellation the session's own task group delivered has been taken
            # back by its exit (`cancelling()` is 0 again). One that is still
            # pending came from outside and must end the supervisor.
            task = asyncio.current_task()
            return absorbed and (task is None or task.cancelling() == 0)
        return False

    async def _serve(self, live: _Live) -> _Outcome:
        """Wait for something to happen to a connected session."""
        while True:
            command = await self._commands.get()
            if command.kind in (_Kind.STOP, _Kind.RESTART):
                return _Outcome(command.kind)
            if command.generation != live.generation:
                continue  # about an earlier session
            if command.kind is _Kind.LOST:
                return _Outcome(_Kind.LOST, command.reason or "connection lost")
            if command.kind is _Kind.REFRESH:
                lost = await self._refresh_tools(live)
                if lost is not None:
                    return lost

    async def _refresh_tools(self, live: _Live) -> _Outcome | None:
        limit = self._settings.request_timeout_s
        try:
            async with self._limit(limit):
                tools = await live.session.list_tools()
        except TimeoutError:
            self._note_timeout(live, f"tools/list timed out after {limit:g}s")
            return None
        except McpConnectionLost as exc:
            return _Outcome(_Kind.LOST, str(exc))
        except McpError as exc:
            if self._machine.state is ConnectionState.READY:
                self._move(ConnectionState.DEGRADED, f"tools/list failed: {exc}")
            return None
        self._set_tools(tools)
        self._note_alive(live)
        return None

    def _set_tools(self, tools: tuple[RemoteTool, ...]) -> None:
        try:
            changed = tools != self._tools
        except RecursionError:
            changed = True  # a definition nested too deeply to compare; the manager drops it
        if changed:
            self._tools = tools
            self._tools_revision += 1

    async def _next_command(self, delay_s: float | None) -> _Kind | None:
        """Wait for STOP or RESTART, or until ``delay_s`` has passed (``None``: forever).

        Returns the command, or ``None`` when the delay ran out. Commands about a
        session that no longer exists are dropped.
        """
        sleeper: asyncio.Future[None] | None = None
        if delay_s is not None:
            sleeper = asyncio.ensure_future(self._clock.sleep(delay_s))
        try:
            while True:
                getter = asyncio.ensure_future(self._commands.get())
                waiting: set[asyncio.Future[Any]] = {getter}
                if sleeper is not None:
                    waiting.add(sleeper)
                try:
                    await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    if not getter.done():
                        getter.cancel()
                if getter.done() and not getter.cancelled():
                    kind = getter.result().kind
                    if kind in (_Kind.STOP, _Kind.RESTART):
                        return kind
                    continue
                return None
        finally:
            if sleeper is not None and not sleeper.done():
                sleeper.cancel()
