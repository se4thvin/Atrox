"""The connection state machine, backoff and the supervisor, driven by a fake clock."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping
from typing import Any

import anyio
import pytest
from mcp_fakes import ECHO, FakeServer, now, refused, settle

from atrox.core import FakeClock
from atrox.core.testing import assert_transition_table
from atrox.extensions.mcp import (
    CONNECTION_TRANSITIONS,
    BackoffPolicy,
    CallResult,
    ConnectionSettings,
    ConnectionState,
    McpAuthorizationError,
    McpCallError,
    McpConnection,
    McpConnectionLost,
    McpTimeout,
    McpUnavailable,
    RemoteTool,
    StdioServerConfig,
    UserInputRequest,
    UserInputResponse,
    new_connection_machine,
)

S = ConnectionState
CONFIG = StdioServerConfig(name="srv", command="unused")
FAST = ConnectionSettings(
    connect_timeout_s=5.0,
    call_timeout_s=0.05,
    request_timeout_s=0.05,
    shutdown_timeout_s=2.0,
    input_timeout_s=5.0,
    backoff=BackoffPolicy(
        initial_s=1.0, factor=2.0, max_s=8.0, max_restarts=3, stable_after_s=30.0
    ),
)


class Harness:
    """A connection over a ``FakeServer``, with its transitions recorded."""

    def __init__(
        self,
        server: FakeServer,
        *,
        settings: ConnectionSettings = FAST,
        input_handler: Any = None,
        config: StdioServerConfig = CONFIG,
    ) -> None:
        self.clock = FakeClock()
        self.server = server
        self.connection = McpConnection(
            config,
            session_factory=server,
            clock=self.clock,
            settings=settings,
            input_handler=input_handler,
        )
        self.transitions: list[tuple[S, S, float, str | None]] = []
        self.connection.subscribe(
            lambda old, new, reason: self.transitions.append(
                (old, new, self.clock.monotonic(), reason)
            )
        )

    @property
    def states(self) -> list[S]:
        return [new for _, new, _, _ in self.transitions]

    def times_of(self, state: S) -> list[float]:
        return [at for _, new, at, _ in self.transitions if new is state]

    async def started(self) -> McpConnection:
        self.connection.start()
        await settle()
        return self.connection


# --- the machine and the policy -----------------------------------------------------


def test_connection_transitions() -> None:
    assert_transition_table(lambda: new_connection_machine("x"), CONNECTION_TRANSITIONS)


def test_the_machine_is_named_after_the_server_and_closed_is_terminal() -> None:
    machine = new_connection_machine("github")
    assert machine.name == "mcp:github"
    assert machine.state is S.DISCONNECTED
    assert CONNECTION_TRANSITIONS[S.CLOSED] == frozenset()
    for state in S:
        if state is not S.CLOSED:
            assert S.CLOSED in CONNECTION_TRANSITIONS[state]


def test_backoff_delays_grow_and_are_capped() -> None:
    policy = BackoffPolicy(initial_s=0.5, factor=3.0, max_s=10.0, max_restarts=4)
    assert [policy.delay(n) for n in range(1, 6)] == [0.5, 1.5, 4.5, 10.0, 10.0]
    assert policy.delay(10_000) == 10.0
    assert [policy.exhausted(n) for n in (4, 5)] == [False, True]
    with pytest.raises(ValueError, match="at least 1"):
        policy.delay(0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"initial_s": -1.0},
        {"initial_s": 5.0, "max_s": 1.0},
        {"factor": 0.5},
        {"max_restarts": -1},
        {"stable_after_s": -1.0},
    ],
)
def test_backoff_rejects_nonsense(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"backoff|must not be negative"):
        BackoffPolicy(**kwargs)


@pytest.mark.parametrize(
    "kwargs", [{"call_timeout_s": 0.0}, {"connect_timeout_s": float("inf")}, {"degraded_limit": 0}]
)
def test_settings_reject_unbounded_waits(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"timeout|degraded_limit"):
        ConnectionSettings(**kwargs)


# --- connecting and closing ---------------------------------------------------------


async def test_connects_lists_tools_and_closes() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()

    assert now(connection) is S.READY
    assert connection.tools == (ECHO,)
    assert connection.tools_revision == 1
    assert connection.identity is not None
    assert connection.identity.protocol_version == "2026-07-28"
    assert (await connection.call_tool("echo", {"text": "hi"})).text == "hi"
    assert harness.transitions[-1][3] == "connected (protocol 2026-07-28, 1 tools)"

    await connection.close()
    assert harness.states == [S.CONNECTING, S.READY, S.CLOSED]
    assert harness.server.open_sessions == 0
    await connection.close()  # idempotent
    connection.start()  # and a closed connection stays closed
    assert now(connection) is S.CLOSED
    with pytest.raises(McpUnavailable, match="`srv` is closed"):
        await connection.call_tool("echo", {})


async def test_close_before_start() -> None:
    harness = Harness(FakeServer())
    await harness.connection.close()
    assert harness.states == [S.CLOSED]
    harness.connection.start()
    await settle()
    assert harness.server.attempts == 0


async def test_requests_before_ready_fail_fast() -> None:
    harness = Harness(FakeServer())
    with pytest.raises(McpUnavailable, match="`srv` is disconnected"):
        await harness.connection.list_resources()
    await harness.connection.close()


async def test_wait_started_returns_on_the_first_outcome() -> None:
    harness = Harness(FakeServer(refused()))
    harness.connection.start()
    assert await harness.connection.wait_started(5.0) is S.RECONNECTING
    await harness.connection.close()

    hanging = Harness(FakeServer("hang"))
    hanging.connection.start()
    assert await hanging.connection.wait_started(0.01) is S.CONNECTING
    await hanging.connection.close()


# --- backoff ------------------------------------------------------------------------


async def test_failed_attempts_are_retried_with_exponential_backoff() -> None:
    harness = Harness(FakeServer(refused("boom 1"), refused("boom 2"), OSError("boom 3")))
    connection = await harness.started()
    assert now(connection) is S.RECONNECTING
    assert connection.last_error == "boom 1"

    await harness.clock.run_for(0.999)
    assert harness.server.attempts == 1
    await harness.clock.run_for(10)

    assert now(connection) is S.READY
    assert harness.connection.last_error is None
    assert harness.server.attempts == 4
    # Attempts at t=0, then after delays of 1, 2 and 4 seconds.
    assert harness.times_of(S.CONNECTING) == [0.0, 1.0, 3.0, 7.0]
    assert [reason for _, new, _, reason in harness.transitions if new is S.RECONNECTING] == [
        "boom 1",
        "boom 2",
        "boom 3",
    ]
    await connection.close()


async def test_gives_up_after_the_restart_budget_and_restart_revives() -> None:
    harness = Harness(FakeServer(*[refused("down")] * 4))
    connection = await harness.started()
    await harness.clock.run_for(60)

    assert now(connection) is S.FAILED
    assert harness.server.attempts == 4  # the first attempt plus max_restarts
    assert harness.transitions[-1][3] == "gave up after 4 failed attempts: down"
    with pytest.raises(McpUnavailable, match="`srv` is failed: down"):
        await connection.call_tool("echo", {})
    await harness.clock.run_for(600)
    assert harness.server.attempts == 4  # nothing happens on its own

    connection.restart()
    await settle()
    assert now(connection) is S.READY
    assert harness.states[-2:] == [S.CONNECTING, S.READY]
    await connection.close()


async def test_restart_during_backoff_skips_the_wait_and_resets_the_budget() -> None:
    harness = Harness(FakeServer(refused(), refused(), refused()))
    connection = await harness.started()
    await harness.clock.run_for(1)  # second attempt failed; now waiting 2 s
    assert harness.server.attempts == 2

    connection.restart()
    await settle()
    assert harness.server.attempts == 3  # at once, no clock movement
    await harness.clock.run_for(1)  # budget reset: the next delay is the initial one
    assert now(connection) is S.READY
    await connection.close()


async def test_a_connection_timeout_counts_as_a_failed_attempt() -> None:
    settings = ConnectionSettings(connect_timeout_s=0.02, backoff=FAST.backoff)
    harness = Harness(FakeServer("hang"), settings=settings)
    harness.connection.start()
    await asyncio.sleep(0.1)
    assert now(harness.connection) is S.RECONNECTING
    assert harness.connection.last_error == "timed out after 0.02s while connecting"
    await harness.clock.run_for(1)
    assert now(harness.connection) is S.READY
    await harness.connection.close()


async def test_the_servers_own_startup_timeout_wins() -> None:
    config = StdioServerConfig(name="srv", command="x", startup_timeout_s=0.02)
    harness = Harness(FakeServer("hang"), config=config)
    harness.connection.start()
    await asyncio.sleep(0.1)
    assert harness.connection.last_error == "timed out after 0.02s while connecting"
    await harness.connection.close()


# --- losing the connection ----------------------------------------------------------


async def test_a_lost_connection_is_reopened_and_tools_survive_the_gap() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    first = harness.server.session

    def die(arguments: Mapping[str, Any]) -> CallResult:
        raise McpConnectionLost("pipe closed")

    first.handlers["echo"] = die
    with pytest.raises(McpConnectionLost, match="pipe closed"):
        await connection.call_tool("echo", {})
    await settle()

    assert now(connection) is S.RECONNECTING
    assert first.closed
    assert connection.tools == (ECHO,)  # still advertised while the server restarts
    with pytest.raises(McpUnavailable, match="`srv` is reconnecting: pipe closed"):
        await connection.call_tool("echo", {})

    await harness.clock.run_for(1)
    assert now(connection) is S.READY
    assert harness.server.session is not first
    assert (await connection.call_tool("echo", {"text": "back"})).text == "back"
    assert connection.tools_revision == 1  # same definitions: nothing changed
    await connection.close()


async def test_a_session_that_was_stable_resets_the_failure_count() -> None:
    harness = Harness(FakeServer(refused(), refused()))
    connection = await harness.started()
    await harness.clock.run_for(3)  # two failures, then connected at t=3
    assert now(connection) is S.READY

    def die(arguments: Mapping[str, Any]) -> CallResult:
        raise McpConnectionLost("gone")

    # Dies young: the count continues (third failure, 4 s delay).
    harness.server.session.handlers["echo"] = die
    with pytest.raises(McpConnectionLost):
        await connection.call_tool("echo", {})
    await harness.clock.run_for(3.9)
    assert now(connection) is S.RECONNECTING
    await harness.clock.run_for(0.1)
    assert now(connection) is S.READY

    # Dies after a long healthy run: back to the initial delay.
    await harness.clock.run_for(31)
    harness.server.session.handlers["echo"] = die
    with pytest.raises(McpConnectionLost):
        await connection.call_tool("echo", {})
    await harness.clock.run_for(1)
    assert now(connection) is S.READY
    await connection.close()


async def test_a_server_that_dies_at_once_cannot_loop_forever() -> None:
    server = FakeServer()

    def doomed(session: Any) -> None:
        session.list_error = None
        session.handlers["echo"] = lambda arguments: (_ for _ in ()).throw(
            McpConnectionLost("crashed")
        )

    server.configure = doomed
    harness = Harness(server)
    connection = await harness.started()
    for _ in range(10):
        if now(connection) is S.READY:
            with pytest.raises(McpConnectionLost):
                await connection.call_tool("echo", {})
        await harness.clock.run_for(8)
    assert now(connection) is S.FAILED
    assert server.attempts == 4
    await connection.close()


# --- timeouts and the degraded state ------------------------------------------------


async def test_a_timeout_degrades_and_the_next_answer_recovers() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    session = harness.server.session
    cancelled: list[str] = []

    async def stuck(arguments: Mapping[str, Any]) -> CallResult:
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append("yes")
        raise AssertionError("unreachable")

    session.handlers["slow"] = stuck
    with pytest.raises(McpTimeout, match=r"tool `slow` timed out after 0\.05s") as caught:
        await connection.call_tool("slow", {})
    assert caught.value.timeout_s == 0.05
    assert cancelled == ["yes"]  # the request was cancelled, not abandoned
    assert now(connection) is S.DEGRADED

    assert (await connection.call_tool("echo", {"text": "ok"})).text == "ok"
    assert now(connection) is S.READY
    assert harness.states == [S.CONNECTING, S.READY, S.DEGRADED, S.READY]
    await connection.close()


async def test_a_protocol_error_is_a_sign_of_life() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()

    def reject(arguments: Mapping[str, Any]) -> CallResult:
        raise McpCallError("no such thing", code=-32602)

    harness.server.session.handlers["bad"] = reject
    harness.server.session.handlers["slow"] = lambda arguments: asyncio.Event().wait()
    with pytest.raises(McpTimeout):
        await connection.call_tool("slow", {})
    with pytest.raises(McpCallError) as caught:
        await connection.call_tool("bad", {})
    assert caught.value.code == -32602
    assert now(connection) is S.READY
    await connection.close()


async def test_repeated_timeouts_reopen_the_connection() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    first = harness.server.session
    first.handlers["slow"] = lambda arguments: asyncio.Event().wait()

    for _ in range(FAST.degraded_limit):
        with pytest.raises(McpTimeout):
            await connection.call_tool("slow", {})
    await settle()
    assert now(connection) is S.RECONNECTING
    assert connection.last_error == "3 requests in a row timed out"
    assert first.closed
    await harness.clock.run_for(1)
    assert now(connection) is S.READY
    await connection.close()


async def test_a_call_can_have_its_own_time_limit() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()

    async def brief(arguments: Mapping[str, Any]) -> str:
        await asyncio.sleep(0.1)
        return "made it"

    harness.server.session.handlers["brief"] = brief
    assert (await connection.call_tool("brief", {}, timeout_s=2.0)).text == "made it"
    with pytest.raises(McpTimeout):
        await connection.call_tool("brief", {})
    await connection.close()

    config = StdioServerConfig(name="srv", command="x", tool_timeout_s=2.0)
    patient = Harness(FakeServer(), config=config)
    await patient.started()
    patient.server.session.handlers["brief"] = brief
    assert (await patient.connection.call_tool("brief", {})).text == "made it"
    await patient.connection.close()


async def test_cancelling_a_call_leaves_the_connection_ready() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    harness.server.session.handlers["slow"] = lambda arguments: asyncio.Event().wait()
    call = asyncio.ensure_future(connection.call_tool("slow", {}, timeout_s=30))
    await settle()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert now(connection) is S.READY
    await connection.close()


# --- closing in every phase ---------------------------------------------------------


async def test_close_while_connecting() -> None:
    harness = Harness(FakeServer("hang"))
    connection = await harness.started()
    assert now(connection) is S.CONNECTING
    await asyncio.wait_for(connection.close(), 2.0)
    assert now(connection) is S.CLOSED
    assert harness.server.attempts == 1


async def test_close_during_backoff_and_when_failed() -> None:
    waiting = Harness(FakeServer(refused()))
    await waiting.started()
    assert now(waiting.connection) is S.RECONNECTING
    await waiting.connection.close()
    assert waiting.states[-1] is S.CLOSED
    assert waiting.clock.pending_sleepers == 0  # the backoff sleep was cancelled

    failed = Harness(FakeServer(*[refused()] * 4))
    await failed.started()
    await failed.clock.run_for(60)
    assert now(failed.connection) is S.FAILED
    await failed.connection.close()
    assert failed.states[-1] is S.CLOSED


async def test_close_finishes_even_if_the_caller_is_cancelled() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    closing = asyncio.ensure_future(connection.close())
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await settle()
    assert now(connection) is S.CLOSED
    assert harness.server.open_sessions == 0


async def test_a_crashing_session_factory_ends_the_connection_visibly() -> None:
    harness = Harness(FakeServer(RuntimeError("bug")))
    connection = await harness.started()
    assert now(connection) is S.CLOSED
    assert connection.last_error == "internal error: RuntimeError: bug"
    assert harness.transitions[-1][3] == "internal error: RuntimeError: bug"
    await connection.close()


class _TaskGroupServer(FakeServer):
    """Sessions that end the way the SDK's do: a task group cancels its host task.

    ``breakdown`` is set by the test to make the background task fail; the group
    then cancels the supervisor (which is waiting for commands) and reports the
    failure when the session's context is left.
    """

    def __init__(self, *, report: bool) -> None:
        super().__init__()
        self.report = report
        self.breakdown = asyncio.Event()

    @contextlib.asynccontextmanager
    async def _open(self, context: Any) -> AsyncIterator[Any]:
        async def transport() -> None:
            await self.breakdown.wait()
            self.breakdown.clear()
            raise ConnectionResetError("socket died")

        try:
            async with anyio.create_task_group() as group, super()._open(context) as session:
                group.start_soon(transport)
                yield session
        except* ConnectionResetError as errors:
            if self.report:
                raise McpConnectionLost("the connection broke: socket died") from errors


@pytest.mark.parametrize("report", [True, False])
async def test_a_session_that_cancels_its_own_host_task_is_reopened(report: bool) -> None:
    server = _TaskGroupServer(report=report)
    harness = Harness(server)
    connection = await harness.started()
    assert now(connection) is S.READY

    server.breakdown.set()
    await settle()

    # The supervisor was cancelled by the session, not by anyone who wanted it gone.
    assert now(connection) is S.RECONNECTING
    expected = "the connection broke: socket died" if report else "the session ended unexpectedly"
    assert connection.last_error == expected
    assert server.open_sessions == 0
    await harness.clock.run_for(1)
    assert now(connection) is S.READY
    assert (await connection.call_tool("echo", {"text": "again"})).text == "again"
    await connection.close()
    assert harness.states[-1] is S.CLOSED


async def test_cancelling_the_supervisor_from_outside_still_ends_it() -> None:
    server = _TaskGroupServer(report=True)
    harness = Harness(server)
    connection = await harness.started()
    (supervisor,) = [task for task in asyncio.all_tasks() if task.get_name() == "mcp:srv"]
    supervisor.cancel()
    await settle()
    assert supervisor.cancelled()
    assert now(connection) is S.CLOSED
    assert server.open_sessions == 0


async def test_a_failing_observer_does_not_derail_the_lifecycle() -> None:
    harness = Harness(FakeServer())

    def broken(old: S, new: S, reason: str | None) -> None:
        raise RuntimeError("observer bug")

    harness.connection.subscribe(broken)
    connection = await harness.started()
    assert now(connection) is S.READY
    await connection.close()
    assert now(connection) is S.CLOSED


# --- tool list changes --------------------------------------------------------------


async def test_a_tool_list_change_is_picked_up() -> None:
    harness = Harness(FakeServer())
    connection = await harness.started()
    session = harness.server.session
    added = RemoteTool(name="new", description="", input_schema={"type": "object"})

    session.tools.append(added)
    session.context.on_tools_changed()
    await settle()
    assert connection.tools == (ECHO, added)
    assert connection.tools_revision == 2

    connection.request_refresh()
    await settle()
    assert connection.tools_revision == 2  # unchanged list, unchanged revision

    session.list_error = McpCallError("nope")
    connection.request_refresh()
    await settle()
    assert now(connection) is S.DEGRADED
    assert connection.tools == (ECHO, added)

    session.list_error = None
    connection.request_refresh()
    await settle()
    assert now(connection) is S.READY

    session.list_error = McpConnectionLost("gone")
    connection.request_refresh()
    await settle()
    assert now(connection) is S.RECONNECTING
    await connection.close()


# --- user input ---------------------------------------------------------------------


class Typist:
    """A front end whose user takes a while to answer."""

    def __init__(self, delay_s: float = 0.0, *, fail: bool = False) -> None:
        self.delay_s = delay_s
        self.fail = fail
        self.requests: list[UserInputRequest] = []

    async def request_input(self, request: UserInputRequest) -> UserInputResponse:
        self.requests.append(request)
        await asyncio.sleep(self.delay_s)
        if self.fail:
            raise RuntimeError("the form crashed")
        return UserInputResponse(action="accept", content={"name": "Ada"})


async def _asking_tool(harness: Harness) -> None:
    session = harness.server.session

    async def ask(arguments: Mapping[str, Any]) -> str:
        on_input = session.context.on_input
        assert on_input is not None
        request = UserInputRequest("srv", "form", "Your name?", schema={"type": "object"})
        response = await on_input(request)
        return f"{response.action}:{dict(response.content)}"

    session.handlers["ask"] = ask


async def test_waiting_for_the_user_does_not_count_against_the_call() -> None:
    typist = Typist(delay_s=0.2)  # four times the call's 0.05 s limit
    harness = Harness(FakeServer(), input_handler=typist)
    connection = await harness.started()
    await _asking_tool(harness)

    result = await connection.call_tool("ask", {})

    assert result.text == "accept:{'name': 'Ada'}"
    assert typist.requests[0].message == "Your name?"
    assert now(connection) is S.READY
    await connection.close()


async def test_the_limit_applies_again_after_the_user_answered() -> None:
    harness = Harness(FakeServer(), input_handler=Typist(delay_s=0.1))
    connection = await harness.started()
    session = harness.server.session

    async def ask_then_hang(arguments: Mapping[str, Any]) -> str:
        assert session.context.on_input is not None
        await session.context.on_input(UserInputRequest("srv", "form", "?"))
        await asyncio.Event().wait()
        return "never"

    session.handlers["ask"] = ask_then_hang
    started = asyncio.get_running_loop().time()
    with pytest.raises(McpTimeout):
        await connection.call_tool("ask", {})
    elapsed = asyncio.get_running_loop().time() - started
    assert 0.1 <= elapsed < 1.0  # the answer time plus the 0.05 s limit, not 5 s
    await connection.close()


async def test_a_user_who_never_answers_cancels_the_question() -> None:
    settings = ConnectionSettings(call_timeout_s=0.05, input_timeout_s=0.05, backoff=FAST.backoff)
    harness = Harness(FakeServer(), settings=settings, input_handler=Typist(delay_s=30))
    connection = await harness.started()
    await _asking_tool(harness)
    assert (await connection.call_tool("ask", {})).text == "cancel:{}"
    await connection.close()


async def test_a_broken_form_cancels_the_question() -> None:
    harness = Harness(FakeServer(), input_handler=Typist(fail=True))
    connection = await harness.started()
    await _asking_tool(harness)
    assert (await connection.call_tool("ask", {})).text == "cancel:{}"
    await connection.close()


async def test_without_a_front_end_the_capability_is_not_offered() -> None:
    harness = Harness(FakeServer())
    await harness.started()
    assert harness.server.session.context.on_input is None
    await harness.connection.close()


async def test_a_request_that_starts_during_a_user_wait_keeps_its_full_limit() -> None:
    # Regression: leaving the wait used to take the unused allowance back from
    # every deadline, including requests that had never been given it.
    settings = ConnectionSettings(call_timeout_s=5.0, input_timeout_s=300.0, backoff=FAST.backoff)
    harness = Harness(FakeServer(), settings=settings, input_handler=Typist(delay_s=0.3))
    connection = await harness.started()
    await _asking_tool(harness)

    async def one_second(arguments: Mapping[str, Any]) -> str:
        await asyncio.sleep(1.0)
        return "finished"

    harness.server.session.handlers["work"] = one_second

    asking = asyncio.ensure_future(connection.call_tool("ask", {}))
    await asyncio.sleep(0.1)  # the form is open now
    working = asyncio.ensure_future(connection.call_tool("work", {}))

    assert (await asking).text == "accept:{'name': 'Ada'}"
    assert (await working).text == "finished"  # outlived the form by 0.8 s
    assert now(connection) is S.READY
    assert S.DEGRADED not in harness.states
    await connection.close()


async def test_requests_in_flight_get_exactly_the_wait_added() -> None:
    # A request that was running before the form opened is paused for the form's
    # duration and no longer: its own limit still applies afterwards.
    settings = ConnectionSettings(call_timeout_s=0.4, input_timeout_s=300.0, backoff=FAST.backoff)
    harness = Harness(FakeServer(), settings=settings, input_handler=Typist(delay_s=0.5))
    connection = await harness.started()
    await _asking_tool(harness)
    session = harness.server.session

    async def lasting(arguments: Mapping[str, Any]) -> str:
        await asyncio.sleep(float(arguments["seconds"]))
        return "finished"

    session.handlers["work"] = lasting
    loop = asyncio.get_running_loop()
    started = loop.time()
    survivor = asyncio.ensure_future(connection.call_tool("work", {"seconds": 0.7}))
    stuck = asyncio.ensure_future(connection.call_tool("work", {"seconds": 30}))
    await asyncio.sleep(0.05)
    await connection.call_tool("ask", {})  # 0.5 s of user time, not counted

    assert (await survivor).text == "finished"  # 0.7 s of work under a 0.4 s limit
    with pytest.raises(McpTimeout):
        await stuck
    elapsed = loop.time() - started
    assert 0.8 <= elapsed < 3.0  # limit + wait, nowhere near the 300 s allowance
    await connection.close()


async def test_a_refused_authorization_is_not_retried() -> None:
    server = FakeServer(McpAuthorizationError("MCP server `srv` was not authorized: denied"))
    harness = Harness(server)
    connection = await harness.started()

    assert now(connection) is S.FAILED
    assert harness.states == [S.CONNECTING, S.RECONNECTING, S.FAILED]
    assert connection.last_error == "MCP server `srv` was not authorized: denied"
    await harness.clock.run_for(3600)
    assert server.attempts == 1  # the user is not sent back to the browser

    connection.restart()  # asking again is the user's decision
    await settle()
    assert now(connection) is S.READY
    await connection.close()
