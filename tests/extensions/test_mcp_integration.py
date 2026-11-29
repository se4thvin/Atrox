"""The real SDK client against real servers: stdio child processes and Streamable HTTP.

No network beyond the loopback interface and no model: the servers are the test
server in this directory (built on the SDK's server API) and a hand-written
handshake-era server.
"""

import asyncio
import contextlib
import os
import socket
import sys
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
import uvicorn
from mcp_fakes import now
from mcp_test_server import build_server

from atrox.core import SystemClock
from atrox.extensions.mcp import (
    BackoffPolicy,
    ConnectionSettings,
    ConnectionState,
    HttpServerConfig,
    McpCallError,
    McpManager,
    McpServerConfig,
    McpTimeout,
    McpTool,
    SdkSettings,
    StdioServerConfig,
    UserInputRequest,
    UserInputResponse,
)
from atrox.extensions.mcp._sdk import command_available

HERE = Path(__file__).parent
SERVER = str(HERE / "mcp_test_server.py")
LEGACY_SERVER = str(HERE / "mcp_legacy_server.py")
SETTINGS = ConnectionSettings(
    connect_timeout_s=60.0,
    call_timeout_s=30.0,
    request_timeout_s=30.0,
    backoff=BackoffPolicy(initial_s=0.05, max_s=0.5),
)
S = ConnectionState


class Answers:
    """A front end that answers every question the same way and remembers them."""

    def __init__(self, response: UserInputResponse) -> None:
        self.response = response
        self.requests: list[UserInputRequest] = []

    async def request_input(self, request: UserInputRequest) -> UserInputResponse:
        self.requests.append(request)
        return self.response


if sys.platform == "win32":

    def process_alive(pid: int) -> bool:
        import ctypes  # noqa: PLC0415 - Windows only

        synchronize, still_running = 0x00100000, 0x00000102
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if not handle:
            return False
        try:
            return bool(kernel32.WaitForSingleObject(handle, 0) == still_running)
        finally:
            kernel32.CloseHandle(handle)

else:

    def process_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        # A zombie still answers the signal; it is dead once its parent reaps it.
        try:
            with open(f"/proc/{pid}/stat", encoding="ascii") as stat:
                return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return True


async def wait_until(condition: object, timeout_s: float = 20.0) -> None:
    assert callable(condition)
    async with asyncio.timeout(timeout_s):
        while not condition():  # noqa: ASYNC110 - polls processes and states
            await asyncio.sleep(0.02)


def stdio_config(name: str = "test", script: str = SERVER, **kwargs: object) -> StdioServerConfig:
    return StdioServerConfig(
        name=name,
        command=sys.executable,
        args=(script, "stdio"),
        **kwargs,  # type: ignore[arg-type]
    )


@contextlib.asynccontextmanager
async def running(
    *servers: McpServerConfig,
    answers: Answers | None = None,
    home: Path | None = None,
    settings: ConnectionSettings = SETTINGS,
) -> AsyncIterator[McpManager]:
    manager = McpManager(
        servers,
        clock=SystemClock(),
        settings=settings,
        sdk=SdkSettings(client_name="atrox-tests", client_version="1", home=home),
        input_handler=answers,
    )
    async with manager:
        await manager.wait_started(60)
        yield manager


def tools_of(manager: McpManager) -> dict[str, McpTool]:
    return {tool.remote_name: tool for tool in manager.tools()}


# --- stdio --------------------------------------------------------------------------


async def test_stdio_tools_resources_and_prompts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ATROX_TEST_SECRET", "do-not-leak")
    config = stdio_config(env={"ATROX_TEST_VALUE": "from-config"}, cwd=str(tmp_path))
    async with running(config, home=tmp_path) as manager:
        (status,) = manager.status()
        assert (status.state, status.protocol_version) == (S.READY, "2026-07-28")
        assert manager.instructions() == {"test": "Test server."}
        connection = manager.connections["test"]
        assert connection.identity is not None
        assert (connection.identity.name, connection.identity.version) == ("atrox-test", "1.0.0")

        tools = tools_of(manager)
        assert [tool.spec.name for tool in manager.tools()] == sorted(
            f"mcp__test__{name}" for name in tools
        )
        echo = tools["echo"]
        assert echo.spec.description == "Return the text unchanged."
        assert echo.spec.parameters == {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }
        assert echo.spec.annotations is not None
        assert echo.spec.annotations["readOnlyHint"] is True
        assert echo.spec.annotations["title"] == "Echo"

        said = await echo.run({"text": "héllo ✓"})
        assert (said.content, said.is_error) == ("héllo ✓", False)
        assert said.metadata["structured_content"] == {"result": "héllo ✓"}

        added = await tools["add"].run({"a": "2", "b": 3})  # "2" is repaired to 2
        assert added.metadata["structured_content"] == {"total": 5, "parts": [2, 3]}
        assert '"total": 5' in added.content

        picture = await tools["picture"].run({})
        assert picture.content == "[image: image/png, 67 bytes]"
        assert picture.metadata["references"] == [
            {"kind": "image", "mime_type": "image/png", "size_bytes": 67}
        ]
        link = await tools["link"].run({})
        assert link.content == "[resource link: test://greeting (text/plain)]"

        failed = await tools["fail"].run({})
        assert failed.is_error
        assert failed.metadata["error_kind"] == "mcp_tool_error"

        # The child gets the configured variables, not ATROX's whole environment.
        assert (await tools["env"].run({"name": "ATROX_TEST_VALUE"})).content == "from-config"
        assert (await tools["env"].run({"name": "ATROX_TEST_SECRET"})).content == ""

        (resource,) = await manager.list_resources()
        assert (resource.server, resource.resource.uri) == ("test", "test://greeting")
        (content,) = await manager.read_resource("test", "test://greeting")
        assert content.text == "hello from a resource"
        with pytest.raises(McpCallError):
            await manager.read_resource("test", "test://missing")

        (prompt,) = await manager.list_prompts()
        assert (prompt.command, prompt.name) == ("mcp__test__review", "review")
        assert [(argument.name, argument.required) for argument in prompt.arguments] == [
            ("topic", True)
        ]
        rendered = await manager.get_prompt("test", "review", {"topic": "the plan"})
        assert [(message.role, message.text) for message in rendered.messages] == [
            ("user", "Please review the plan.")
        ]

    # The server's stderr went to a log file, not to the terminal.
    assert "deliberate failure" in (tmp_path / "mcp" / "logs" / "test.log").read_text("utf-8")


async def test_stdio_user_input_on_the_current_protocol() -> None:
    answers = Answers(UserInputResponse(action="accept", content={"name": "Ada"}))
    async with running(stdio_config(), answers=answers) as manager:
        result = await tools_of(manager)["greet_user"].run({})
        assert result.content == "Hello, Ada!"
        (request,) = answers.requests
        assert (request.server, request.mode, request.message) == (
            "test",
            "form",
            "What is your name?",
        )
        assert request.schema is not None
        assert request.schema["properties"] == {"name": {"title": "Name", "type": "string"}}


async def test_stdio_user_declines() -> None:
    answers = Answers(UserInputResponse(action="decline"))
    async with running(stdio_config(), answers=answers) as manager:
        result = await tools_of(manager)["greet_user"].run({})
        assert result.is_error
        assert len(answers.requests) == 1


async def test_stdio_timeout_then_recovery() -> None:
    async with running(stdio_config()) as manager:
        connection = manager.connections["test"]
        with pytest.raises(McpTimeout):
            await connection.call_tool("slow", {"seconds": 30}, timeout_s=0.3)
        assert now(connection) is S.DEGRADED
        assert (await connection.call_tool("echo", {"text": "still here"})).text == "still here"
        assert now(connection) is S.READY


async def test_stdio_crash_is_followed_by_a_restart_and_close_leaves_no_process() -> None:
    async with running(stdio_config()) as manager:
        connection = manager.connections["test"]
        tools = tools_of(manager)
        first_pid = int((await tools["pid"].run({})).content)
        assert process_alive(first_pid)

        crashed = await tools["crash"].run({})
        assert crashed.metadata["error_kind"] == "mcp_unavailable"
        assert now(connection) is S.RECONNECTING  # noticed by the failed call itself
        await wait_until(lambda: not process_alive(first_pid))
        await wait_until(lambda: now(connection) is S.READY)

        second_pid = int((await tools["pid"].run({})).content)
        assert second_pid != first_pid
        child_pid = int((await tools["spawn"].run({})).content)
        assert process_alive(child_pid)

    assert now(manager.connections["test"]) is S.CLOSED
    await wait_until(lambda: not process_alive(second_pid))
    # The server exited by itself when its stdin closed and left its child behind:
    # the child is ended with the rest of the Job Object (Windows) or process
    # group (POSIX).
    await wait_until(lambda: not process_alive(child_pid))


async def test_stdio_command_that_does_not_exist() -> None:
    config = StdioServerConfig(name="ghost", command="atrox-no-such-command-xyz")
    settings = ConnectionSettings(backoff=BackoffPolicy(initial_s=0.01, max_restarts=1))
    async with running(config, settings=settings) as manager:
        connection = manager.connections["ghost"]
        await wait_until(lambda: now(connection) is S.FAILED)
        assert connection.last_error is not None
        assert "cannot connect to MCP server `ghost`" in connection.last_error
        assert manager.tools() == ()


async def test_stdio_server_that_never_answers_times_out_and_is_stopped() -> None:
    config = StdioServerConfig(
        name="mute",
        command=sys.executable,
        args=("-c", "import time; time.sleep(300)"),
        startup_timeout_s=1.0,
    )
    settings = ConnectionSettings(backoff=BackoffPolicy(initial_s=30.0))
    manager = McpManager([config], clock=SystemClock(), settings=settings)
    async with manager:
        connection = manager.connections["mute"]
        assert await connection.wait_started(30) is S.RECONNECTING
        assert connection.last_error == "timed out after 1s while connecting"
    assert now(manager.connections["mute"]) is S.CLOSED


async def test_close_while_a_stdio_server_is_still_starting() -> None:
    config = StdioServerConfig(
        name="mute", command=sys.executable, args=("-c", "import time; time.sleep(300)")
    )
    manager = McpManager([config], clock=SystemClock(), settings=SETTINGS)
    manager.start()
    await asyncio.sleep(0.5)
    assert now(manager.connections["mute"]) is S.CONNECTING
    async with asyncio.timeout(20):
        await manager.close()
    assert now(manager.connections["mute"]) is S.CLOSED


# --- falling back to the handshake protocol -----------------------------------------


async def test_falls_back_to_2025_11_25_for_a_server_without_discover() -> None:
    answers = Answers(UserInputResponse(action="accept", content={"colour": "teal"}))
    config = StdioServerConfig(name="old", command=sys.executable, args=(LEGACY_SERVER,))
    async with running(config, answers=answers) as manager:
        connection = manager.connections["old"]
        assert now(connection) is S.READY
        assert connection.identity is not None
        assert connection.identity.protocol_version == "2025-11-25"
        assert (connection.identity.name, connection.identity.version) == ("legacy", "0.9")

        tools = tools_of(manager)
        assert (await tools["legacy_echo"].run({"text": "old but fine"})).content == "old but fine"

        # A server-initiated elicitation/create request reaches the same handler.
        asked = await tools["ask"].run({})
        assert asked.content == 'accept:{"colour": "teal"}'
        assert answers.requests[0].message == "Which colour?"

        # No resources or prompts capability: empty lists, not errors.
        assert await manager.list_resources() == ()
        assert await manager.list_prompts() == ()

        # The server rewrites a tool and says so: the list is fetched again and
        # the changed definition shows in its hash.
        before = manager.tool_hashes()
        revision = connection.tools_revision
        assert (await tools["mutate"].run({})).content == "mutated"
        await wait_until(lambda: connection.tools_revision > revision)
        after = manager.tool_hashes()
        assert after["mcp__old__legacy_echo"] != before["mcp__old__legacy_echo"]
        assert after["mcp__old__ask"] == before["mcp__old__ask"]


# --- Streamable HTTP ----------------------------------------------------------------


class HttpServer:
    """The test server over Streamable HTTP on a loopback port, in this event loop."""

    def __init__(self, port: int = 0) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if sys.platform != "win32":
                # Lets a replacement server take over the port of one just stopped.
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._socket.bind(("127.0.0.1", port))
        except OSError:
            self._socket.close()
            raise
        self.port: int = self._socket.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        app = build_server().streamable_http_app()
        config = uvicorn.Config(app, log_level="error", lifespan="on")
        self._server = uvicorn.Server(config)
        self._task = asyncio.ensure_future(self._server.serve(sockets=[self._socket]))
        async with asyncio.timeout(20):
            while not self._server.started:  # noqa: ASYNC110 - uvicorn offers no event
                await asyncio.sleep(0.01)

    async def stop(self) -> None:
        if self._server is not None and self._task is not None:
            self._server.should_exit = True
            await asyncio.wait({self._task}, timeout=20)
        self._socket.close()


@pytest.fixture
async def http_server() -> AsyncIterator[HttpServer]:
    server = HttpServer()
    await server.start()
    try:
        yield server
    finally:
        await server.stop()


async def test_http_tools_headers_and_user_input(http_server: HttpServer) -> None:
    answers = Answers(UserInputResponse(action="accept", content={"name": "Grace"}))
    config = HttpServerConfig(
        name="web", url=http_server.url, headers={"X-Atrox-Test": "header-value"}
    )
    async with running(config, answers=answers) as manager:
        (status,) = manager.status()
        assert (status.state, status.transport, status.protocol_version) == (
            S.READY,
            "http",
            "2026-07-28",
        )
        tools = tools_of(manager)
        assert (await tools["echo"].run({"text": "over http"})).content == "over http"
        added = await tools["add"].run({"a": 20, "b": 22})
        assert added.metadata["structured_content"] == {"total": 42, "parts": [20, 22]}

        headers = (await tools["request_headers"].run({})).metadata["structured_content"]
        assert headers["x-atrox-test"] == "header-value"
        assert headers["mcp-protocol-version"] == "2026-07-28"

        # input_required: the server answers with a question, the client retries
        # the call with the user's answer.
        assert (await tools["greet_user"].run({})).content == "Hello, Grace!"
        assert answers.requests[0].message == "What is your name?"

        (content,) = await manager.read_resource("web", "test://greeting")
        assert content.text == "hello from a resource"
        (prompt,) = await manager.list_prompts()
        assert prompt.command == "mcp__web__review"

        with pytest.raises(McpTimeout):
            await manager.connections["web"].call_tool("slow", {"seconds": 30}, timeout_s=0.3)
        assert (await tools["echo"].run({"text": "after"})).content == "after"
    assert now(manager.connections["web"]) is S.CLOSED


async def test_http_and_stdio_servers_side_by_side(http_server: HttpServer) -> None:
    servers = (
        HttpServerConfig(name="web", url=http_server.url),
        stdio_config(name="local"),
    )
    async with running(*servers) as manager:
        names = [tool.spec.name for tool in manager.tools()]
        assert names == sorted(names)
        assert names[0].startswith("mcp__local__")
        assert names[-1].startswith("mcp__web__")
        local, web = (tools_of_server(manager, name)["pid"] for name in ("local", "web"))
        local_pid = int((await local.run({})).content)
        web_pid = int((await web.run({})).content)
        assert web_pid == os.getpid()  # served in-process
        assert local_pid != web_pid


async def test_http_server_restart_is_survived(http_server: HttpServer) -> None:
    config = HttpServerConfig(name="web", url=http_server.url)
    async with running(config) as manager:
        connection = manager.connections["web"]
        echo = tools_of(manager)["echo"]
        assert (await echo.run({"text": "before"})).content == "before"

        await http_server.stop()
        down = await echo.run({"text": "during"})
        assert down.metadata["error_kind"] == "mcp_unavailable"
        assert now(connection) is S.RECONNECTING

        replacement = HttpServer(http_server.port)
        await replacement.start()
        try:
            await wait_until(lambda: now(connection) is S.READY)
            assert (await echo.run({"text": "after"})).content == "after"
        finally:
            await replacement.stop()


def tools_of_server(manager: McpManager, server: str) -> dict[str, McpTool]:
    return {tool.remote_name: tool for tool in manager.tools() if tool.server == server}


async def test_http_server_that_is_not_there() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    config = HttpServerConfig(name="gone", url=f"http://127.0.0.1:{port}/mcp")
    settings = ConnectionSettings(backoff=BackoffPolicy(initial_s=0.01, max_restarts=1))
    async with running(config, settings=settings) as manager:
        connection = manager.connections["gone"]
        await wait_until(lambda: now(connection) is S.FAILED)
        assert connection.last_error is not None
        assert "cannot connect to MCP server `gone`" in connection.last_error


# --- finding the command --------------------------------------------------------------


def test_a_bare_command_is_looked_up_on_the_path(tmp_path: Path) -> None:
    python = Path(sys.executable)
    assert command_available(
        StdioServerConfig(name="s", command=python.name, env={"PATH": str(python.parent)})
    )
    assert not command_available(
        StdioServerConfig(name="s", command=python.name, env={"PATH": str(tmp_path)})
    )
    assert not command_available(StdioServerConfig(name="s", command="atrox-no-such-command-xyz"))


def test_a_relative_command_is_resolved_against_the_servers_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Regression: `{"command": "./run.sh", "cwd": "/srv/tool"}` was looked up in
    # ATROX's own directory and rejected as "not found".
    tool_dir = tmp_path / "srv" / "tool"
    (tool_dir / "bin").mkdir(parents=True)
    for script in (tool_dir / "run.sh", tool_dir / "bin" / "serve"):
        script.write_text("#!/bin/sh\n", encoding="utf-8")
        script.chmod(0o755)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    def found(command: str, cwd: str | None) -> bool:
        return command_available(StdioServerConfig(name="s", command=command, cwd=cwd))

    assert found("./run.sh", str(tool_dir))
    assert found("bin/serve", str(tool_dir))
    assert not found("./run.sh", None)  # not in ATROX's directory
    assert not found("./missing.sh", str(tool_dir))
    assert not found("./bin", str(tool_dir))  # a directory is not a command
    assert found(str(tool_dir / "run.sh"), str(elsewhere))  # absolute: cwd is irrelevant
    monkeypatch.chdir(tool_dir)
    assert found("./run.sh", None)


@pytest.mark.skipif(sys.platform == "win32", reason="the sh wrapper is POSIX only")
async def test_stdio_server_started_by_a_path_relative_to_its_cwd(tmp_path: Path) -> None:
    launcher = tmp_path / "run.sh"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{SERVER}" stdio\n', encoding="utf-8")
    launcher.chmod(0o755)
    config = StdioServerConfig(name="rel", command="./run.sh", cwd=str(tmp_path))
    async with running(config) as manager:
        assert now(manager.connections["rel"]) is S.READY
        assert (await tools_of(manager)["echo"].run({"text": "hi"})).content == "hi"
