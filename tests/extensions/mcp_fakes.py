"""Scripted MCP sessions for the tests that need no real server."""

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from atrox.extensions.mcp import (
    CallResult,
    ConnectionState,
    McpConnection,
    McpConnectionLost,
    McpServerConfig,
    McpSession,
    McpUnavailable,
    PromptResult,
    RemotePrompt,
    RemoteResource,
    RemoteTool,
    ResourceContent,
    ServerIdentity,
    SessionContext,
)

ECHO = RemoteTool(
    name="echo",
    description="Return the text.",
    input_schema={"type": "object", "properties": {"text": {"type": "string"}}},
)

ToolHandler = Callable[[Mapping[str, Any]], Any]


@dataclass
class FakeSession:
    """An ``McpSession`` whose tools are Python callables (sync or async)."""

    context: SessionContext
    tools: list[RemoteTool] = field(default_factory=lambda: [ECHO])
    handlers: dict[str, ToolHandler] = field(default_factory=dict)
    protocol_version: str = "2026-07-28"
    list_error: Exception | None = None
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    closed: bool = False

    @property
    def identity(self) -> ServerIdentity:
        return ServerIdentity(self.protocol_version, name="fake", version="1", instructions="hi")

    async def list_tools(self) -> tuple[RemoteTool, ...]:
        if self.list_error is not None:
            raise self.list_error
        return tuple(self.tools)

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> CallResult:
        if self.closed:
            raise McpConnectionLost("the fake connection is closed")
        self.calls.append((name, dict(arguments)))
        handler = self.handlers.get(name)
        if handler is None:
            return CallResult(text=str(arguments.get("text", "")))
        result = handler(arguments)
        if asyncio.iscoroutine(result):
            result = await result
        return result if isinstance(result, CallResult) else CallResult(text=str(result))

    async def list_resources(self) -> tuple[RemoteResource, ...]:
        return (RemoteResource(uri="fake://b", name="b"), RemoteResource(uri="fake://a", name="a"))

    async def read_resource(self, uri: str) -> tuple[ResourceContent, ...]:
        return (ResourceContent(uri=uri, text=f"content of {uri}"),)

    async def list_prompts(self) -> tuple[RemotePrompt, ...]:
        return (RemotePrompt(name="zeta"), RemotePrompt(name="alpha", description="first"))

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> PromptResult:
        return PromptResult(messages=(), description=f"{name}:{dict(arguments)}")


class FakeServer:
    """A session factory whose connection attempts follow a script.

    ``script`` holds one entry per attempt: an exception to raise, ``"hang"`` to
    never finish connecting, or ``None`` to connect. Attempts past the end of the
    script connect.
    """

    def __init__(self, *script: Exception | str | None) -> None:
        self.script: list[Exception | str | None] = list(script)
        self.attempts = 0
        self.sessions: list[FakeSession] = []
        self.open_sessions = 0
        self.configure: Callable[[FakeSession], None] | None = None

    @property
    def session(self) -> FakeSession:
        """The most recently opened session."""
        return self.sessions[-1]

    def __call__(
        self, config: McpServerConfig, context: SessionContext
    ) -> AbstractAsyncContextManager[McpSession]:
        return self._open(context)

    @asynccontextmanager
    async def _open(self, context: SessionContext) -> AsyncIterator[McpSession]:
        step = self.script[self.attempts] if self.attempts < len(self.script) else None
        self.attempts += 1
        if step == "hang":
            await asyncio.Event().wait()
        if isinstance(step, Exception):
            raise step
        session = FakeSession(context)
        if self.configure is not None:
            self.configure(session)
        self.sessions.append(session)
        self.open_sessions += 1
        try:
            yield session
        finally:
            session.closed = True
            self.open_sessions -= 1


def refused(text: str = "connection refused") -> McpUnavailable:
    return McpUnavailable(text)


def now(connection: McpConnection) -> ConnectionState:
    """Return the connection's state.

    A function call, so that mypy does not carry the narrowing from one
    ``assert now(c) is X`` over to the next and call it unreachable.
    """
    return connection.state


async def settle(passes: int = 20) -> None:
    """Let ready tasks run (no real time passes)."""
    for _ in range(passes):
        await asyncio.sleep(0)
