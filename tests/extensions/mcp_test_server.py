"""A tiny MCP server for the tests, built on the official SDK's server API.

Run as a script: ``python mcp_test_server.py stdio`` or
``python mcp_test_server.py http <port>``. The tests also build the server
in-process with :func:`build_server` to serve it over Streamable HTTP.
"""

import os
import subprocess
import sys
from typing import Annotated

import anyio
from mcp.server.mcpserver import Context, Elicit, Image, MCPServer, Resolve
from mcp.types import ResourceLink, ToolAnnotations
from pydantic import BaseModel

# The smallest valid PNG (1x1, transparent).
PNG_BYTES = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360000002000001e221bc330000000049454e44ae426082"
)


class Sum(BaseModel):
    """Structured output of ``add``."""

    total: int
    parts: list[int]


class Name(BaseModel):
    """What ``greet_user`` asks the user for."""

    name: str


def ask_name() -> Elicit[Name]:
    """Resolver: ask the user for their name."""
    return Elicit("What is your name?", Name)


def build_server() -> MCPServer:
    """Build the test server with one tool, resource or prompt per feature under test."""
    server = MCPServer(
        "atrox-test", version="1.0.0", instructions="Test server.", log_level="ERROR"
    )

    @server.tool(annotations=ToolAnnotations(read_only_hint=True, title="Echo"))
    def echo(text: str) -> str:
        """Return the text unchanged."""
        return text

    @server.tool()
    def add(a: int, b: int) -> Sum:
        """Add two integers."""
        return Sum(total=a + b, parts=[a, b])

    @server.tool()
    def picture() -> Image:
        """Return a tiny image."""
        return Image(data=PNG_BYTES, format="png")

    @server.tool()
    def link() -> ResourceLink:
        """Return a link to a resource."""
        return ResourceLink(uri="test://greeting", name="greeting", mime_type="text/plain")

    @server.tool()
    def fail() -> str:
        """Always fail."""
        raise ValueError("deliberate failure")

    @server.tool()
    async def slow(seconds: float) -> str:
        """Sleep, then answer."""
        await anyio.sleep(seconds)
        return "done"

    @server.tool()
    def pid() -> int:
        """Return the server's process id."""
        return os.getpid()

    @server.tool()
    def env(name: str) -> str:
        """Return an environment variable of the server process."""
        return os.environ.get(name, "")

    @server.tool()
    def spawn() -> int:
        """Start a long-lived child process and return its process id."""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
        return child.pid

    @server.tool()
    def crash() -> str:
        """Kill the server process without answering."""
        os._exit(3)

    @server.tool()
    def greet_user(who: Annotated[Name, Resolve(ask_name)]) -> str:
        """Greet the user by the name they type in."""
        return f"Hello, {who.name}!"

    @server.tool()
    def request_headers(ctx: Context) -> dict[str, str]:
        """Return the HTTP headers of this request (empty over stdio)."""
        return dict(ctx.headers or {})

    @server.resource("test://greeting", mime_type="text/plain")
    def greeting() -> str:
        """A static text resource."""
        return "hello from a resource"

    @server.prompt()
    def review(topic: str) -> str:
        """Ask for a review of a topic."""
        return f"Please review {topic}."

    return server


def main(argv: list[str]) -> None:
    """Serve over the transport named on the command line."""
    server = build_server()
    if argv[1:2] == ["http"]:
        server.run("streamable-http", host="127.0.0.1", port=int(argv[2]))
    else:
        server.run("stdio")


if __name__ == "__main__":
    main(sys.argv)
