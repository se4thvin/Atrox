"""The standard extensions of a session: memory, skills, snapshots, hooks and MCP servers.

:func:`standard_extensions` is what :func:`~atrox.app.session.build_session` uses
when it is given no extensions of its own, so every front end gets the same
session. The order is the order of the tools in the prompt prefix after the
built-in ones: the memory tools, ``skill``, then ``tool_search``, ``call_tool`` and
the loaded MCP tools. MCP comes last because its catalogue must know every other
tool name, and because it is the one that waits (for the servers to connect).
"""

from atrox.app.hooksctl import hooks_extension
from atrox.app.mcpctl import mcp_extension
from atrox.app.memoryctl import memory_extension
from atrox.app.parts import Extension
from atrox.app.safetyctl import snapshots_extension
from atrox.app.skillsctl import skills_extension

__all__ = ["standard_extensions"]


def standard_extensions() -> tuple[Extension, ...]:
    """Return the extensions every session has unless it is built with its own."""
    return (
        memory_extension,
        skills_extension,
        snapshots_extension,
        hooks_extension,
        mcp_extension,
    )
