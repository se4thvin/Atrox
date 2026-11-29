"""A resumed session's tools, as its stored prompt prefix froze them.

The tool list is part of the frozen prefix (``docs/ARCHITECTURE.md`` 6.2): chat
templates render tool definitions at the very start of the prompt, so a resumed
session that sends other definitions makes the server re-read everything. What
a session's tools are depends on things that can differ at the next start: which
MCP servers connected within ``mcp.startup_wait_s``, what their catalogue looks
like (the ``tool_search`` description lists it), whether memory or skills are on.

The session file keeps the prefix (``SessionHeader.prefix``: the system text and
every tool spec, in order), so a resume rebuilds the registry from it with
:func:`frozen_registry`:

* every stored tool comes back, in the stored order, with the stored spec. The
  implementation is the current one; only its definition text is the stored one.
  Should the *parameters* of a tool differ (an upgrade of ATROX changed a
  built-in tool), the current spec is kept, because the stored one could describe
  arguments the tool no longer takes: the engine then reports
  ``session.tools_changed`` as before;
* a stored tool that is not there now (its MCP server is slow, failed or gone)
  is a stand-in that says so when called; once the server is up its tools are
  reachable through ``call_tool``, which looks at the live catalogue;
* tools that are new in this run (a server that was slow last time, memory turned
  on) are left out of the prefix: MCP tools stay reachable through
  ``tool_search``/``call_tool``.
"""

from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Final

from atrox.core import ToolResult, ToolSpec
from atrox.engine import CallRouter, RoutedCall
from atrox.sandbox import WORKSPACE_ROOT
from atrox.tools import Tool, ToolContext, ToolRegistry

__all__ = ["frozen_registry"]


class _StoredSpec:
    """A tool presented with the definition the session was started with."""

    def __init__(self, inner: Tool, spec: ToolSpec) -> None:
        self._inner: Final[Tool] = inner
        self._spec: Final[ToolSpec] = spec

    @property
    def spec(self) -> ToolSpec:
        """The stored definition."""
        return self._spec

    @property
    def read_only(self) -> bool:
        """As the current tool says."""
        return self._inner.read_only

    @property
    def is_outward_facing(self) -> bool:
        """As the current tool says."""
        return self._inner.is_outward_facing

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """As the current tool says."""
        return self._inner.touches_paths(args, workspace_root)

    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Run the current tool."""
        return await self._inner.run(args, ctx)


class _StoredRouter(_StoredSpec):
    """A router (``call_tool``) presented with its stored definition."""

    def __init__(self, inner: Tool, router: CallRouter, spec: ToolSpec) -> None:
        super().__init__(inner, spec)
        self._router: Final[CallRouter] = router

    def route(self, arguments: Mapping[str, Any]) -> RoutedCall:
        """Route through the live catalogue."""
        return self._router.route(arguments)

    def hint(self, name: str) -> str | None:
        """As the current router says."""
        return self._router.hint(name)


class _Missing:
    """A stored tool that is not available in this run."""

    read_only: Final[bool] = True
    is_outward_facing: Final[bool] = False

    def __init__(self, spec: ToolSpec) -> None:
        self._spec: Final[ToolSpec] = spec

    @property
    def spec(self) -> ToolSpec:
        """The stored definition."""
        return self._spec

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Nothing: the call does not run."""
        del args, workspace_root
        return []

    async def run(self, args: Mapping[str, Any], ctx: ToolContext) -> ToolResult:
        """Say that the tool is not available."""
        del args, ctx
        name = self._spec.name
        return ToolResult.error(
            f"`{name}` is not available right now: the extension that offers it has not "
            "connected in this run. If it is an MCP tool, call_tool reaches it once its "
            "server is up (tool_search shows what is available); otherwise continue "
            "without it."
        )


def _present(tool: Tool, spec: ToolSpec) -> Tool:
    if tool.spec == spec:
        return tool
    if tool.spec.parameters != spec.parameters:
        return tool  # cannot freeze: see the module docstring
    if isinstance(tool, CallRouter):
        return _StoredRouter(tool, tool, spec)
    return _StoredSpec(tool, spec)


def frozen_registry(current: ToolRegistry, stored: Sequence[ToolSpec]) -> ToolRegistry:
    """Return the registry of a resumed session: ``stored`` specs over ``current`` tools.

    See the module docstring for the rules.
    """
    tools: list[Tool] = []
    for spec in stored:
        if spec.name in current.names:
            tools.append(_present(current.get(spec.name), spec))
        else:
            tools.append(_Missing(spec))
    return ToolRegistry(tools)
