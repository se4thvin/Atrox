"""``ToolRegistry``: the session's tools in a fixed order.

Tool definitions are part of the frozen prompt prefix (``docs/ARCHITECTURE.md``
section 6): if their order or their text changed between two requests, a local
server would have to re-read the whole context. So a registry is immutable, keeps
the order it was built with, and serialises its specs the same way every time.
Tools loaded later (MCP, plugins) are *appended* with :meth:`ToolRegistry.extended`,
which returns a new registry and leaves the existing prefix as it was.
"""

import re
from collections.abc import Iterable, Iterator
from typing import Final

from atrox.core.errors import ToolError
from atrox.core.messages import ToolSpec
from atrox.core.serialization import canonical_json
from atrox.providers.tokens import estimate_request_tokens
from atrox.tools.base import Tool
from atrox.tools.bash import BashTool
from atrox.tools.edit import EditTool
from atrox.tools.glob import GlobTool
from atrox.tools.grep import GrepTool
from atrox.tools.read import ReadTool
from atrox.tools.todo import TodoTool
from atrox.tools.write import WriteTool

__all__ = ["BUILTIN_TOOL_NAMES", "ToolRegistry", "builtin_tools", "default_registry"]

BUILTIN_TOOL_NAMES: Final[tuple[str, ...]] = (
    "bash",
    "read",
    "edit",
    "write",
    "grep",
    "glob",
    "todo",
)
"""The built-in tools in the order they are advertised. Do not reorder."""

_TOOL_NAME: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_-]{1,64}")


def builtin_tools() -> tuple[Tool, ...]:
    """Return new instances of the built-in tools, in ``BUILTIN_TOOL_NAMES`` order."""
    return (
        BashTool(),
        ReadTool(),
        EditTool(),
        WriteTool(),
        GrepTool(),
        GlobTool(),
        TodoTool(),
    )


class ToolRegistry:
    """An immutable, ordered set of tools, looked up by name."""

    def __init__(self, tools: Iterable[Tool]) -> None:
        """Create a registry holding ``tools`` in the order given.

        Raises:
            ToolError: If two tools share a name, or a spec is not usable (bad name,
                parameters that are not an ``object`` schema).
        """
        ordered = tuple(tools)
        by_name: dict[str, Tool] = {}
        for tool in ordered:
            spec = tool.spec
            if not _TOOL_NAME.fullmatch(spec.name):
                raise ToolError(
                    f"invalid tool name {spec.name!r}: use 1-64 letters, digits, _ or -"
                )
            if spec.name in by_name:
                raise ToolError(f"duplicate tool name: {spec.name}")
            if spec.parameters.get("type") != "object":
                raise ToolError(f"tool {spec.name}: parameters must be an object schema")
            by_name[spec.name] = tool
        self._tools: Final[tuple[Tool, ...]] = ordered
        self._by_name: Final[dict[str, Tool]] = by_name

    @property
    def names(self) -> tuple[str, ...]:
        """The tool names, in registry order."""
        return tuple(tool.spec.name for tool in self._tools)

    def specs(self) -> tuple[ToolSpec, ...]:
        """Return the tool specs, in registry order, to send to the model."""
        return tuple(tool.spec for tool in self._tools)

    def get(self, name: str) -> Tool:
        """Return the tool called ``name``.

        Raises:
            ToolError: If there is no such tool.
        """
        try:
            return self._by_name[name]
        except KeyError:
            known = ", ".join(self.names)
            raise ToolError(f"unknown tool {name!r}; available: {known}") from None

    def extended(self, tools: Iterable[Tool]) -> "ToolRegistry":
        """Return a new registry with ``tools`` appended after the existing ones.

        Raises:
            ToolError: If a new tool's name is taken or its spec is not usable.
        """
        return ToolRegistry((*self._tools, *tools))

    def serialized_specs(self) -> str:
        """Return the specs as canonical JSON: the same text for the same tools.

        One array of ``{"description", "name", "parameters"}`` objects in registry
        order, keys sorted, no insignificant whitespace. ``annotations`` are left
        out (they are not sent to the model). Use it to hash or compare the tool
        part of the prompt prefix.
        """
        return canonical_json(
            [
                {"name": spec.name, "description": spec.description, "parameters": spec.parameters}
                for spec in self.specs()
            ]
        )

    def spec_tokens(self) -> int:
        """Estimate the prompt tokens the tool definitions cost (providers' estimator)."""
        return estimate_request_tokens((), self.specs())

    def __contains__(self, name: object) -> bool:
        """Return True if a tool called ``name`` is registered."""
        return name in self._by_name

    def __iter__(self) -> Iterator[Tool]:
        """Iterate over the tools in registry order."""
        return iter(self._tools)

    def __len__(self) -> int:
        """Return the number of tools."""
        return len(self._tools)


def default_registry() -> ToolRegistry:
    """Return a registry holding exactly the built-in tools, in their fixed order."""
    return ToolRegistry(builtin_tools())
