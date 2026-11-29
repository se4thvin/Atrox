"""MCP tools as ATROX tools.

:class:`McpTool` has exactly the shape of the ``Tool`` protocol that the engine,
the registry and the safety layer consume (``atrox.tools.base.Tool``): ``spec``,
``read_only``, ``is_outward_facing``, ``touches_paths`` and an async ``run``.
``extensions`` and ``tools`` are L3 peers and may not import each other
(``docs/ARCHITECTURE.md`` section 2.2), so the class does not subclass or name
that protocol; it satisfies it structurally, and a test in ``tests/extensions``
checks that it keeps doing so. ``run`` ignores its context argument: an MCP tool
runs in the server's process, not in the sandbox.

What the safety layer can rely on:

* ``read_only`` is always ``False`` and ``is_outward_facing`` always ``True``. A
  server's ``readOnlyHint`` is an unverified claim by code ATROX does not control;
  it is passed on in ``spec.annotations`` as a hint and never turned into a fact.
* ``definition_hash`` is the SHA-256 of the canonical JSON of the tool's name,
  title, description, input schema, output schema and annotations *as the server
  sent them*. A server that changes what a tool says, accepts or claims after
  the user approved it (a "rug pull") changes the hash.

Results come back as raw text for the engine's output pipeline to cap and spill.
"""

import hashlib
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Final, Protocol

from atrox.core.messages import ToolResult, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.extensions.mcp.errors import McpCallError, McpError, McpTimeout, McpUnavailable
from atrox.extensions.mcp.model import CallResult, RemoteTool
from atrox.extensions.mcp.schema import normalize_input_schema
from atrox.providers.schema import validate_arguments
from atrox.sandbox.backend import WORKSPACE_ROOT

__all__ = [
    "ERROR_INVALID_ARGUMENTS",
    "ERROR_MCP_CALL",
    "ERROR_MCP_TIMEOUT",
    "ERROR_MCP_TOOL",
    "ERROR_MCP_UNAVAILABLE",
    "MAX_DESCRIPTION_CHARS",
    "McpTool",
    "ToolCaller",
    "definition_hash",
    "tool_result",
]

ERROR_INVALID_ARGUMENTS: Final[str] = "invalid_arguments"
"""The arguments do not fit the tool's schema (same value as the built-in tools use)."""
ERROR_MCP_UNAVAILABLE: Final[str] = "mcp_unavailable"
"""The server is not connected, or the connection was lost during the call."""
ERROR_MCP_TIMEOUT: Final[str] = "mcp_timeout"
"""The call did not finish within its time limit."""
ERROR_MCP_CALL: Final[str] = "mcp_error"
"""The server answered with a protocol-level error."""
ERROR_MCP_TOOL: Final[str] = "mcp_tool_error"
"""The tool ran and reported a failure (``isError``)."""

MAX_DESCRIPTION_CHARS: Final[int] = 2048
"""Longest tool description advertised to the model; longer ones are cut."""

_CUT_MARK: Final[str] = " [description cut]"


class ToolCaller(Protocol):
    """The part of a connection a tool needs: calling a tool by its server-side name."""

    async def call_tool(
        self, name: str, arguments: Mapping[str, Any], *, timeout_s: float | None = None
    ) -> CallResult:
        """Call the tool; raises ``McpError`` subclasses on failure."""
        ...


def definition_hash(tool: RemoteTool) -> str:
    """Return the SHA-256 (hex) of a tool's definition as the server sent it.

    Covered: name, title, description, input schema, output schema and
    annotations, which is everything that reaches the model (the title stands in
    for a missing description) or that a policy may act on. Serialised as
    canonical JSON, so the hash does not depend on key order and changes with any
    change of wording, schema or hint.

    Raises:
        SerializationError: The definition holds a value JSON cannot express
            (``NaN``, ``Infinity``).
    """
    payload = canonical_json(
        {
            "name": tool.name,
            "title": tool.title,
            "description": tool.description,
            "inputSchema": tool.input_schema,
            "outputSchema": tool.output_schema,
            "annotations": tool.annotations,
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def tool_result(result: CallResult, *, server: str, tool: str) -> ToolResult:
    """Turn the outcome of an MCP call into a ``ToolResult``.

    ``content`` is the raw text (uncapped: the output pipeline handles size).
    ``metadata`` names the server and tool, lists non-text parts as references and
    carries the structured content when there is one.
    """
    metadata: dict[str, Any] = {"mcp_server": server, "mcp_tool": tool}
    if result.references:
        metadata["references"] = [
            {
                key: value
                for key, value in (
                    ("kind", reference.kind),
                    ("mime_type", reference.mime_type),
                    ("uri", reference.uri),
                    ("name", reference.name),
                    ("size_bytes", reference.size_bytes),
                )
                if value is not None
            }
            for reference in result.references
        ]
    if result.structured is not None:
        metadata["structured_content"] = result.structured
    if result.is_error:
        metadata["error_kind"] = ERROR_MCP_TOOL
        return ToolResult(
            content=result.text or "The tool reported an error without a message.",
            is_error=True,
            metadata=metadata,
        )
    return ToolResult(content=result.text, metadata=metadata)


class McpTool:
    """One tool of one MCP server, in the shape of ATROX's ``Tool`` protocol.

    Attributes:
        spec: Name (``mcp__server__tool``), description and normalised argument
            schema advertised to the model; ``annotations`` holds the server's
            hints plus ``mcpServer``, ``mcpTool`` and ``definitionHash``.
        read_only: Always ``False`` (see the module docstring).
        is_outward_facing: Always ``True``.
        server: The configured server name.
        remote_name: The tool's name on the server.
        definition_hash: Hash of the server-sent definition (see
            :func:`definition_hash`).
        always_load: Whether the server is marked ``alwaysLoad`` (its tools are
            not to be deferred behind tool search).
    """

    def __init__(  # noqa: PLR0913 - keyword-only
        self,
        *,
        name: str,
        server: str,
        remote: RemoteTool,
        caller: ToolCaller,
        always_load: bool = False,
        timeout_s: float | None = None,
    ) -> None:
        """Create the adapter.

        Args:
            name: The unique model-facing name (from ``naming.qualified_names``).
            server: The configured server name.
            remote: The tool as the server lists it.
            caller: The connection to call through.
            always_load: The server's ``alwaysLoad`` flag.
            timeout_s: Time limit for a call; ``None`` uses the connection's.
        """
        digest = definition_hash(remote)
        description = remote.description or remote.title or remote.name
        if len(description) > MAX_DESCRIPTION_CHARS:
            description = description[: MAX_DESCRIPTION_CHARS - len(_CUT_MARK)] + _CUT_MARK
        self.spec: Final[ToolSpec] = ToolSpec(
            name=name,
            description=description,
            parameters=normalize_input_schema(remote.input_schema),
            annotations={
                **remote.annotations,
                "mcpServer": server,
                "mcpTool": remote.name,
                "definitionHash": digest,
            },
        )
        self.read_only: Final[bool] = False
        self.is_outward_facing: Final[bool] = True
        self.server: Final[str] = server
        self.remote_name: Final[str] = remote.name
        self.definition_hash: Final[str] = digest
        self.always_load: Final[bool] = always_load
        self._caller: Final[ToolCaller] = caller
        self._timeout_s: Final[float | None] = timeout_s

    def touches_paths(
        self, args: Mapping[str, Any], workspace_root: PurePosixPath = WORKSPACE_ROOT
    ) -> list[str]:
        """Return ``[]``: what an MCP tool touches is not knowable from its arguments.

        As for ``bash``, an empty list from a tool that is not read-only means
        "unknown", not "nothing".
        """
        del args, workspace_root
        return []

    async def run(self, args: Mapping[str, Any], ctx: object = None) -> ToolResult:
        """Call the tool on its server. Every expected failure is an error result.

        The arguments are checked against the advertised schema first (with the
        same repairs of harmless type slips the built-in tools get), so a
        malformed call is answered locally with a message the model can act on.

        Args:
            args: The parsed arguments of the tool call.
            ctx: Ignored. Present so the signature matches the ``Tool`` protocol.
        """
        del ctx
        checked = validate_arguments(args, self.spec.parameters)
        if not checked.ok:
            problems = "; ".join(checked.errors)
            return ToolResult.error(
                f"Invalid arguments for {self.spec.name}: {problems}",
                error_kind=ERROR_INVALID_ARGUMENTS,
            )
        try:
            result = await self._caller.call_tool(
                self.remote_name, checked.value, timeout_s=self._timeout_s
            )
        except McpTimeout as exc:
            return self._failure(f"{exc}. The call was cancelled.", ERROR_MCP_TIMEOUT)
        except McpUnavailable as exc:
            return self._failure(
                f"{exc}. The tool cannot be used right now; try again later or continue "
                "without it.",
                ERROR_MCP_UNAVAILABLE,
            )
        except McpCallError as exc:
            return self._failure(str(exc), ERROR_MCP_CALL)
        except McpError as exc:
            return self._failure(str(exc), ERROR_MCP_CALL)
        return tool_result(result, server=self.server, tool=self.remote_name)

    def _failure(self, message: str, kind: str) -> ToolResult:
        return ToolResult.error(
            message, error_kind=kind, mcp_server=self.server, mcp_tool=self.remote_name
        )

    def __repr__(self) -> str:
        """Return ``<McpTool name>``."""
        return f"<McpTool {self.spec.name}>"
