"""Plain, SDK-independent values the MCP client hands to the rest of ATROX.

Nothing here imports the ``mcp`` package: the SDK's models are translated into these
frozen dataclasses at the edge (``_sdk.py``), so the connection logic, the tool
adapter and the tests work with stable shapes even when the SDK changes its own.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Final, Literal, Protocol

from atrox.core.serialization import nested_deeper_than

__all__ = [
    "MAX_DEFINITION_DEPTH",
    "CallResult",
    "ContentReference",
    "McpSession",
    "PromptArgument",
    "PromptMessage",
    "PromptResult",
    "RemotePrompt",
    "RemoteResource",
    "RemoteTool",
    "ResourceContent",
    "ServerIdentity",
    "screen_tool",
]

MAX_DEFINITION_DEPTH: Final[int] = 64
"""Most levels of nesting a tool definition (schemas, annotations) may have."""


@dataclass(frozen=True, slots=True)
class ServerIdentity:
    """What a server said about itself while connecting.

    Attributes:
        protocol_version: The negotiated MCP protocol version, e.g. ``2026-07-28``.
        name: Self-reported server name (display only, unverified); may be empty.
        version: Self-reported server version; may be empty.
        instructions: Usage instructions the server offers for the system prompt.
    """

    protocol_version: str
    name: str = ""
    version: str = ""
    instructions: str | None = None


@dataclass(frozen=True, slots=True)
class RemoteTool:
    """A tool as the server lists it.

    Attributes:
        name: The server's own tool name.
        description: What the tool does (may be empty).
        input_schema: The JSON Schema of the arguments, exactly as received.
        title: Optional display name.
        output_schema: Optional JSON Schema of the structured result.
        annotations: The tool's hints under their wire names (``readOnlyHint``,
            ``destructiveHint``, ``idempotentHint``, ``openWorldHint``, ``title``).
            They are untrusted claims by the server, never guarantees.
        rejected: Why the definition was refused where it came in (see
            :func:`screen_tool`); ``None`` for a definition that was kept.
    """

    name: str
    description: str
    input_schema: Mapping[str, Any]
    title: str | None = None
    output_schema: Mapping[str, Any] | None = None
    annotations: Mapping[str, Any] = field(default_factory=dict)
    rejected: str | None = None


def screen_tool(tool: RemoteTool) -> RemoteTool:
    """Return ``tool``, or a stub of it if its definition is nested too deeply.

    Called once, where a tool list comes in. A definition nested deeper than
    :data:`MAX_DEFINITION_DEPTH` (a hostile server can send one thousands of levels
    deep) is replaced by a stub that keeps the name and says why in ``rejected``,
    so nothing later (comparing tool lists, hashing, ``repr``) walks that depth.
    """
    parts = (tool.input_schema, tool.output_schema, tool.annotations)
    if not any(nested_deeper_than(part, MAX_DEFINITION_DEPTH) for part in parts):
        return tool
    return RemoteTool(
        name=tool.name,
        description="",
        input_schema={},
        rejected=f"the definition is nested deeper than {MAX_DEFINITION_DEPTH} levels",
    )


@dataclass(frozen=True, slots=True)
class ContentReference:
    """A non-text part of a result, kept as a reference instead of its bytes.

    Attributes:
        kind: ``image``, ``audio``, ``resource`` (embedded binary resource) or
            ``resource_link``.
        mime_type: Media type, if known.
        uri: Resource URI (resources and links).
        name: Display name (links).
        size_bytes: Size of the decoded payload, if known.
    """

    kind: Literal["image", "audio", "resource", "resource_link"]
    mime_type: str | None = None
    uri: str | None = None
    name: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class CallResult:
    """The outcome of one ``tools/call``.

    Attributes:
        text: Every text part (and embedded text resource) joined with newlines,
            with one bracketed line per non-text part.
        structured: The ``structuredContent`` JSON value, if the tool returned one.
        is_error: Whether the tool reported a failure.
        references: The non-text parts, in order.
    """

    text: str
    structured: Any = None
    is_error: bool = False
    references: tuple[ContentReference, ...] = ()


@dataclass(frozen=True, slots=True)
class RemoteResource:
    """A resource as the server lists it."""

    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: str | None = None
    size_bytes: int | None = None


@dataclass(frozen=True, slots=True)
class ResourceContent:
    """One item of a ``resources/read`` result.

    Attributes:
        uri: URI of the item (a read can return sub-resources).
        mime_type: Media type, if known.
        text: The content, for text resources.
        blob: Base64 data, for binary resources.
    """

    uri: str
    mime_type: str | None = None
    text: str | None = None
    blob: str | None = None


@dataclass(frozen=True, slots=True)
class PromptArgument:
    """One argument of a prompt template."""

    name: str
    description: str | None = None
    required: bool = False


@dataclass(frozen=True, slots=True)
class RemotePrompt:
    """A prompt template as the server lists it."""

    name: str
    title: str | None = None
    description: str | None = None
    arguments: tuple[PromptArgument, ...] = ()


@dataclass(frozen=True, slots=True)
class PromptMessage:
    """One message of a rendered prompt; non-text content is a bracketed reference."""

    role: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True, slots=True)
class PromptResult:
    """A rendered prompt (``prompts/get``)."""

    messages: tuple[PromptMessage, ...]
    description: str | None = None


class McpSession(Protocol):
    """One live connection to a server, as the connection supervisor uses it.

    The production implementation wraps the official SDK's ``Client``; tests
    script their own. Methods raise :class:`~atrox.extensions.mcp.errors.McpError`
    subclasses: ``McpConnectionLost`` when the transport is gone and
    ``McpCallError`` for a protocol-level error answer. The caller applies the
    time limits.
    """

    @property
    def identity(self) -> ServerIdentity:
        """What the server said about itself during the handshake."""
        ...

    async def list_tools(self) -> tuple[RemoteTool, ...]:
        """Return every tool (all pages), or nothing if the server has no tools."""
        ...

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> CallResult:
        """Call one tool; requests for user input are answered on the way."""
        ...

    async def list_resources(self) -> tuple[RemoteResource, ...]:
        """Return every resource (all pages)."""
        ...

    async def read_resource(self, uri: str) -> tuple[ResourceContent, ...]:
        """Read one resource."""
        ...

    async def list_prompts(self) -> tuple[RemotePrompt, ...]:
        """Return every prompt template (all pages)."""
        ...

    async def get_prompt(self, name: str, arguments: Mapping[str, str]) -> PromptResult:
        """Render one prompt template."""
        ...
