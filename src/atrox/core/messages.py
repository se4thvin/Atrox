"""The neutral, provider-agnostic conversation model.

Providers translate between these types and their wire formats (OpenAI Chat
Completions, Anthropic Messages); everything above the provider layer sees only
these.

Design notes:

* **Frozen pydantic models, not dataclasses.** Messages cross two boundaries where
  validation and a faithful JSON round trip are needed (the session log on disk and
  the provider adapters), and the unions below are tagged (``role`` for messages,
  ``type`` for content parts), which pydantic turns into discriminated unions for
  free. Frozen models also give value equality. Models with dict fields
  (``ToolSpec``, ``ToolResult``, a message holding a tool call) are not hashable.
* **History is append-only** (``docs/ARCHITECTURE.md`` section 6): a message is never
  edited, only replaced by a new value (``model_copy(update=...)``). Sequences are
  tuples. Dict-valued fields (``ToolSpec.parameters``, ``ToolCallPart.parsed``,
  ``ToolResult.metadata``) are JSON data owned by the model; treat them as read-only.
* **Tool-call arguments are kept as the raw string** the model produced, next to the
  parsed dict (``None`` when the string is not a JSON object). Replaying history
  sends the raw string back byte for byte, which keeps the server's prompt cache
  valid; re-serialising the dict could reorder keys.
* **Room for images.** Content is a tuple of typed parts and every part carries a
  ``type`` tag, so an ``ImagePart`` can join the ``UserContentPart`` and
  ``ToolContentPart`` unions later without changing stored data.
"""

from typing import Annotated, Any, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

from atrox.core.ids import ToolCallId

__all__ = [
    "SYSTEM_NOTE_PREFIX",
    "AssistantContentPart",
    "AssistantMessage",
    "Message",
    "ReasoningPart",
    "SystemMessage",
    "TextPart",
    "ToolCallPart",
    "ToolContentPart",
    "ToolMessage",
    "ToolResult",
    "ToolSpec",
    "Usage",
    "UserContentPart",
    "UserMessage",
]


SYSTEM_NOTE_PREFIX: Final[str] = "[system note] "
"""Starts every message the harness writes into the conversation on its own.

Such a note is a user message (a system message in the middle of a conversation
breaks chat templates); the prefix is how the model, and the harness when it
reads a history back, tell it from what the user said.
"""


class _Frozen(BaseModel):
    """Base for the value types in this module: immutable, unknown fields rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")


# --- content parts ------------------------------------------------------------------


class TextPart(_Frozen):
    """A run of plain text.

    Attributes:
        type: Tag of this part kind.
        text: The text.
    """

    type: Literal["text"] = "text"
    text: str


class ReasoningPart(_Frozen):
    """Model reasoning ("thinking") that is kept in history but is not the answer.

    Attributes:
        type: Tag of this part kind.
        text: The reasoning text.
        signature: Opaque provider token that must be sent back unchanged with the
            reasoning (Anthropic thinking signatures); ``None`` for local models.
        redacted_data: Set instead of ``signature`` when the provider withheld the
            reasoning and returned only an opaque, encrypted block (Anthropic
            ``redacted_thinking``). ``text`` is then empty and the value must be
            sent back unchanged, in place, like a signature.
    """

    type: Literal["reasoning"] = "reasoning"
    text: str
    signature: str | None = None
    redacted_data: str | None = None


class ToolCallPart(_Frozen):
    """A request by the model to run a tool.

    Attributes:
        type: Tag of this part kind.
        id: Call id; the answering ``ToolMessage`` carries the same value.
        name: Name of the tool.
        arguments: The arguments exactly as the model wrote them (normally a JSON
            object as text).
        parsed: ``arguments`` parsed into a dict, or ``None`` if they could not be
            parsed (the engine then feeds the parse error back to the model).
            ``parsed`` is what the tool runs with and ``arguments`` is what is
            replayed; after tool-call repair the two differ on purpose, so
            nothing checks that they agree.
    """

    type: Literal["tool_call"] = "tool_call"
    id: ToolCallId
    name: str
    arguments: str
    parsed: dict[str, Any] | None = None


UserContentPart: TypeAlias = TextPart
"""What a system or user message may contain. Text today; images later."""

ToolContentPart: TypeAlias = TextPart
"""What a tool message may contain. Text today; images later."""

AssistantContentPart: TypeAlias = Annotated[
    TextPart | ReasoningPart | ToolCallPart, Field(discriminator="type")
]
"""What an assistant message may contain."""


def _join_text(parts: tuple[TextPart | ReasoningPart | ToolCallPart, ...]) -> str:
    return "".join(part.text for part in parts if isinstance(part, TextPart))


# --- messages -----------------------------------------------------------------------


class SystemMessage(_Frozen):
    """Instructions from the harness; part of the frozen prompt prefix.

    Attributes:
        role: Tag of this message kind.
        content: The content parts, in order.
    """

    role: Literal["system"] = "system"
    content: tuple[UserContentPart, ...]

    @classmethod
    def from_text(cls, text: str) -> "SystemMessage":
        """Build a system message holding one text part."""
        return cls(content=(TextPart(text=text),))

    @property
    def text(self) -> str:
        """All text parts joined together."""
        return _join_text(self.content)


class UserMessage(_Frozen):
    """Input from the user (or injected by the harness on the user's behalf).

    Attributes:
        role: Tag of this message kind.
        content: The content parts, in order.
    """

    role: Literal["user"] = "user"
    content: tuple[UserContentPart, ...]

    @classmethod
    def from_text(cls, text: str) -> "UserMessage":
        """Build a user message holding one text part."""
        return cls(content=(TextPart(text=text),))

    @property
    def text(self) -> str:
        """All text parts joined together."""
        return _join_text(self.content)


class AssistantMessage(_Frozen):
    """One model response: any mix of reasoning, text and tool calls, in order.

    Attributes:
        role: Tag of this message kind.
        content: The content parts in the order the model produced them.
    """

    role: Literal["assistant"] = "assistant"
    content: tuple[AssistantContentPart, ...] = ()

    @property
    def text(self) -> str:
        """All text parts joined together (reasoning and tool calls excluded)."""
        return _join_text(self.content)

    @property
    def reasoning(self) -> str:
        """All reasoning parts joined together."""
        return "".join(part.text for part in self.content if isinstance(part, ReasoningPart))

    @property
    def tool_calls(self) -> tuple[ToolCallPart, ...]:
        """The tool calls in this message, in order. Empty means the turn is done."""
        return tuple(part for part in self.content if isinstance(part, ToolCallPart))


class ToolMessage(_Frozen):
    """The result of one tool call, as shown to the model.

    Attributes:
        role: Tag of this message kind.
        tool_call_id: Id of the ``ToolCallPart`` this answers.
        content: The content parts, in order.
        is_error: Whether the call failed (the model sees the error text).
    """

    role: Literal["tool"] = "tool"
    tool_call_id: ToolCallId
    content: tuple[ToolContentPart, ...]
    is_error: bool = False

    @classmethod
    def from_text(
        cls, tool_call_id: ToolCallId, text: str, *, is_error: bool = False
    ) -> "ToolMessage":
        """Build a tool message holding one text part."""
        return cls(tool_call_id=tool_call_id, content=(TextPart(text=text),), is_error=is_error)

    @property
    def text(self) -> str:
        """All text parts joined together."""
        return _join_text(self.content)


Message: TypeAlias = Annotated[
    SystemMessage | UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")
]
"""Any message of a conversation; the ``role`` field tells them apart."""


# --- tools --------------------------------------------------------------------------


class ToolSpec(_Frozen):
    """The definition of a tool as advertised to the model.

    Attributes:
        name: Tool name the model calls.
        description: What the tool does and when to use it.
        parameters: JSON Schema (an ``object`` schema) of the arguments.
        annotations: Optional hints that are not sent as part of the schema, e.g.
            MCP's ``readOnlyHint`` / ``destructiveHint``.
    """

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, Any]
    annotations: dict[str, Any] | None = None


class ToolResult(_Frozen):
    """What running a tool produced. Failure is a value, not an exception.

    A tool that fails returns ``ToolResult(is_error=True)`` so the model can read the
    error and react (``docs/ARCHITECTURE.md`` section 7).

    Attributes:
        content: Text for the model.
        is_error: Whether the tool failed.
        metadata: JSON-compatible facts for the harness that are not shown to the
            model as such, e.g. ``exit_code`` and ``raw_output_path`` (where the
            full, uncapped output was saved).
    """

    content: str
    is_error: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def ok(cls, content: str, **metadata: Any) -> "ToolResult":
        """Build a successful result; keyword arguments become ``metadata``."""
        return cls(content=content, metadata=metadata)

    @classmethod
    def error(cls, content: str, **metadata: Any) -> "ToolResult":
        """Build a failed result; keyword arguments become ``metadata``."""
        return cls(content=content, is_error=True, metadata=metadata)


class Usage(_Frozen):
    """Token counts reported for one model call. ``None`` means "not reported".

    Attributes:
        input_tokens: Prompt tokens, cached ones included.
        output_tokens: Generated tokens, reasoning included.
        cached_input_tokens: Prompt tokens served from the provider's cache.
        reasoning_tokens: Generated tokens spent on reasoning.
        cache_creation_input_tokens: Prompt tokens written to the provider's cache
            by this call (hosted providers bill these at a different rate).
    """

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
    cache_creation_input_tokens: int | None = Field(default=None, ge=0)
