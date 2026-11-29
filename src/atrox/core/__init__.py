"""Layer L0: ``atrox.core``.

Pure types and primitives: messages, tool specs, ids, errors, results, the
``Clock`` protocol, ``StateMachine`` and immutable config models. Imports nothing
from ``atrox`` and only the standard library and pydantic.

The names below are the public API of the layer; import them from ``atrox.core``.
Test helpers live in ``atrox.core.testing`` and are imported from there.
"""

from atrox.core.clock import Clock, FakeClock, SystemClock
from atrox.core.config import (
    AtroxConfig,
    ContextConfig,
    GuardrailsConfig,
    IgnoredSetting,
    LoadedConfig,
    PathsConfig,
    ProviderConfig,
    SandboxConfig,
    TimeoutsConfig,
    load_config,
)
from atrox.core.errors import (
    AtroxError,
    BusClosedError,
    ConfigError,
    ContextLengthExceeded,
    IllegalTransition,
    ObserverError,
    PolicyDenied,
    ProtocolError,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    SandboxError,
    SerializationError,
    SubscriberOverflowError,
    ToolError,
)
from atrox.core.fsutil import atomic_write_bytes, atomic_write_text
from atrox.core.ids import GoalId, IdGenerator, MessageId, SessionId, ToolCallId, TurnId, ulid
from atrox.core.messages import (
    AssistantContentPart,
    AssistantMessage,
    Message,
    ReasoningPart,
    SystemMessage,
    TextPart,
    ToolCallPart,
    ToolContentPart,
    ToolMessage,
    ToolResult,
    ToolSpec,
    Usage,
    UserContentPart,
    UserMessage,
)
from atrox.core.serialization import (
    canonical_json,
    dump_message,
    dump_messages,
    load_message,
    load_messages,
)
from atrox.core.statemachine import StateMachine, TransitionObserver, TransitionTable

__all__ = [
    "AssistantContentPart",
    "AssistantMessage",
    "AtroxConfig",
    "AtroxError",
    "BusClosedError",
    "Clock",
    "ConfigError",
    "ContextConfig",
    "ContextLengthExceeded",
    "FakeClock",
    "GoalId",
    "GuardrailsConfig",
    "IdGenerator",
    "IgnoredSetting",
    "IllegalTransition",
    "LoadedConfig",
    "Message",
    "MessageId",
    "ObserverError",
    "PathsConfig",
    "PolicyDenied",
    "ProtocolError",
    "ProviderConfig",
    "ProviderError",
    "ProviderUnavailable",
    "RateLimited",
    "ReasoningPart",
    "SandboxConfig",
    "SandboxError",
    "SerializationError",
    "SessionId",
    "StateMachine",
    "SubscriberOverflowError",
    "SystemClock",
    "SystemMessage",
    "TextPart",
    "TimeoutsConfig",
    "ToolCallId",
    "ToolCallPart",
    "ToolContentPart",
    "ToolError",
    "ToolMessage",
    "ToolResult",
    "ToolSpec",
    "TransitionObserver",
    "TransitionTable",
    "TurnId",
    "Usage",
    "UserContentPart",
    "UserMessage",
    "atomic_write_bytes",
    "atomic_write_text",
    "canonical_json",
    "dump_message",
    "dump_messages",
    "load_config",
    "load_message",
    "load_messages",
    "ulid",
]
