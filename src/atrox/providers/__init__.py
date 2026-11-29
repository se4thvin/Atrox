"""Layer L2: ``atrox.providers``.

Model clients, model profiles, tool-call parsing and repair, and token estimates.

* ``base``: the ``Provider`` protocol, per-call ``StreamSettings`` and the stream
  item types a provider yields.
* ``chat_completions``: the OpenAI Chat Completions client, built from ``wire``
  (request), ``sse``, ``assembly`` and ``contentfilter`` (response) and
  ``errormap`` (typed errors).
* ``anthropic``: the Anthropic Messages client, built from ``anthropic_wire``
  (request, optional prompt caching), ``sse`` and ``anthropic_stream`` (response).
* ``retry``: the retry, backoff and total-timeout rules both clients share.
* ``factory``: ``build_provider``, which creates the client a configuration asks
  for. Only the two clients and the factory import ``httpx``.
* ``health``: ``probe_server``, which asks a server for its models without a
  generation request (imported from ``atrox.providers.health``).
* ``profiles``: ``ModelProfile``, the local (``qwen3``, ``generic``) and Claude
  profiles, selection.
* ``toolcalls``, ``jsonrepair``, ``schema``: defensive tool-call parsing.
* ``tokens``: best-effort token estimates.
* ``fake``: ``ScriptedProvider`` for tests.

The names below are the public API of the layer; import them from
``atrox.providers``. The fake is imported from ``atrox.providers.fake``.
"""

from atrox.providers.anthropic import AnthropicProvider
from atrox.providers.base import (
    Finish,
    FinishReason,
    Provider,
    ReasoningComplete,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.chat_completions import ChatCompletionsProvider
from atrox.providers.factory import build_provider
from atrox.providers.profiles import (
    ANTHROPIC_PROFILES,
    AUTO_PROFILE,
    BUILTIN_PROFILES,
    CLAUDE,
    CLAUDE_BETWEEN_TOOLS,
    CLAUDE_LEGACY,
    CLAUDE_SWITCHABLE,
    GENERIC,
    QWEN3,
    ModelProfile,
    SamplingParams,
    ThinkingControl,
    ThinkingOff,
    select_profile,
)
from atrox.providers.tokens import (
    estimate_output_tokens,
    estimate_request_tokens,
    estimate_text_tokens,
    lexical_token_count,
)
from atrox.providers.toolcalls import (
    CallFormat,
    CallSource,
    CallStatus,
    LeakedCalls,
    ParsedToolCall,
    build_feedback,
    extract_leaked_calls,
    parse_native_call,
)

__all__ = [
    "ANTHROPIC_PROFILES",
    "AUTO_PROFILE",
    "BUILTIN_PROFILES",
    "CLAUDE",
    "CLAUDE_BETWEEN_TOOLS",
    "CLAUDE_LEGACY",
    "CLAUDE_SWITCHABLE",
    "GENERIC",
    "QWEN3",
    "AnthropicProvider",
    "CallFormat",
    "CallSource",
    "CallStatus",
    "ChatCompletionsProvider",
    "Finish",
    "FinishReason",
    "LeakedCalls",
    "ModelProfile",
    "ParsedToolCall",
    "Provider",
    "ReasoningComplete",
    "ReasoningDelta",
    "SamplingParams",
    "StreamItem",
    "StreamSettings",
    "TextDelta",
    "ThinkingControl",
    "ThinkingEffort",
    "ThinkingOff",
    "Timings",
    "ToolCallComplete",
    "ToolCallDelta",
    "UsageReport",
    "build_feedback",
    "build_provider",
    "estimate_output_tokens",
    "estimate_request_tokens",
    "estimate_text_tokens",
    "extract_leaked_calls",
    "lexical_token_count",
    "parse_native_call",
    "select_profile",
]
