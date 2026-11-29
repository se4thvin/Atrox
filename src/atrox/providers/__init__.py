"""Layer L2: ``atrox.providers``.

Model clients, model profiles, tool-call parsing and repair, and token estimates.

* ``base``: the ``Provider`` protocol, per-call ``StreamSettings`` and the stream
  item types a provider yields.
* ``chat_completions``: the OpenAI Chat Completions client (the only module that
  imports ``httpx``), built from ``wire`` (request), ``sse`` and ``assembly``
  (response) and ``errormap`` (typed errors).
* ``profiles``: ``ModelProfile``, the ``qwen3`` and ``generic`` profiles, selection.
* ``toolcalls``, ``jsonrepair``, ``schema``: defensive tool-call parsing.
* ``tokens``: best-effort token estimates.
* ``fake``: ``ScriptedProvider`` for tests.

The names below are the public API of the layer; import them from
``atrox.providers``. The fake is imported from ``atrox.providers.fake``.
"""

from atrox.providers.base import (
    Finish,
    FinishReason,
    Provider,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextCorrection,
    TextDelta,
    ThinkingEffort,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.chat_completions import ChatCompletionsProvider
from atrox.providers.profiles import (
    AUTO_PROFILE,
    BUILTIN_PROFILES,
    GENERIC,
    QWEN3,
    ModelProfile,
    SamplingParams,
    ThinkingControl,
    select_profile,
)
from atrox.providers.tokens import estimate_request_tokens, estimate_text_tokens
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
    "AUTO_PROFILE",
    "BUILTIN_PROFILES",
    "GENERIC",
    "QWEN3",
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
    "ReasoningDelta",
    "SamplingParams",
    "StreamItem",
    "StreamSettings",
    "TextCorrection",
    "TextDelta",
    "ThinkingControl",
    "ThinkingEffort",
    "Timings",
    "ToolCallComplete",
    "ToolCallDelta",
    "UsageReport",
    "build_feedback",
    "estimate_request_tokens",
    "estimate_text_tokens",
    "extract_leaked_calls",
    "parse_native_call",
    "select_profile",
]
