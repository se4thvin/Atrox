"""Best-effort token estimates, for budgeting before a request is sent.

No tokenizer is loaded: a local server tokenises with the model's own vocabulary,
which the harness does not have. The estimate is bytes of UTF-8 divided by a
constant chosen to *over*-count ordinary English and code slightly, plus a small
fixed cost per message. Exact counts come back from the server in ``Usage`` after
every call; the context manager should prefer those and use the estimate only for
text the server has not seen yet.
"""

from collections.abc import Sequence
from typing import Final

from atrox.core.messages import Message, ReasoningPart, TextPart, ToolSpec
from atrox.core.serialization import canonical_json

__all__ = ["estimate_request_tokens", "estimate_text_tokens"]

# 3.2 UTF-8 bytes per token, as an integer ratio: ceil(n * 5 / 16).
_NUMERATOR: Final[int] = 5
_DENOMINATOR: Final[int] = 16
# Role markers and separators a chat template adds around each message.
_MESSAGE_OVERHEAD: Final[int] = 4
_TOOL_CALL_OVERHEAD: Final[int] = 8
_TOOL_SPEC_OVERHEAD: Final[int] = 8


def estimate_text_tokens(text: str) -> int:
    """Estimate how many tokens ``text`` is (0 for the empty string)."""
    size = len(text.encode("utf-8", errors="replace"))
    return -(-size * _NUMERATOR // _DENOMINATOR)


def estimate_request_tokens(
    messages: Sequence[Message],
    tools: Sequence[ToolSpec] = (),
    *,
    include_reasoning: bool = True,
) -> int:
    """Estimate the prompt tokens of a request.

    Args:
        messages: The history to send.
        tools: The tool specs to send.
        include_reasoning: Whether reasoning parts are sent back to the model.

    Returns:
        The estimated number of prompt tokens. The instructions a chat template
        adds when tools are present are not counted.
    """
    total = 0
    for message in messages:
        total += _MESSAGE_OVERHEAD
        for part in message.content:
            if isinstance(part, TextPart):
                total += estimate_text_tokens(part.text)
            elif isinstance(part, ReasoningPart):
                if include_reasoning:
                    total += estimate_text_tokens(part.text)
            else:
                total += _TOOL_CALL_OVERHEAD
                total += estimate_text_tokens(part.name) + estimate_text_tokens(part.arguments)
    for spec in tools:
        total += _TOOL_SPEC_OVERHEAD
        total += estimate_text_tokens(spec.name) + estimate_text_tokens(spec.description)
        total += estimate_text_tokens(canonical_json(spec.parameters))
    return total
