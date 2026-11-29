"""Best-effort token estimates, for budgeting before a request is sent.

No tokenizer is loaded: a local server tokenises with the model's own vocabulary,
which the harness does not have. The estimate is bytes of UTF-8 divided by a
constant chosen to *over*-count ordinary English and code slightly, plus a small
fixed cost per message. Exact counts come back from the server in ``Usage`` after
every call; the context manager should prefer those and use the estimate only for
text the server has not seen yet.

Tool output
-----------

The harness has no tokenizer for a local model, so the tier-0 output cap works on
an estimate. :func:`estimate_text_tokens` (UTF-8 bytes / 3.2) is a good estimate
for prose and code, but tool output is not prose. Measured against a local Qwen3
tokenizer, which gives every digit its own token:

==========================  ===========  ===========  ===========
text                        real tokens  bytes / 3.2  this module
==========================  ===========  ===========  ===========
timestamped log lines       1359         582          1500
400 digits                  400          125          400
hex digests                 379          120          384
emoji                       420          207          420
``pytest -v`` lines         439          519          620
English prose               320          513          513
file paths                  339          457          720
==========================  ===========  ===========  ===========

On the first 12 000 characters of a ``docker build`` log the byte estimate
is 3 750 tokens and the tokenizer counts 10 146.

:func:`estimate_output_tokens` therefore returns the larger of the byte
estimate and a lexical count made for logs. The lexical count is meant as an
upper bound for the cases that hurt (digits, digests, punctuation, emoji) and
over-counts ordinary words and paths, up to about 2x. On the test corpus
(``tests/context/output_corpus.py``) the estimate is 1.04 to 1.76 times the
tokenizer's count, never below it; ``tests/context/test_corpus.py`` has an opt-in
test (``--run-llm``) that checks this against a running model. An over-count only
makes the cap bite a little earlier; an under-count overflows the context window,
which is the failure the output pipeline (``atrox.context``) exists to prevent.
The bound was measured on one tokenizer family and is not a guarantee for others.
"""

import re
from collections.abc import Sequence
from typing import Final

from atrox.core.messages import Message, ReasoningPart, TextPart, ToolSpec
from atrox.core.serialization import canonical_json

__all__ = [
    "estimate_output_tokens",
    "estimate_request_tokens",
    "estimate_text_tokens",
    "lexical_token_count",
]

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


# A run of ASCII letters and digits. A run with a digit in it costs one token per
# character (digits are single tokens and break the letters around them into
# short pieces: `cp312`, `a3f9c2e1`); a run of letters costs one per four.
_WORD: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9]+")
_LETTERS_PER_TOKEN: Final[int] = 4
# ASCII punctuation costs one token per character ...
_PUNCT: Final[re.Pattern[str]] = re.compile(r"[!-/:-@\[-`{-~]")
# ... except a run of one character (`=====`, `-----`, `....`), which tokenizers
# merge: one token per eight.
_PUNCT_RUN: Final[re.Pattern[str]] = re.compile(r"([!-/:-@\[-`{-~])\1+")
_PUNCT_RUN_PER_TOKEN: Final[int] = 8
# A single space joins the word after it; a longer run (indentation, column
# padding) is a token of its own. Newlines, tabs and other control characters
# cost one each.
_SPACE_RUN: Final[re.Pattern[str]] = re.compile(r" {2,}")
# ... and so is a single space before a digit, which does not join the digit.
_SPACE_DIGIT: Final[re.Pattern[str]] = re.compile(r"(?<! ) (?=[0-9])")
_CONTROL: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
# Outside ASCII: one token per character, three for a character beyond the Basic
# Multilingual Plane (emoji).
_NON_ASCII: Final[re.Pattern[str]] = re.compile(r"[^\x00-\x7f]")
_ASTRAL: Final[re.Pattern[str]] = re.compile(r"[\U00010000-\U0010ffff]")
_ASTRAL_EXTRA: Final[int] = 2


def lexical_token_count(text: str) -> int:
    """Count tokens by character class, tuned to over-count log-like text.

    Additive over lines: the count of a text is the sum of the counts of its
    lines plus one per newline.

    Args:
        text: Any text.

    Returns:
        The estimated number of tokens (0 for the empty string).
    """
    total = 0
    for word in _WORD.findall(text):
        if word.isalpha():
            total += -(-len(word) // _LETTERS_PER_TOKEN)
        else:
            total += len(word)
    total += len(_PUNCT.findall(text))
    for match in _PUNCT_RUN.finditer(text):
        length = match.end() - match.start()
        total -= length - -(-length // _PUNCT_RUN_PER_TOKEN)
    total += len(_SPACE_RUN.findall(text)) + len(_SPACE_DIGIT.findall(text))
    total += len(_CONTROL.findall(text))
    total += len(_NON_ASCII.findall(text))
    total += _ASTRAL_EXTRA * len(_ASTRAL.findall(text))
    return total


def estimate_output_tokens(text: str) -> int:
    """Estimate the tokens of tool output without under-counting it.

    The larger of :func:`estimate_text_tokens` and :func:`lexical_token_count`.

    Args:
        text: Tool output, raw or cleaned.

    Returns:
        The estimated number of tokens (0 for the empty string).
    """
    return max(estimate_text_tokens(text), lexical_token_count(text))
