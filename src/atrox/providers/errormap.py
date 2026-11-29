"""Mapping of server failures to the typed errors of ``core.errors``.

Pure functions over status codes, headers and response bodies, so they are tested
without a network:

* a "context too long" message (llama.cpp, LM Studio, OpenAI, vLLM wording), with
  any status and also inside a streamed ``error`` object -> ``ContextLengthExceeded``;
* 429 -> ``RateLimited`` with the ``Retry-After`` hint;
* 408 and 5xx -> ``ProviderUnavailable`` (retryable);
* any other failure -> ``ProviderError``.
"""

import json
import math
import re
from collections.abc import Mapping
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Final

from atrox.core.errors import (
    ContextLengthExceeded,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)

__all__ = [
    "error_from_payload",
    "error_from_status",
    "error_message",
    "is_context_length_message",
    "parse_retry_after",
]

_CONTEXT_LENGTH: Final[re.Pattern[str]] = re.compile(
    "|".join(
        (
            r"exceed_context_size_error",  # llama.cpp error type
            r"exceeds? the available context size",  # llama.cpp
            r"context_length_exceeded",  # OpenAI error code
            r"maximum context length",  # OpenAI, vLLM
            r"context (?:length|window|size)[^.]{0,80}(?:exceed|overflow|too (?:long|large))",
            r"(?:exceed|overflow|larger than|greater than)[^.]{0,80}context (?:length|window|size)",
            r"context (?:the )?overflow",  # LM Studio
            r"prompt is too long",  # Anthropic-style proxies
            r"too many (?:input |prompt )?tokens",
            r"reduce the length of the (?:messages|prompt|input)",
        )
    ),
    re.IGNORECASE,
)
_STATUS_RATE_LIMITED: Final[int] = 429
_STATUS_REQUEST_TIMEOUT: Final[int] = 408
_STATUS_SERVER_ERROR: Final[int] = 500
_MAX_MESSAGE_CHARS: Final[int] = 500


def is_context_length_message(text: str) -> bool:
    """Whether an error text says the request did not fit the context window."""
    return _CONTEXT_LENGTH.search(text) is not None


def error_message(payload: object) -> str | None:
    """Pull the human-readable message out of an error body, if there is one.

    Understands ``{"error": {"message": ...}}``, ``{"error": "..."}``,
    ``{"message": ...}`` and ``{"detail": ...}``.
    """
    if not isinstance(payload, Mapping):
        return None
    error = payload.get("error")
    if isinstance(error, str) and error:
        return error
    if isinstance(error, Mapping):
        parts = [error.get(key) for key in ("message", "type", "code")]
        text = " / ".join(str(part) for part in parts if isinstance(part, str) and part)
        if text:
            return text
    for key in ("message", "detail"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _describe(body: str) -> str:
    try:
        message = error_message(json.loads(body))
    except ValueError:
        message = None
    text = (message or body).strip()
    if len(text) > _MAX_MESSAGE_CHARS:
        text = text[:_MAX_MESSAGE_CHARS] + "..."
    return text


def parse_retry_after(headers: Mapping[str, str], now: datetime) -> float | None:
    """Read how long the server asked the client to wait, in seconds.

    Understands ``retry-after-ms``, and ``Retry-After`` as a number of seconds or
    an HTTP date. Header names must be lower-case or the mapping case-insensitive.

    Args:
        headers: The response headers.
        now: The current time, to turn an HTTP date into a delay.

    Returns:
        The delay (never negative), or ``None`` if the server gave no usable hint.
    """
    millis = headers.get("retry-after-ms")
    if millis is not None:
        try:
            return max(0.0, float(millis) / 1000.0)
        except ValueError:
            pass
    value = headers.get("retry-after")
    if value is None:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = (parsedate_to_datetime(value) - now).total_seconds()
        except (TypeError, ValueError):
            return None
    if not math.isfinite(seconds):
        return None
    return max(0.0, seconds)


def error_from_status(
    status: int, headers: Mapping[str, str], body: str, now: datetime
) -> ProviderError:
    """Build the typed error for an HTTP error response.

    Args:
        status: The HTTP status code (400 or above).
        headers: The response headers (lower-case names or case-insensitive).
        body: The response body as text.
        now: The current time, for ``Retry-After`` dates.
    """
    detail = _describe(body)
    message = f"model server returned HTTP {status}" + (f": {detail}" if detail else "")
    if is_context_length_message(body):
        return ContextLengthExceeded(message, status_code=status)
    if status == _STATUS_RATE_LIMITED:
        return RateLimited(message, status_code=status, retry_after=parse_retry_after(headers, now))
    if status == _STATUS_REQUEST_TIMEOUT or status >= _STATUS_SERVER_ERROR:
        return ProviderUnavailable(message, status_code=status)
    return ProviderError(message, status_code=status)


def error_from_payload(payload: Mapping[str, Any]) -> ProviderError:
    """Build the typed error for an ``error`` object sent inside a 200 stream.

    LM Studio reports a prompt that does not fit this way (``event: error``), and
    llama-server reports failures during generation this way.
    """
    raw = json.dumps(payload, ensure_ascii=False, default=str)
    message = "model server reported an error: " + _describe(raw)
    if is_context_length_message(raw):
        return ContextLengthExceeded(message)
    return ProviderError(message)
