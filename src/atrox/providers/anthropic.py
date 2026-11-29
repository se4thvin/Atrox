"""Anthropic Messages client (the Claude API and gateways that speak it).

One streaming ``POST {base_url}/v1/messages`` per call. Like the Chat Completions
client, this module only adds the I/O to pure parts:

* the request body comes from ``anthropic_wire.build_request`` and is serialised
  with ``canonical_json``, so equal input gives byte-identical requests;
* the response is read as Server-Sent Events (``sse``) and turned into stream
  items by ``anthropic_stream.MessageAssembler``;
* failures are mapped to typed errors by :func:`error_from_response` (HTTP
  errors) and ``anthropic_stream.error_from_event`` (errors inside a stream);
* retries, backoff and the total timeout are the shared rules of ``retry``.

Error mapping, on top of the shared ``errormap`` rules:

* HTTP 529 ``overloaded_error`` and other 5xx -> ``ProviderUnavailable`` (retried);
* HTTP 429 -> ``RateLimited`` with ``retry-after`` (retried), except when the
  organisation's spend limit is reached, which no wait fixes -> ``ProviderError``;
* "prompt is too long" (HTTP 400) and HTTP 413 -> ``ContextLengthExceeded``;
* the ``x-should-retry`` response header overrides the status: ``false`` makes a
  failure final, ``true`` makes it retryable.

Authentication is the ``x-api-key`` header. The API version is pinned
(:data:`API_VERSION`); the wire format depends on it.

Cancellation: the response is open only inside an ``async with`` in the generator,
so cancelling the consuming task or closing the iterator closes the connection,
which also stops the generation (and its billing) on the server.
"""

import json
import random
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from datetime import datetime
from functools import partial
from typing import Any, Final

import httpx

from atrox.core.clock import Clock
from atrox.core.config import ProviderConfig
from atrox.core.errors import (
    ContextLengthExceeded,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
)
from atrox.core.messages import Message, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.providers.anthropic_stream import MessageAssembler, is_context_length_error
from atrox.providers.anthropic_wire import build_request
from atrox.providers.base import StreamItem, StreamSettings
from atrox.providers.errormap import error_from_status
from atrox.providers.profiles import ModelProfile
from atrox.providers.retry import check_deadline, stream_with_retries
from atrox.providers.sse import LineSplitter, SseDecoder, SseEvent
from atrox.providers.tokens import estimate_request_tokens

__all__ = ["API_VERSION", "DEFAULT_MODEL", "AnthropicProvider", "error_from_response"]

API_VERSION: Final[str] = "2026-10-21"
"""The ``anthropic-version`` this client speaks."""
DEFAULT_MODEL: Final[str] = "claude-opus-5-5"
"""Model requested when the configuration names none (the API requires one)."""
_HTTP_ERROR: Final[int] = 400
_STATUS_TOO_LARGE: Final[int] = 413
_EVENT_STREAM: Final[str] = "text/event-stream"
_SPEND_LIMIT_CODE: Final[str] = "enforced_spend_limit_reached"
_API_SUFFIX: Final[str] = "/v1"


def error_from_response(
    status: int, headers: Mapping[str, str], body: str, now: datetime
) -> ProviderError:
    """Build the typed error for an HTTP error response of the Messages API.

    Args:
        status: The HTTP status code (400 or above).
        headers: The response headers (lower-case names or case-insensitive).
        body: The response body as text.
        now: The current time, for ``retry-after`` dates.
    """
    mapped = error_from_status(status, headers, body, now)
    try:
        payload = json.loads(body)
    except ValueError:
        payload = None
    error = payload.get("error") if isinstance(payload, Mapping) else None
    detail: Mapping[str, Any] = error if isinstance(error, Mapping) else {}
    error_type = str(detail.get("type") or "")
    if status == _STATUS_TOO_LARGE or is_context_length_error(
        error_type, str(detail.get("message") or "")
    ):
        return ContextLengthExceeded(str(mapped), status_code=status)
    details = detail.get("details")
    spend_limit = isinstance(details, Mapping) and details.get("error_code") == _SPEND_LIMIT_CODE
    should_retry = headers.get("x-should-retry", "").strip().lower()
    retryable = isinstance(mapped, RateLimited | ProviderUnavailable)
    if retryable and (spend_limit or should_retry == "false"):
        return ProviderError(str(mapped), status_code=status)
    if not retryable and should_retry == "true" and type(mapped) is ProviderError:
        return ProviderUnavailable(str(mapped), status_code=status)
    return mapped


class AnthropicProvider:
    """A ``Provider`` for the Anthropic Messages API."""

    def __init__(  # noqa: PLR0913 - a composition-root constructor: all dependencies injected
        self,
        client: httpx.AsyncClient,
        config: ProviderConfig,
        profile: ModelProfile,
        clock: Clock,
        *,
        api_key: str | None = None,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        """Create the client.

        Args:
            client: The HTTP client to use. The provider owns it from here on and
                closes it in :meth:`close`.
            config: Server address, model, timeouts, retry count and whether to
                use prompt caching.
            profile: The model profile (thinking control, output limit).
            clock: Time source for backoff sleeps and the total timeout.
            api_key: The API key, already read from the environment by the
                composition root; ``None`` for a gateway that needs none.
            jitter: Returns a number in ``[0, 1)`` for backoff jitter. Defaults to
                a private random generator.
        """
        self._client: Final[httpx.AsyncClient] = client
        self._config: Final[ProviderConfig] = config
        self._profile: Final[ModelProfile] = profile
        self._clock: Final[Clock] = clock
        self._model: Final[str] = config.model or DEFAULT_MODEL
        # Accept the API root with or without its /v1 suffix.
        root = config.base_url.rstrip("/").removesuffix(_API_SUFFIX)
        self._url: Final[str] = root + _API_SUFFIX + "/messages"
        headers = {
            "content-type": "application/json",
            "accept": _EVENT_STREAM,
            "anthropic-version": API_VERSION,
        }
        if api_key:
            headers["x-api-key"] = api_key
        self._headers: Final[Mapping[str, str]] = headers
        self._timeout: Final[httpx.Timeout] = httpx.Timeout(
            connect=config.timeouts.connect_s,
            read=config.timeouts.read_s,
            write=config.timeouts.read_s,
            pool=config.timeouts.connect_s,
        )
        self._jitter: Final[Callable[[], float]] = (
            jitter if jitter is not None else random.Random().random
        )

    @property
    def profile(self) -> ModelProfile:
        """The model profile this client was built with."""
        return self._profile

    @property
    def model(self) -> str:
        """The model id this client requests."""
        return self._model

    def request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: StreamSettings,
    ) -> bytes:
        """Return the exact bytes :meth:`stream` would send for this call."""
        request = build_request(
            messages,
            tools,
            model=self._model,
            profile=self._profile,
            settings=settings,
            prompt_caching=self._config.prompt_caching,
        )
        return canonical_json(request).encode("utf-8")

    async def stream(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        *,
        settings: StreamSettings,
    ) -> AsyncGenerator[StreamItem, None]:
        """Send the conversation and stream the model's response.

        See ``Provider.stream`` for the contract and the errors raised.
        """
        body = self.request_body(messages, tools, settings)
        attempts = stream_with_retries(
            partial(self._attempt, body, tools),
            clock=self._clock,
            max_retries=self._config.max_retries,
            jitter=self._jitter,
        )
        # aclosing: closing this generator early closes the attempt, and with it
        # the HTTP response, now.
        async with aclosing(attempts) as items:
            async for item in items:
                yield item

    def count_tokens(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> int:
        """Estimate the prompt size of a request, in tokens (best effort).

        A local estimate, like the other clients': no request is made. Thinking
        signatures are not counted; the exact numbers come back in ``Usage``.
        """
        return estimate_request_tokens(
            messages, tools, include_reasoning=self._profile.keep_reasoning_in_history
        )

    async def close(self) -> None:
        """Close the HTTP client. Safe to call twice."""
        await self._client.aclose()

    async def _attempt(
        self, body: bytes, tools: Sequence[ToolSpec]
    ) -> AsyncGenerator[StreamItem, None]:
        """Make one request and yield its items; raise typed errors."""
        deadline = self._clock.monotonic() + self._config.timeouts.total_s
        assembler = MessageAssembler(tools)
        try:
            async with (
                self._client.stream(
                    "POST", self._url, content=body, headers=self._headers, timeout=self._timeout
                ) as response,
                aclosing(self._read(response, assembler, deadline)) as items,
            ):
                async for item in items:
                    yield item
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            # Nothing was sent: refused, no such host, no connection in time.
            raise ProviderUnavailable(
                f"model server unreachable ({type(exc).__name__}: {exc})", sent=False
            ) from exc
        except httpx.TimeoutException as exc:
            raise ProviderUnavailable(f"model server timed out ({type(exc).__name__})") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(
                f"model server unreachable or connection lost ({type(exc).__name__}: {exc})"
            ) from exc

    async def _read(
        self, response: httpx.Response, assembler: MessageAssembler, deadline: float
    ) -> AsyncGenerator[StreamItem, None]:
        """Yield the items of an open response, the closing ones included."""
        if response.status_code >= _HTTP_ERROR:
            text = (await response.aread()).decode("utf-8", errors="replace")
            raise error_from_response(
                response.status_code, response.headers, text, self._clock.now()
            )
        if _EVENT_STREAM not in response.headers.get("content-type", _EVENT_STREAM):
            # A gateway that ignored `stream`: one JSON message instead of events.
            text = (await response.aread()).decode("utf-8", errors="replace")
            for item in assembler.accept_message(_payload(text)):
                yield item
            for item in assembler.finish():
                yield item
            return
        lines, decoder = LineSplitter(), SseDecoder()
        async for data in response.aiter_bytes():
            check_deadline(self._clock, deadline, self._config.timeouts.total_s)
            for line in lines.feed(data):
                for item in _items(assembler, decoder.feed(line)):
                    yield item
        for line in (*lines.flush(), ""):  # "" completes a pending event
            for item in _items(assembler, decoder.feed(line)):
                yield item
        for item in assembler.finish():
            yield item


def _items(assembler: MessageAssembler, event: SseEvent | None) -> list[StreamItem]:
    return assembler.accept(_payload(event.data)) if event is not None else []


def _payload(data: str) -> Mapping[str, Any]:
    """Decode the JSON object carried by one event (or one whole response).

    Raises:
        ProviderError: The data is not a JSON object.
    """
    try:
        payload = json.loads(data)
    except ValueError:
        payload = None
    if not isinstance(payload, Mapping):
        raise ProviderError(f"model server sent data that is not a JSON object: {data[:200]!r}")
    return payload
