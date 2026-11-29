"""OpenAI Chat Completions client (LM Studio, llama-server, vLLM, OpenRouter, OpenAI).

One streaming ``POST {base_url}/chat/completions`` per call. The pieces are pure
and live in their own modules; this module adds the I/O:

* the request body comes from ``wire.build_request`` and is serialised with
  ``canonical_json``, so equal input gives byte-identical requests;
* the response is read as Server-Sent Events (``sse``) and turned into stream
  items by ``assembly.ResponseAssembler``;
* failures are mapped to typed errors by ``errormap``.

Retries: connection failures, timeouts, 408, 429 and 5xx are retried with
exponential backoff and jitter (a 429's ``Retry-After`` is honoured), sleeping on
the injected ``Clock``. A call is only retried while nothing has been yielded: once
the model's output has started to reach the caller, a failure is raised.

Timeouts come from configuration: ``connect_s`` for the connection, ``read_s`` for
the silence between two chunks (this covers prompt processing), ``total_s`` for
the whole attempt, checked between chunks. An attempt that used up ``total_s`` is
not retried.

Cancellation: the response is open only inside an ``async with`` in the generator,
so cancelling the consuming task or closing the iterator closes the connection,
which is also what makes a local server stop generating.
"""

import json
import random
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import aclosing
from typing import Any, Final

import httpx

from atrox.core.clock import Clock
from atrox.core.config import ProviderConfig
from atrox.core.errors import ProviderError, ProviderUnavailable, RateLimited
from atrox.core.ids import IdGenerator, ToolCallId
from atrox.core.messages import Message, ToolSpec
from atrox.core.serialization import canonical_json
from atrox.providers.assembly import ResponseAssembler
from atrox.providers.base import StreamItem, StreamSettings, ThinkingEffort
from atrox.providers.errormap import error_from_status
from atrox.providers.profiles import ModelProfile
from atrox.providers.sse import LineSplitter, SseDecoder, SseEvent
from atrox.providers.tokens import estimate_request_tokens
from atrox.providers.wire import build_request

__all__ = ["BACKOFF_BASE_S", "BACKOFF_CAP_S", "MAX_RETRY_AFTER_S", "ChatCompletionsProvider"]

BACKOFF_BASE_S: Final[float] = 0.5
"""Backoff before the first retry, before jitter; doubles with every retry."""
BACKOFF_CAP_S: Final[float] = 30.0
"""Largest backoff, before jitter."""
MAX_RETRY_AFTER_S: Final[float] = 120.0
"""Longest wait a server's ``Retry-After`` can impose."""
_DONE: Final[str] = "[DONE]"
_HTTP_ERROR: Final[int] = 400
_EVENT_STREAM: Final[str] = "text/event-stream"


class _TotalTimeoutError(ProviderUnavailable):
    """The whole-call time limit passed; never retried (the budget is spent)."""


class ChatCompletionsProvider:
    """A ``Provider`` for any server that speaks OpenAI Chat Completions."""

    def __init__(  # noqa: PLR0913 - a composition-root constructor: all dependencies injected
        self,
        client: httpx.AsyncClient,
        config: ProviderConfig,
        profile: ModelProfile,
        clock: Clock,
        *,
        api_key: str | None = None,
        new_call_id: Callable[[], ToolCallId] | None = None,
        jitter: Callable[[], float] | None = None,
    ) -> None:
        """Create the client.

        Args:
            client: The HTTP client to use. The provider owns it from here on and
                closes it in :meth:`close`.
            config: Server address, model, timeouts and retry count.
            profile: The model profile (sampling, thinking, repair formats).
            clock: Time source for backoff sleeps and the total timeout.
            api_key: Bearer token, already read from the environment by the
                composition root; ``None`` for servers that need none.
            new_call_id: Makes ids for tool calls the server gave none. Defaults
                to a private ``IdGenerator``.
            jitter: Returns a number in ``[0, 1)`` for backoff jitter. Defaults to
                a private random generator.
        """
        self._client: Final[httpx.AsyncClient] = client
        self._config: Final[ProviderConfig] = config
        self._profile: Final[ModelProfile] = profile
        self._clock: Final[Clock] = clock
        self._url: Final[str] = config.base_url.rstrip("/") + "/chat/completions"
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        if api_key:
            headers["authorization"] = f"Bearer {api_key}"
        self._headers: Final[Mapping[str, str]] = headers
        self._timeout: Final[httpx.Timeout] = httpx.Timeout(
            connect=config.timeouts.connect_s,
            read=config.timeouts.read_s,
            write=config.timeouts.read_s,
            pool=config.timeouts.connect_s,
        )
        self._new_call_id: Final[Callable[[], ToolCallId]] = (
            new_call_id if new_call_id is not None else IdGenerator().tool_call_id
        )
        # Learned from the server: responses that carried reasoning_content.
        self._reasoning_channel_responses = 0
        self._jitter: Final[Callable[[], float]] = (
            jitter if jitter is not None else random.Random().random
        )

    @property
    def profile(self) -> ModelProfile:
        """The model profile this client was built with."""
        return self._profile

    def request_body(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        settings: StreamSettings,
    ) -> bytes:
        """Return the exact bytes :meth:`stream` would send for this call."""
        request = build_request(
            messages, tools, model=self._config.model, profile=self._profile, settings=settings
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
        effort = settings.thinking or self._profile.default_thinking
        unopened_think = (
            self._profile.think_opened_in_prompt
            and effort is not ThinkingEffort.OFF
            # A server seen to send reasoning on its own channel does not leave a
            # lone </think> in the content: nothing to wait for.
            and self._reasoning_channel_responses == 0
        )
        attempt = 0
        while True:
            started = False
            try:
                # aclosing: when the caller closes this generator early, the inner
                # one (which holds the HTTP response) must be closed with it, now.
                async with aclosing(self._attempt(body, tools, unopened_think)) as items:
                    async for item in items:
                        started = True
                        yield item
                return
            except (RateLimited, ProviderUnavailable) as exc:
                out_of_time = isinstance(exc, _TotalTimeoutError)
                if started or out_of_time or attempt >= self._config.max_retries:
                    raise
                delay = self._backoff(attempt, exc)
            attempt += 1
            await self._clock.sleep(delay)

    def count_tokens(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> int:
        """Estimate the prompt size of a request, in tokens (best effort)."""
        return estimate_request_tokens(
            messages, tools, include_reasoning=self._profile.keep_reasoning_in_history
        )

    async def close(self) -> None:
        """Close the HTTP client. Safe to call twice."""
        await self._client.aclose()

    def _backoff(self, attempt: int, error: ProviderError) -> float:
        """Seconds to wait before retry number ``attempt`` (0-based)."""
        ceiling = min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2.0**attempt)
        delay = ceiling * (0.5 + 0.5 * self._jitter())
        if isinstance(error, RateLimited) and error.retry_after is not None:
            delay = max(delay, min(error.retry_after, MAX_RETRY_AFTER_S))
        return delay

    def _check_deadline(self, deadline: float) -> None:
        if self._clock.monotonic() > deadline:
            raise _TotalTimeoutError(
                f"model call exceeded the total timeout of {self._config.timeouts.total_s:g} s"
            )

    async def _attempt(
        self, body: bytes, tools: Sequence[ToolSpec], unopened_think: bool
    ) -> AsyncGenerator[StreamItem, None]:
        """Make one request and yield its items; raise typed errors."""
        deadline = self._clock.monotonic() + self._config.timeouts.total_s
        assembler = ResponseAssembler(
            tools,
            self._profile.leaked_call_formats,
            self._new_call_id,
            content_may_start_in_think=unopened_think,
        )
        try:
            async with (
                self._client.stream(
                    "POST", self._url, content=body, headers=self._headers, timeout=self._timeout
                ) as response,
                aclosing(self._read(response, assembler, deadline)) as items,
            ):
                async for item in items:
                    yield item
        except httpx.TimeoutException as exc:
            raise ProviderUnavailable(f"model server timed out ({type(exc).__name__})") from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailable(
                f"model server unreachable or connection lost ({type(exc).__name__}: {exc})"
            ) from exc
        finally:
            if assembler.saw_reasoning_channel:
                self._reasoning_channel_responses += 1

    async def _read(
        self, response: httpx.Response, assembler: ResponseAssembler, deadline: float
    ) -> AsyncGenerator[StreamItem, None]:
        """Yield the items of an open response, the closing ones included."""
        if response.status_code >= _HTTP_ERROR:
            text = (await response.aread()).decode("utf-8", errors="replace")
            raise error_from_status(response.status_code, response.headers, text, self._clock.now())
        if _EVENT_STREAM not in response.headers.get("content-type", _EVENT_STREAM):
            # The server ignored `stream`: one JSON document instead of events.
            text = (await response.aread()).decode("utf-8", errors="replace")
            for item in _items(assembler, SseEvent("message", text)):
                yield item
            for item in assembler.finish(done=True):
                yield item
            return
        reader = _EventReader(assembler)
        async for data in response.aiter_bytes():
            self._check_deadline(deadline)
            for item in reader.feed(data):
                yield item
            if reader.done:
                break
        for item in reader.finish():
            yield item


class _EventReader:
    """Turns the bytes of an event stream into stream items."""

    def __init__(self, assembler: ResponseAssembler) -> None:
        self._assembler: Final[ResponseAssembler] = assembler
        self._lines: Final[LineSplitter] = LineSplitter()
        self._decoder: Final[SseDecoder] = SseDecoder()
        self.done = False  # the server's end-of-stream marker was read

    def feed(self, data: bytes) -> list[StreamItem]:
        """Take the next bytes of the response body."""
        return self._take(self._lines.feed(data))

    def finish(self) -> list[StreamItem]:
        """Take what is left unterminated, then close the response."""
        items = self._take([*self._lines.flush(), ""])  # "" completes a pending event
        return items + self._assembler.finish(done=self.done)

    def _take(self, lines: Sequence[str]) -> list[StreamItem]:
        items: list[StreamItem] = []
        for line in lines:
            if self.done:
                break
            event = self._decoder.feed(line)
            if event is None:
                continue
            if event.data.strip() == _DONE:
                self.done = True
            else:
                items.extend(_items(self._assembler, event))
        return items


def _items(assembler: ResponseAssembler, event: SseEvent) -> list[StreamItem]:
    return [item for chunk in _chunks(event) for item in assembler.accept(chunk)]


def _chunks(event: SseEvent) -> list[Mapping[str, Any]]:
    """Decode the JSON object(s) carried by one event.

    Raises:
        ProviderError: The data is not JSON.
    """
    try:
        payloads = [json.loads(event.data)]
    except ValueError:
        # Some servers put several chunks in one event, one per data line.
        try:
            payloads = [json.loads(line) for line in event.data.splitlines() if line.strip()]
        except ValueError as exc:
            raise ProviderError(
                f"model server sent a stream chunk that is not JSON: {event.data[:200]!r}"
            ) from exc
    chunks = [payload for payload in payloads if isinstance(payload, Mapping)]
    if event.event == "error" and not any(chunk.get("error") for chunk in chunks):
        chunks = [{"error": chunk} for chunk in chunks] or [{"error": event.data}]
    return chunks
