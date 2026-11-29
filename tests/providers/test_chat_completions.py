"""The Chat Completions client against ``httpx.MockTransport``: no network."""

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import aclosing
from typing import Any

import httpx
import pytest
from provider_fixtures import TOOLS

from atrox.core import (
    ContextLengthExceeded,
    FakeClock,
    Message,
    ProviderConfig,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    TimeoutsConfig,
    ToolCallId,
    Usage,
    UserMessage,
    canonical_json,
)
from atrox.providers import (
    QWEN3,
    ChatCompletionsProvider,
    Finish,
    FinishReason,
    Provider,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    UsageReport,
)
from atrox.providers.retry import backoff_delay

Handler = Callable[[httpx.Request], httpx.Response]
MESSAGES: tuple[Message, ...] = (UserMessage.from_text("hi"),)
SSE_HEADERS = {"content-type": "text/event-stream"}
# Thinking off: with the qwen3 profile and thinking on, content is kept back until
# it is known not to end a think block (see the tests at the end of this file).
PLAIN = StreamSettings(thinking=ThinkingEffort.OFF)


def chunk(finish: str | None = None, **delta: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}


def sse(*chunks: dict[str, Any], done: bool = True) -> bytes:
    lines = [f"data: {json.dumps(item)}\n\n" for item in chunks]
    if done:
        lines.append("data: [DONE]\n\n")
    return "".join(lines).encode()


HELLO = sse(
    chunk(role="assistant", reasoning_content="Think."),
    chunk(content="Hel"),
    chunk(content="lo"),
    chunk(finish="stop"),
    {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}},
)


def ok(body: bytes = HELLO) -> httpx.Response:
    return httpx.Response(200, content=body, headers=SSE_HEADERS)


class Server:
    """A scripted server: one response (or exception) per request, in order."""

    def __init__(self, *responses: httpx.Response | Exception) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        response = self.responses[min(len(self.requests), len(self.responses)) - 1]
        if isinstance(response, Exception):
            raise response
        return response


def make(
    handler: Handler,
    clock: FakeClock,
    *,
    max_retries: int = 3,
    api_key: str | None = None,
    total_s: float = 1800.0,
) -> ChatCompletionsProvider:
    config = ProviderConfig(
        base_url="http://model.test/v1/",
        model="qwen3.8",
        max_retries=max_retries,
        timeouts=TimeoutsConfig(connect_s=1, read_s=2, total_s=total_s),
    )
    counter = iter(range(1, 1000))
    return ChatCompletionsProvider(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        config,
        QWEN3,
        clock,
        api_key=api_key,
        new_call_id=lambda: ToolCallId(f"gen_{next(counter)}"),
        jitter=lambda: 1.0,  # no jitter: the delay is exactly the ceiling
    )


async def collect(
    provider: Provider,
    clock: FakeClock,
    *,
    tools: Sequence[Any] = (),
    settings: StreamSettings | None = None,
) -> list[StreamItem]:
    """Consume a stream while driving the fake clock through any backoff sleeps."""

    async def consume() -> list[StreamItem]:
        stream = provider.stream(MESSAGES, tools, settings=settings or PLAIN)
        return [item async for item in stream]

    task = asyncio.create_task(consume())
    for _ in range(2000):
        if task.done():
            break
        await asyncio.sleep(0)
        due = clock.next_deadline
        if due is not None:
            await clock.run_for(due)  # jump exactly to the end of the backoff sleep
    return await task


async def drain(provider: Provider, seen: list[StreamItem]) -> None:
    """Consume a stream into ``seen``, so a test can check what arrived before an error."""
    async for item in provider.stream(MESSAGES, (), settings=PLAIN):
        seen.append(item)


# --- happy path -----------------------------------------------------------------------


async def test_streams_reasoning_text_usage_and_finish() -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock)
    assert isinstance(provider, Provider)
    assert await collect(provider, clock) == [
        ReasoningDelta("Think."),
        TextDelta("Hel"),
        TextDelta("lo"),
        UsageReport(Usage(input_tokens=9, output_tokens=4)),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()
    await provider.close()


async def test_request_is_canonical_and_deterministic() -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock, api_key="sk-test")
    settings = StreamSettings(thinking=ThinkingEffort.OFF, max_output_tokens=64)
    await collect(provider, clock, tools=TOOLS, settings=settings)
    await collect(provider, clock, tools=TOOLS, settings=settings)
    first, second = server.requests
    assert first.method == "POST"
    assert str(first.url) == "http://model.test/v1/chat/completions"
    assert first.headers["authorization"] == "Bearer sk-test"
    assert first.headers["content-type"] == "application/json"
    assert first.content == second.content
    assert first.content == provider.request_body(MESSAGES, TOOLS, settings)
    body = json.loads(first.content)
    assert first.content.decode() == canonical_json(body)
    assert body["model"] == "qwen3.8"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["reasoning_effort"] == "none"
    assert body["max_tokens"] == 64
    assert [tool["function"]["name"] for tool in body["tools"]] == [spec.name for spec in TOOLS]
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    await provider.close()


async def test_no_api_key_no_authorization_header() -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock)
    await collect(provider, clock)
    assert "authorization" not in server.requests[0].headers
    await provider.close()


async def test_tool_call_stream() -> None:
    clock = FakeClock()
    body = sse(
        chunk(
            tool_calls=[
                {
                    "index": 0,
                    "id": "X1",
                    "type": "function",
                    "function": {"name": "bash", "arguments": ""},
                }
            ]
        ),
        chunk(tool_calls=[{"index": 0, "function": {"arguments": '{"command":'}}]),
        chunk(tool_calls=[{"index": 0, "function": {"arguments": '"ls",}'}}]),
        chunk(finish="tool_calls"),
    )
    provider = make(Server(ok(body)), clock)
    items = await collect(provider, clock, tools=TOOLS)
    (call,) = [item for item in items if isinstance(item, ToolCallComplete)]
    assert call.id == "X1"
    assert call.repaired
    assert call.part.parsed == {"command": "ls"}
    assert call.part.arguments == '{"command":"ls",}'
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_calls")
    await provider.close()


async def test_stream_details_crlf_comments_missing_done_and_unterminated_event() -> None:
    clock = FakeClock()
    raw = (
        b": keep-alive\r\n\r\n"
        b'data: {"choices":[{"delta":{"content":"a"}}]}\r\n\r\n'
        # two chunks in one event, one per data line
        b'data: {"choices":[{"delta":{"content":"b"}}]}\r\n'
        b'data: {"choices":[{"delta":{"content":"c"}}]}\r\n\r\n'
        # last event not terminated by a blank line, and no [DONE]
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}'
    )
    provider = make(Server(ok(raw)), clock)
    assert await collect(provider, clock) == [
        TextDelta("a"),
        TextDelta("b"),
        TextDelta("c"),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()


async def test_server_that_answers_with_one_json_document() -> None:
    clock = FakeClock()
    document = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "whole", "reasoning_content": "hm"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2},
    }
    provider = make(Server(httpx.Response(200, json=document)), clock)
    assert await collect(provider, clock) == [
        ReasoningDelta("hm"),
        TextDelta("whole"),
        UsageReport(Usage(input_tokens=3, output_tokens=2)),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()


async def test_json_error_document_with_status_200() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(200, json={"error": {"message": "model unloaded"}}))
    provider = make(server, clock)
    with pytest.raises(ProviderError, match="model unloaded"):
        await collect(provider, clock)
    assert len(server.requests) == 1
    await provider.close()


async def test_count_tokens_is_an_estimate() -> None:
    provider = make(Server(ok()), FakeClock())
    assert provider.count_tokens(MESSAGES, ()) > 0
    assert provider.count_tokens(MESSAGES, TOOLS) > provider.count_tokens(MESSAGES, ())
    assert provider.profile is QWEN3
    await provider.close()


# --- errors ---------------------------------------------------------------------------

OVERFLOW = (
    '{"error":{"code":400,"message":"request (40052 tokens) exceeds the available context '
    'size (32768 tokens), try increasing it","type":"exceed_context_size_error"}}'
)


async def test_context_length_http_error_is_typed_and_not_retried() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(400, content=OVERFLOW.encode()))
    provider = make(server, clock)
    with pytest.raises(ContextLengthExceeded) as info:
        await collect(provider, clock)
    assert info.value.status_code == 400
    assert len(server.requests) == 1
    await provider.close()


async def test_context_length_error_inside_the_stream() -> None:
    # observed: LM Studio answers 200 and then sends `event: error`
    clock = FakeClock()
    payload = json.dumps(
        {
            "error": {"message": f"Engine protocol predict request returned 400: {OVERFLOW}"},
            "message": f"Engine protocol predict request returned 400: {OVERFLOW}",
        }
    )
    server = Server(ok(f"event: error\ndata: {payload}\n\n".encode()))
    provider = make(server, clock)
    with pytest.raises(ContextLengthExceeded):
        await collect(provider, clock)
    assert len(server.requests) == 1
    await provider.close()


async def test_error_event_without_error_key() -> None:
    clock = FakeClock()
    server = Server(ok(b'event: error\ndata: {"message": "model unloaded"}\n\n'))
    provider = make(server, clock)
    with pytest.raises(ProviderError, match="model unloaded"):
        await collect(provider, clock)
    await provider.close()


async def test_client_errors_are_not_retried() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(401, json={"error": {"message": "bad key"}}))
    provider = make(server, clock)
    with pytest.raises(ProviderError, match="HTTP 401: bad key") as info:
        await collect(provider, clock)
    assert type(info.value) is ProviderError
    assert len(server.requests) == 1
    await provider.close()


async def test_chunk_that_is_not_json() -> None:
    clock = FakeClock()
    provider = make(Server(ok(b"data: <html>oops</html>\n\n")), clock)
    with pytest.raises(ProviderError, match="not JSON"):
        await collect(provider, clock)
    await provider.close()


# --- retries --------------------------------------------------------------------------


async def test_5xx_is_retried_with_exponential_backoff() -> None:
    clock = FakeClock()
    server = Server(
        httpx.Response(503, content=b"loading model"),
        httpx.Response(500),
        httpx.ConnectError("refused"),
        ok(),
    )
    provider = make(server, clock)
    items = await collect(provider, clock)
    assert items[-1] == Finish(FinishReason.STOP, "stop")
    assert len(server.requests) == 4
    assert clock.monotonic() == 0.5 + 1 + 2  # the backoff sleeps, nothing else
    assert [request.content for request in server.requests] == [server.requests[0].content] * 4
    await provider.close()


async def test_retries_are_bounded() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(503, content=b"down"))
    provider = make(server, clock, max_retries=2)
    with pytest.raises(ProviderUnavailable, match="HTTP 503: down") as info:
        await collect(provider, clock)
    assert info.value.status_code == 503
    assert len(server.requests) == 3
    await provider.close()


async def test_no_retries_when_disabled() -> None:
    clock = FakeClock()
    server = Server(httpx.ConnectError("refused"))
    provider = make(server, clock, max_retries=0)
    with pytest.raises(ProviderUnavailable, match="unreachable"):
        await collect(provider, clock)
    assert len(server.requests) == 1
    assert clock.monotonic() == 0
    await provider.close()


async def test_timeouts_are_retried_then_reported() -> None:
    clock = FakeClock()
    server = Server(httpx.ReadTimeout("slow"))
    provider = make(server, clock, max_retries=1)
    with pytest.raises(ProviderUnavailable, match="timed out"):
        await collect(provider, clock)
    assert len(server.requests) == 2
    await provider.close()


@pytest.mark.parametrize(
    ("errors", "sent"),
    [
        ((httpx.ConnectError("refused"), httpx.ConnectError("refused")), False),
        ((httpx.ConnectTimeout("no route"),), False),
        ((httpx.ReadTimeout("slow"),), True),
        # One try reached the server: the call as a whole may have cost something.
        ((httpx.ReadTimeout("slow"), httpx.ConnectError("refused")), True),
        ((httpx.Response(503), httpx.Response(503)), True),
    ],
)
async def test_an_unavailable_server_says_whether_the_request_was_sent(
    errors: tuple[httpx.Response | Exception, ...], sent: bool
) -> None:
    clock = FakeClock()
    server = Server(*errors)
    provider = make(server, clock, max_retries=len(errors) - 1)
    with pytest.raises(ProviderUnavailable) as raised:
        await collect(provider, clock)
    assert raised.value.sent is sent
    await provider.close()


async def test_rate_limit_honours_retry_after() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(429, headers={"retry-after": "7"}), ok())
    provider = make(server, clock)
    await collect(provider, clock)
    assert len(server.requests) == 2
    assert clock.monotonic() == 7.0
    await provider.close()


async def test_rate_limit_is_raised_when_retries_run_out() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(429, headers={"retry-after": "1"}, json={"error": "slow down"}))
    provider = make(server, clock, max_retries=1)
    with pytest.raises(RateLimited) as info:
        await collect(provider, clock)
    assert info.value.retry_after == 1.0
    assert len(server.requests) == 2
    await provider.close()


async def test_backoff_is_capped_and_jittered() -> None:
    down = ProviderUnavailable("down")
    assert [backoff_delay(n, down, 1.0) for n in range(8)] == [0.5, 1, 2, 4, 8, 16, 30, 30]
    assert [backoff_delay(n, down, 0.0) for n in range(3)] == [0.25, 0.5, 1]
    assert backoff_delay(0, RateLimited("slow", retry_after=5), 1.0) == 5
    assert backoff_delay(0, RateLimited("slow", retry_after=100_000), 1.0) == 120
    assert backoff_delay(5, RateLimited("slow", retry_after=1), 1.0) == 16


async def test_default_jitter_stays_within_the_backoff_range() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(503, text="busy"), ok())
    provider = ChatCompletionsProvider(
        httpx.AsyncClient(transport=httpx.MockTransport(server)),
        ProviderConfig(max_retries=1),
        QWEN3,
        clock,
    )
    start = clock.monotonic()
    await collect(provider, clock)
    assert 0.25 <= clock.monotonic() - start <= 0.5
    await provider.close()


class ScriptedBody(httpx.AsyncByteStream):
    """A response body that yields parts, then fails, hangs or advances the clock."""

    def __init__(
        self,
        parts: Sequence[bytes],
        *,
        error: Exception | None = None,
        hang: bool = False,
        clock: FakeClock | None = None,
        step_s: float = 0.0,
    ) -> None:
        self.parts = parts
        self.error = error
        self.hang = hang
        self.clock = clock
        self.step_s = step_s
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            if self.clock is not None:
                self.clock.advance(self.step_s)
            yield part
        if self.error is not None:
            raise self.error
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed.set()


async def test_no_retry_once_output_has_been_streamed() -> None:
    clock = FakeClock()
    body = ScriptedBody([sse(chunk(content="partial"), done=False)], error=httpx.ReadError("reset"))
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS))
    provider = make(server, clock)
    seen: list[StreamItem] = []
    with pytest.raises(ProviderUnavailable, match="connection lost"):
        await drain(provider, seen)
    assert seen == [TextDelta("partial")]
    assert len(server.requests) == 1
    assert body.closed.is_set()
    await provider.close()


async def test_stream_cut_before_any_output_is_retried() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(200, content=b"", headers=SSE_HEADERS), ok())
    provider = make(server, clock)
    items = await collect(provider, clock)
    assert items[-1] == Finish(FinishReason.STOP, "stop")
    assert len(server.requests) == 2
    await provider.close()


async def test_total_timeout_is_checked_between_chunks() -> None:
    clock = FakeClock()
    parts = [sse(chunk(content=str(n)), done=False) for n in range(10)]
    body = ScriptedBody(parts, clock=clock, step_s=4.0)
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS))
    provider = make(server, clock, total_s=10.0)
    seen: list[StreamItem] = []
    with pytest.raises(ProviderUnavailable, match="total timeout of 10 s"):
        await drain(provider, seen)
    assert seen == [TextDelta("0"), TextDelta("1")]
    assert body.closed.is_set()
    await provider.close()


# --- cancellation ---------------------------------------------------------------------


async def test_cancelling_the_consumer_closes_the_response() -> None:
    clock = FakeClock()
    body = ScriptedBody([sse(chunk(content="first"), done=False)], hang=True)
    provider = make(Server(httpx.Response(200, stream=body, headers=SSE_HEADERS)), clock)
    got_first = asyncio.Event()

    async def consume() -> None:
        async for _ in provider.stream(MESSAGES, (), settings=PLAIN):
            got_first.set()

    task = asyncio.create_task(consume())
    await asyncio.wait_for(got_first.wait(), timeout=5)
    assert not body.closed.is_set()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert body.closed.is_set()
    await provider.close()


async def test_closing_the_iterator_early_closes_the_response() -> None:
    clock = FakeClock()
    body = ScriptedBody([sse(chunk(content="first"), done=False)], hang=True)
    provider = make(Server(httpx.Response(200, stream=body, headers=SSE_HEADERS)), clock)
    stream = provider.stream(MESSAGES, (), settings=PLAIN)
    async with aclosing(stream) as items:
        async for item in items:
            assert item == TextDelta("first")
            break
    assert body.closed.is_set()
    await provider.close()


async def test_cancelling_during_backoff_stops_retrying() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(503))
    provider = make(server, clock)

    async def consume() -> None:
        async for _ in provider.stream(MESSAGES, (), settings=PLAIN):
            pass

    task = asyncio.create_task(consume())
    for _ in range(50):
        await asyncio.sleep(0)
    assert clock.pending_sleepers == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(server.requests) == 1
    await provider.close()


# --- content that starts inside a think block the prompt opened ----------------------

THINKING = StreamSettings(thinking=ThinkingEffort.LOW)
UNOPENED = sse(
    chunk(content="The user greets"),
    chunk(content=" me.\n</thi"),
    chunk(content="nk>\n\nHel"),
    chunk(content="lo!"),
    chunk(finish="stop"),
)


async def test_content_with_only_a_closing_think_tag_is_split() -> None:
    clock = FakeClock()
    provider = make(Server(ok(UNOPENED)), clock)
    assert await collect(provider, clock, settings=THINKING) == [
        ReasoningDelta("The user greets me.\n"),
        TextDelta("Hel"),
        TextDelta("lo!"),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()


async def test_closing_think_tag_is_text_when_thinking_is_off() -> None:
    clock = FakeClock()
    provider = make(Server(ok(UNOPENED)), clock)
    items = await collect(provider, clock, settings=PLAIN)
    assert not any(isinstance(item, ReasoningDelta) for item in items)
    assert items[0] == TextDelta("The user greets")
    await provider.close()


async def test_answer_without_any_think_tag_is_released_at_the_end() -> None:
    clock = FakeClock()
    body = sse(chunk(content="Just "), chunk(content="an answer."), chunk(finish="stop"))
    provider = make(Server(ok(body)), clock)
    assert await collect(provider, clock, settings=THINKING) == [
        TextDelta("Just an answer."),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()


async def test_content_streams_at_once_when_the_server_splits_reasoning() -> None:
    clock = FakeClock()
    provider = make(Server(ok(HELLO)), clock)
    items = await collect(provider, clock, settings=THINKING)
    assert items[:3] == [ReasoningDelta("Think."), TextDelta("Hel"), TextDelta("lo")]
    await provider.close()


# --- review of PR 36 ------------------------------------------------------------------


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
async def test_unicode_line_separators_in_model_output_do_not_break_a_chunk(separator: str) -> None:
    clock = FakeClock()
    text = f"a{separator}b"
    # sent raw, as llama.cpp and LM Studio write non-ASCII text
    raw = "".join(
        f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        for item in (chunk(content=text), chunk(finish="stop"))
    )
    provider = make(Server(ok(raw.encode() + b"data: [DONE]\n\n")), clock)
    assert await collect(provider, clock) == [TextDelta(text), Finish(FinishReason.STOP, "stop")]
    await provider.close()


async def test_bytes_split_inside_a_character_and_a_leading_byte_order_mark() -> None:
    clock = FakeClock()
    raw = b"\xef\xbb\xbf" + sse(chunk(content="h\xe9"), chunk(finish="stop"))
    raw = raw.replace(b"h\\u00e9", "h\xe9".encode())
    cut = raw.index("\xe9".encode()) + 1  # between the two bytes of the character
    body = ScriptedBody([raw[:cut], raw[cut:]])
    provider = make(Server(httpx.Response(200, stream=body, headers=SSE_HEADERS)), clock)
    assert await collect(provider, clock) == [
        TextDelta("h\xe9"),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()


async def test_total_timeout_is_not_retried() -> None:
    clock = FakeClock()
    body = ScriptedBody([b": keep-alive\n\n"] * 5, clock=clock, step_s=4.0)
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS))
    provider = make(server, clock, total_s=10.0)
    with pytest.raises(ProviderUnavailable, match="total timeout"):
        await collect(provider, clock)
    assert len(server.requests) == 1
    await provider.close()


async def test_a_server_seen_to_split_reasoning_is_not_waited_on_again() -> None:
    clock = FakeClock()
    plain = sse(chunk(content="Just "), chunk(content="an answer."), chunk(finish="stop"))
    server = Server(ok(HELLO), ok(plain))
    provider = make(server, clock)
    await collect(provider, clock, settings=THINKING)
    # a turn without reasoning on the same server streams normally
    assert await collect(provider, clock, settings=THINKING) == [
        TextDelta("Just "),
        TextDelta("an answer."),
        Finish(FinishReason.STOP, "stop"),
    ]
    await provider.close()
