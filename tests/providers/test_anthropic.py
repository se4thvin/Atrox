"""The Anthropic client against ``httpx.MockTransport``: no network."""

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from anthropic_fixtures import (
    MESSAGE_STOP,
    block_delta,
    block_start,
    error_event,
    message_delta,
    message_start,
    sse,
    text_block,
    thinking_block,
    to_message,
    tool_block,
)
from provider_fixtures import TOOLS

from atrox.core import (
    ConfigError,
    ContextLengthExceeded,
    FakeClock,
    Message,
    ProviderConfig,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ReasoningPart,
    SystemMessage,
    TimeoutsConfig,
    ToolMessage,
    Usage,
    UserMessage,
    canonical_json,
)
from atrox.providers import (
    CLAUDE,
    CLAUDE_BETWEEN_TOOLS,
    CLAUDE_LEGACY,
    CLAUDE_SWITCHABLE,
    GENERIC,
    QWEN3,
    AnthropicProvider,
    ChatCompletionsProvider,
    Finish,
    FinishReason,
    Provider,
    ReasoningComplete,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    UsageReport,
    build_provider,
)
from atrox.providers.anthropic import API_VERSION, DEFAULT_MODEL, error_from_response

MESSAGES: tuple[Message, ...] = (
    SystemMessage.from_text("You are ATROX."),
    UserMessage.from_text("hi"),
)
SSE_HEADERS = {"content-type": "text/event-stream"}
SETTINGS = StreamSettings()
NOW = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
HELLO = sse(
    [
        message_start(input_tokens=9, output_tokens=1),
        *thinking_block(0, "sig-1", "Think."),
        *text_block(1, "Hel", "lo"),
        message_delta("end_turn", output_tokens=4),
        MESSAGE_STOP,
    ]
)
HELLO_ITEMS: list[StreamItem] = [
    ReasoningDelta("Think."),
    ReasoningComplete(ReasoningPart(text="Think.", signature="sig-1")),
    TextDelta("Hel"),
    TextDelta("lo"),
    UsageReport(Usage(input_tokens=9, output_tokens=4)),
    Finish(FinishReason.STOP, "end_turn"),
]


def ok(body: bytes = HELLO) -> httpx.Response:
    return httpx.Response(200, content=body, headers=SSE_HEADERS)


def api_error(
    status: int, kind: str, message: str, *, headers: dict[str, str] | None = None, **details: Any
) -> httpx.Response:
    error: dict[str, Any] = {"type": kind, "message": message}
    if details:
        error["details"] = details
    payload = {"type": "error", "error": error, "request_id": "req_01"}
    return httpx.Response(status, json=payload, headers=headers)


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


class ScriptedBody(httpx.AsyncByteStream):
    """A response body that yields parts, then fails or hangs."""

    def __init__(
        self, parts: Sequence[bytes], *, error: Exception | None = None, hang: bool = False
    ) -> None:
        self.parts = parts
        self.error = error
        self.hang = hang
        self.closed = asyncio.Event()

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            yield part
        if self.error is not None:
            raise self.error
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed.set()


def make(  # noqa: PLR0913 - one keyword per thing a test varies
    server: Server,
    clock: FakeClock,
    *,
    max_retries: int = 3,
    api_key: str | None = "sk-test",
    prompt_caching: bool = False,
    base_url: str = "https://claude.test",
) -> AnthropicProvider:
    config = ProviderConfig(
        kind="anthropic",
        base_url=base_url,
        model="claude-opus-5-5",
        max_retries=max_retries,
        prompt_caching=prompt_caching,
        timeouts=TimeoutsConfig(connect_s=1, read_s=2, total_s=1800),
    )
    return AnthropicProvider(
        httpx.AsyncClient(transport=httpx.MockTransport(server)),
        config,
        CLAUDE,
        clock,
        api_key=api_key,
        jitter=lambda: 1.0,  # no jitter: the delay is exactly the ceiling
    )


async def collect(
    provider: Provider,
    clock: FakeClock,
    *,
    messages: Sequence[Message] = MESSAGES,
    tools: Sequence[Any] = (),
    settings: StreamSettings = SETTINGS,
) -> list[StreamItem]:
    """Consume a stream while driving the fake clock through any backoff sleeps."""

    async def consume() -> list[StreamItem]:
        return [item async for item in provider.stream(messages, tools, settings=settings)]

    task = asyncio.create_task(consume())
    for _ in range(2000):
        if task.done():
            break
        await asyncio.sleep(0)
        due = clock.next_deadline
        if due is not None:
            await clock.run_for(due)
    return await task


async def drain(provider: Provider, seen: list[StreamItem]) -> None:
    async for item in provider.stream(MESSAGES, (), settings=SETTINGS):
        seen.append(item)


# --- request --------------------------------------------------------------------------


async def test_streams_reasoning_text_usage_and_finish() -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock)
    assert isinstance(provider, Provider)
    assert await collect(provider, clock) == HELLO_ITEMS
    await provider.close()
    await provider.close()  # safe to call twice


async def test_request_url_headers_and_canonical_body() -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock)
    settings = StreamSettings(thinking=ThinkingEffort.HIGH, max_output_tokens=1000)
    await collect(provider, clock, tools=TOOLS, settings=settings)
    (request,) = server.requests
    assert str(request.url) == "https://claude.test/v1/messages"
    assert request.headers["x-api-key"] == "sk-test"
    assert request.headers["anthropic-version"] == API_VERSION == "2026-10-21"
    assert request.headers["content-type"] == "application/json"
    assert "authorization" not in request.headers
    assert request.content == provider.request_body(MESSAGES, TOOLS, settings)
    body = json.loads(request.content)
    assert request.content.decode() == canonical_json(body)
    assert body["model"] == provider.model == "claude-opus-5-5"
    assert body["max_tokens"] == 1000
    assert body["stream"] is True
    assert body["system"] == [{"type": "text", "text": "You are ATROX."}]
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert [tool["name"] for tool in body["tools"]] == [spec.name for spec in TOOLS]
    await provider.close()


@pytest.mark.parametrize(
    "base_url", ["https://gw.test", "https://gw.test/", "https://gw.test/v1", "https://gw.test/v1/"]
)
async def test_base_url_with_or_without_the_version_suffix(base_url: str) -> None:
    clock = FakeClock()
    server = Server(ok())
    provider = make(server, clock, base_url=base_url, api_key=None)
    await collect(provider, clock)
    assert str(server.requests[0].url) == "https://gw.test/v1/messages"
    assert "x-api-key" not in server.requests[0].headers
    await provider.close()


async def test_prompt_caching_is_a_provider_setting_and_only_adds_markers() -> None:
    clock = FakeClock()
    plain, cached = Server(ok()), Server(ok())
    off = make(plain, clock)
    on = make(cached, clock, prompt_caching=True)
    assert await collect(off, clock, tools=TOOLS) == await collect(on, clock, tools=TOOLS)
    without = json.loads(plain.requests[0].content)
    with_markers = json.loads(cached.requests[0].content)
    assert b"cache_control" not in plain.requests[0].content
    marker = {"cache_control": {"type": "ephemeral"}}
    assert with_markers["system"] == [without["system"][0] | marker]
    assert with_markers["tools"] == [*without["tools"][:-1], without["tools"][-1] | marker]
    assert with_markers["messages"][0]["content"] == [without["messages"][0]["content"][0] | marker]
    assert {k: v for k, v in with_markers.items() if k not in ("system", "tools", "messages")} == {
        k: v for k, v in without.items() if k not in ("system", "tools", "messages")
    }
    await off.close()
    await on.close()


async def test_tool_loop_round_trip_sends_thinking_back_unchanged() -> None:
    clock = FakeClock()
    first = sse(
        [
            message_start(),
            *thinking_block(0, "sig-plan", "Check the weather."),
            *tool_block(1, "toolu_01", "get_weather", '{"city": ', '"Oslo"}'),
            message_delta("tool_use", output_tokens=30),
            MESSAGE_STOP,
        ]
    )
    server = Server(ok(first), ok())
    provider = make(server, clock)
    items = await collect(provider, clock, tools=TOOLS)
    (call,) = [item for item in items if isinstance(item, ToolCallComplete)]
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_use")
    history = (*MESSAGES, to_message(items), ToolMessage.from_text(call.id, "4 C, rain"))
    await collect(provider, clock, messages=history, tools=TOOLS)
    sent = json.loads(server.requests[1].content)["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Check the weather.", "signature": "sig-plan"},
            {
                "type": "tool_use",
                "id": "toolu_01",
                "name": "get_weather",
                "input": {"city": "Oslo"},
            },
        ],
    }
    assert sent[2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "4 C, rain"}],
    }
    # The first turn is replayed byte for byte in front of the new messages.
    assert sent[0] == json.loads(server.requests[0].content)["messages"][0]
    await provider.close()


async def test_count_tokens_is_a_local_estimate() -> None:
    server = Server(ok())
    provider = make(server, FakeClock())
    assert 0 < provider.count_tokens(MESSAGES, ()) < provider.count_tokens(MESSAGES, TOOLS)
    assert server.requests == []
    assert provider.profile is CLAUDE
    await provider.close()


# --- response details -----------------------------------------------------------------


async def test_stream_split_at_arbitrary_bytes_with_crlf_and_comments() -> None:
    clock = FakeClock()
    raw = b": keep-alive\r\n\r\n" + HELLO.replace(b"\n", b"\r\n")
    parts = [raw[index : index + 7] for index in range(0, len(raw), 7)]
    server = Server(httpx.Response(200, stream=ScriptedBody(parts), headers=SSE_HEADERS))
    provider = make(server, clock)
    assert await collect(provider, clock) == HELLO_ITEMS
    await provider.close()


async def test_gateway_that_answers_with_one_json_message() -> None:
    clock = FakeClock()
    message = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }
    provider = make(Server(httpx.Response(200, json=message)), clock)
    assert await collect(provider, clock) == [
        TextDelta("Hello"),
        UsageReport(Usage(input_tokens=9, output_tokens=4)),
        Finish(FinishReason.STOP, "end_turn"),
    ]
    await provider.close()


async def test_event_that_is_not_a_json_object() -> None:
    clock = FakeClock()
    server = Server(httpx.Response(200, content=b"data: <html>\n\n", headers=SSE_HEADERS))
    provider = make(server, clock)
    with pytest.raises(ProviderError, match="not a JSON object"):
        await collect(provider, clock)
    assert len(server.requests) == 1
    await provider.close()


# --- errors ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("response", "expected", "status"),
    [
        (api_error(400, "invalid_request_error", "max_tokens: too large"), ProviderError, 400),
        (api_error(401, "authentication_error", "invalid x-api-key"), ProviderError, 401),
        (api_error(403, "permission_error", "not allowed"), ProviderError, 403),
        (api_error(404, "not_found_error", "model: claude-x"), ProviderError, 404),
        (
            api_error(400, "invalid_request_error", "prompt is too long: 1200000 tokens > 1000000"),
            ContextLengthExceeded,
            400,
        ),
        (
            api_error(
                400,
                "invalid_request_error",
                "input length and `max_tokens` exceed context limit: 990000 + 64000 > 1000000",
            ),
            ContextLengthExceeded,
            400,
        ),
        (api_error(413, "request_too_large", "Request too large"), ContextLengthExceeded, 413),
        (httpx.Response(413, text="<html>cloudflare</html>"), ContextLengthExceeded, 413),
        # A spend limit is a 429 that waiting does not fix.
        (
            api_error(
                429,
                "rate_limit_error",
                "You have reached your API usage limits",
                error_code="enforced_spend_limit_reached",
            ),
            ProviderError,
            429,
        ),
        # The server says retrying is pointless.
        (
            api_error(500, "api_error", "Internal error", headers={"x-should-retry": "false"}),
            ProviderError,
            500,
        ),
    ],
)
async def test_final_http_errors_are_typed_and_not_retried(
    response: httpx.Response, expected: type[ProviderError], status: int
) -> None:
    clock = FakeClock()
    server = Server(response)
    provider = make(server, clock)
    with pytest.raises(ProviderError) as caught:
        await collect(provider, clock)
    assert type(caught.value) is expected
    assert caught.value.status_code == status
    assert len(server.requests) == 1
    await provider.close()


async def test_overloaded_529_is_retried_with_exponential_backoff() -> None:
    clock = FakeClock()
    overloaded = api_error(529, "overloaded_error", "Overloaded")
    server = Server(overloaded, overloaded, api_error(500, "api_error", "Internal"), ok())
    provider = make(server, clock)
    start = clock.monotonic()
    assert await collect(provider, clock) == HELLO_ITEMS
    assert len(server.requests) == 4
    assert clock.monotonic() - start == pytest.approx(0.5 + 1.0 + 2.0)
    assert len({request.content for request in server.requests}) == 1
    await provider.close()


async def test_overloaded_is_reported_when_retries_run_out() -> None:
    clock = FakeClock()
    server = Server(api_error(529, "overloaded_error", "Overloaded"))
    provider = make(server, clock, max_retries=2)
    with pytest.raises(ProviderUnavailable, match="Overloaded") as caught:
        await collect(provider, clock)
    assert caught.value.status_code == 529
    assert len(server.requests) == 3
    await provider.close()


async def test_rate_limit_honours_retry_after() -> None:
    clock = FakeClock()
    limited = api_error(429, "rate_limit_error", "Slow down", headers={"retry-after": "7"})
    server = Server(limited, ok())
    provider = make(server, clock)
    start = clock.monotonic()
    assert await collect(provider, clock) == HELLO_ITEMS
    assert clock.monotonic() - start == pytest.approx(7.0)
    await provider.close()


async def test_rate_limit_is_raised_with_its_hint_when_retries_are_off() -> None:
    clock = FakeClock()
    limited = api_error(429, "rate_limit_error", "Slow down", headers={"retry-after": "7"})
    provider = make(Server(limited), clock, max_retries=0)
    with pytest.raises(RateLimited) as caught:
        await collect(provider, clock)
    assert caught.value.retry_after == 7.0
    await provider.close()


async def test_connection_failures_and_timeouts_are_retried() -> None:
    clock = FakeClock()
    server = Server(httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), ok())
    provider = make(server, clock)
    assert await collect(provider, clock) == HELLO_ITEMS
    assert len(server.requests) == 3
    await provider.close()


def test_should_retry_header_can_make_a_failure_retryable() -> None:
    body = '{"type":"error","error":{"type":"conflict_error","message":"busy"}}'
    assert type(error_from_response(409, {}, body, NOW)) is ProviderError
    retry = error_from_response(409, {"x-should-retry": "true"}, body, NOW)
    assert type(retry) is ProviderUnavailable
    # It never turns a prompt that is too long into something to retry.
    too_long = (
        '{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long"}}'
    )
    assert type(error_from_response(400, {"x-should-retry": "true"}, too_long, NOW)) is (
        ContextLengthExceeded
    )
    limited = error_from_response(429, {"x-should-retry": "false", "retry-after": "3"}, body, NOW)
    assert type(limited) is ProviderError


async def test_error_event_before_any_output_is_retried() -> None:
    clock = FakeClock()
    overloaded = sse([message_start(), error_event("overloaded_error", "Overloaded")])
    server = Server(ok(overloaded), ok())
    provider = make(server, clock)
    assert await collect(provider, clock) == HELLO_ITEMS
    assert len(server.requests) == 2
    await provider.close()


async def test_error_event_after_output_is_raised_not_retried() -> None:
    clock = FakeClock()
    broken = sse(
        [
            message_start(),
            block_start(0, "text", text=""),
            block_delta(0, "text_delta", text="partial"),
            error_event("overloaded_error", "Overloaded"),
        ]
    )
    server = Server(ok(broken), ok())
    provider = make(server, clock)
    seen: list[StreamItem] = []
    with pytest.raises(ProviderUnavailable, match="overloaded_error"):
        await drain(provider, seen)
    assert seen == [TextDelta("partial")]
    assert len(server.requests) == 1
    await provider.close()


async def test_context_length_error_inside_the_stream_is_not_retried() -> None:
    clock = FakeClock()
    too_long = sse([error_event("invalid_request_error", "prompt is too long: 1200000 tokens")])
    server = Server(ok(too_long), ok())
    provider = make(server, clock)
    with pytest.raises(ContextLengthExceeded):
        await collect(provider, clock)
    assert len(server.requests) == 1
    await provider.close()


async def test_stream_cut_before_any_output_is_retried() -> None:
    clock = FakeClock()
    server = Server(ok(sse([message_start()])), ok())
    provider = make(server, clock)
    assert await collect(provider, clock) == HELLO_ITEMS
    assert len(server.requests) == 2
    await provider.close()


async def test_connection_lost_after_output_is_raised_and_the_response_closed() -> None:
    clock = FakeClock()
    part = sse(
        [message_start(), block_start(0, "text", text=""), block_delta(0, "text_delta", text="a")]
    )
    body = ScriptedBody([part], error=httpx.ReadError("reset"))
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS), ok())
    provider = make(server, clock)
    seen: list[StreamItem] = []
    with pytest.raises(ProviderUnavailable, match="connection lost"):
        await drain(provider, seen)
    assert seen == [TextDelta("a")]
    assert len(server.requests) == 1
    assert body.closed.is_set()
    await provider.close()


# --- cancellation ---------------------------------------------------------------------

FIRST = sse(
    [message_start(), block_start(0, "text", text=""), block_delta(0, "text_delta", text="first")]
)


async def test_cancelling_the_consumer_closes_the_response() -> None:
    body = ScriptedBody([FIRST], hang=True)
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS))
    provider = make(server, FakeClock())
    got_first = asyncio.Event()

    async def consume() -> None:
        async for _ in provider.stream(MESSAGES, (), settings=SETTINGS):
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
    body = ScriptedBody([FIRST], hang=True)
    server = Server(httpx.Response(200, stream=body, headers=SSE_HEADERS))
    provider = make(server, FakeClock())
    async with aclosing(provider.stream(MESSAGES, (), settings=SETTINGS)) as items:
        async for item in items:
            assert item == TextDelta("first")
            break
    assert body.closed.is_set()
    await provider.close()


async def test_cancelling_during_backoff_stops_retrying() -> None:
    clock = FakeClock()
    server = Server(api_error(529, "overloaded_error", "Overloaded"))
    provider = make(server, clock)

    async def consume() -> None:
        async for _ in provider.stream(MESSAGES, (), settings=SETTINGS):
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


# --- configuration and factory --------------------------------------------------------


def test_anthropic_kind_has_its_own_address_and_key_variable() -> None:
    config = ProviderConfig(kind="anthropic")
    assert config.base_url == "https://api.anthropic.com"
    assert config.api_key_env == "ANTHROPIC_API_KEY"
    assert config.prompt_caching is True
    custom = ProviderConfig(kind="anthropic", base_url="https://gw.test", api_key_env="GW_KEY")
    assert (custom.base_url, custom.api_key_env) == ("https://gw.test", "GW_KEY")
    local = ProviderConfig()
    assert (local.kind, local.base_url, local.api_key_env) == (
        "chat_completions",
        "http://localhost:1234/v1",
        None,
    )


async def test_factory_builds_the_client_the_kind_asks_for() -> None:
    clock = FakeClock()
    server = Server(ok())
    transport = httpx.MockTransport(server)
    provider = build_provider(
        ProviderConfig(kind="anthropic", model="claude-sonnet-5-5"),
        clock,
        env={"ANTHROPIC_API_KEY": "sk-from-env"},
        transport=transport,
    )
    assert isinstance(provider, AnthropicProvider)
    assert provider.profile is CLAUDE_BETWEEN_TOOLS
    assert await collect(provider, clock) == HELLO_ITEMS
    (request,) = server.requests
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "sk-from-env"
    assert json.loads(request.content)["model"] == "claude-sonnet-5-5"
    await provider.close()

    local = build_provider(ProviderConfig(model="qwen3.8"), clock, env={}, transport=transport)
    assert isinstance(local, ChatCompletionsProvider)
    assert local.profile is QWEN3
    await local.close()


async def test_factory_reads_the_key_from_the_configured_variable() -> None:
    clock = FakeClock()
    server = Server(ok())
    config = ProviderConfig(kind="anthropic", base_url="https://gw.test/v1", api_key_env="GW_KEY")
    env = {"GW_KEY": "gw-secret", "ANTHROPIC_API_KEY": "not-this-one"}
    provider = build_provider(config, clock, env=env, transport=httpx.MockTransport(server))
    assert isinstance(provider, AnthropicProvider)
    assert provider.model == DEFAULT_MODEL == "claude-opus-5-5"
    await collect(provider, clock)
    assert server.requests[0].headers["x-api-key"] == "gw-secret"
    assert str(server.requests[0].url) == "https://gw.test/v1/messages"
    await provider.close()


async def test_factory_refuses_the_claude_api_without_a_key_but_not_a_gateway() -> None:
    clock = FakeClock()
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is not set"):
        build_provider(ProviderConfig(kind="anthropic"), clock, env={})
    gateway = build_provider(
        ProviderConfig(kind="anthropic", base_url="http://localhost:8080"), clock, env={}
    )
    assert isinstance(gateway, AnthropicProvider)
    await gateway.close()
    with pytest.raises(ConfigError, match="unknown model profile"):
        build_provider(
            ProviderConfig(kind="anthropic", profile="nope"), clock, env={"ANTHROPIC_API_KEY": "k"}
        )


@pytest.mark.parametrize(
    ("model", "profile"),
    [
        ("claude-opus-5-5", CLAUDE),
        ("claude-fable-5-2", CLAUDE),
        ("claude-mythos-5-2", CLAUDE),
        ("claude-sonnet-5-5", CLAUDE_BETWEEN_TOOLS),
        ("claude-haiku-5-5", CLAUDE_SWITCHABLE),
        ("claude-opus-5", CLAUDE_SWITCHABLE),
        ("claude-sonnet-5", CLAUDE_SWITCHABLE),
        ("claude-opus-4-8", CLAUDE_SWITCHABLE),
        ("claude-sonnet-4-6", CLAUDE_SWITCHABLE),
        ("claude-haiku-4-5", CLAUDE_LEGACY),
        ("claude-opus-4-5-20251101", CLAUDE_LEGACY),
        ("anthropic.claude-opus-5-5", CLAUDE),
        # A gateway's alias says nothing: still a Claude model on this API.
        ("my-best-model", CLAUDE),
        (None, CLAUDE),
    ],
)
async def test_factory_selects_the_claude_profile_by_model_id(
    model: str | None, profile: Any
) -> None:
    config = ProviderConfig(kind="anthropic", model=model)
    provider = build_provider(config, FakeClock(), env={"ANTHROPIC_API_KEY": "k"})
    assert isinstance(provider, AnthropicProvider)
    assert provider.profile is profile
    await provider.close()


async def test_factory_honours_a_named_profile_and_keeps_local_selection_unchanged() -> None:
    clock = FakeClock()
    env = {"ANTHROPIC_API_KEY": "k"}
    named = build_provider(
        ProviderConfig(kind="anthropic", model="claude-opus-5-5", profile="generic"), clock, env=env
    )
    assert isinstance(named, AnthropicProvider)
    assert named.profile is GENERIC
    await named.close()
    # A Claude id served over Chat Completions (a router) keeps the generic profile.
    routed = build_provider(ProviderConfig(model="anthropic/claude-opus-5-5"), clock, env={})
    assert isinstance(routed, ChatCompletionsProvider)
    assert routed.profile is GENERIC
    await routed.close()
