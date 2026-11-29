"""Integration tests against the real Claude API.

Skipped unless enabled with ``--run-anthropic`` or ``ATROX_RUN_ANTHROPIC=1`` *and*
``ANTHROPIC_API_KEY`` is set: they spend money, so a key in the environment alone
does not run them. Settings:

* ``ATROX_TEST_ANTHROPIC_MODEL``: model id, default ``claude-haiku-5-5`` (the
  cheapest current model);
* ``ATROX_TEST_ANTHROPIC_BASE_URL``: API root, default the Claude API.

Prompts and output limits are kept small.
"""

import os
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing

import pytest
from anthropic_fixtures import to_message

from atrox.core import (
    ContextLengthExceeded,
    Message,
    ProviderConfig,
    ProviderError,
    SystemClock,
    SystemMessage,
    TimeoutsConfig,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from atrox.core.config import ANTHROPIC_BASE_URL
from atrox.providers import (
    AnthropicProvider,
    Finish,
    FinishReason,
    ReasoningComplete,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    UsageReport,
    build_provider,
)

pytestmark = [
    pytest.mark.anthropic,
    pytest.mark.skipif(
        not os.environ.get("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY to be set"
    ),
]

MODEL = os.environ.get("ATROX_TEST_ANTHROPIC_MODEL", "claude-haiku-5-5")
WEATHER = ToolSpec(
    name="get_weather",
    description="Get the current weather for a city.",
    parameters={
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["c", "f"]},
        },
        "required": ["city"],
    },
)
SMALL = StreamSettings(thinking=ThinkingEffort.LOW, max_output_tokens=2000)


@pytest.fixture
async def provider() -> AsyncIterator[AnthropicProvider]:
    config = ProviderConfig(
        kind="anthropic",
        base_url=os.environ.get("ATROX_TEST_ANTHROPIC_BASE_URL") or ANTHROPIC_BASE_URL,
        model=MODEL,
        max_retries=1,
        timeouts=TimeoutsConfig(connect_s=10, read_s=120, total_s=300),
    )
    instance = build_provider(config, SystemClock(), env=os.environ)
    assert isinstance(instance, AnthropicProvider)
    yield instance
    await instance.close()


async def ask(
    provider: AnthropicProvider,
    messages: Sequence[Message],
    settings: StreamSettings = SMALL,
    tools: Sequence[ToolSpec] = (),
) -> list[StreamItem]:
    async with aclosing(provider.stream(messages, tools, settings=settings)) as stream:
        return [item async for item in stream]


def text_of(items: Sequence[StreamItem]) -> str:
    return "".join(item.text for item in items if isinstance(item, TextDelta))


async def test_plain_completion_reports_usage(provider: AnthropicProvider) -> None:
    items = await ask(provider, [UserMessage.from_text("Reply with exactly one word: pong")])
    assert "pong" in text_of(items).lower()
    assert items[-1] == Finish(FinishReason.STOP, "end_turn")
    (report,) = [item for item in items if isinstance(item, UsageReport)]
    assert report.usage.input_tokens
    assert report.usage.output_tokens


async def test_tool_call_and_round_trip_with_thinking_blocks(provider: AnthropicProvider) -> None:
    history: list[Message] = [
        SystemMessage.from_text("Use the get_weather tool for any weather question."),
        UserMessage.from_text("What is the weather in Oslo right now?"),
    ]
    first = await ask(provider, history, tools=[WEATHER])
    (call,) = [item for item in first if isinstance(item, ToolCallComplete)]
    assert call.valid
    assert call.call.name == "get_weather"
    assert "oslo" in str((call.call.parsed or {}).get("city", "")).lower()
    assert first[-1] == Finish(FinishReason.TOOL_CALLS, "tool_use")
    # Every thinking block is signed (or redacted) and is sent back as it came.
    for item in first:
        if isinstance(item, ReasoningComplete):
            assert item.part.signature or item.part.redacted_data
    history += [to_message(first), ToolMessage.from_text(call.id, "4 degrees Celsius, light rain")]
    second = await ask(provider, history, tools=[WEATHER])
    assert "4" in text_of(second)
    assert second[-1] == Finish(FinishReason.STOP, "end_turn")


async def test_output_limit_is_reported_as_length(provider: AnthropicProvider) -> None:
    settings = StreamSettings(thinking=ThinkingEffort.OFF, max_output_tokens=16)
    prompt = "Write a 300-word story about a lighthouse."
    items = await ask(provider, [UserMessage.from_text(prompt)], settings)
    assert items[-1] == Finish(FinishReason.LENGTH, "max_tokens")


async def test_prompt_cache_is_written_then_read(provider: AnthropicProvider) -> None:
    # Long enough to pass every current model's minimum cacheable prefix.
    system = SystemMessage.from_text(
        "Reference notes, ignore them.\n" + "lorem ipsum dolor " * 3000
    )
    history: list[Message] = [system, UserMessage.from_text("Reply with one word: ok")]
    (first,) = [item for item in await ask(provider, history) if isinstance(item, UsageReport)]
    (second,) = [item for item in await ask(provider, history) if isinstance(item, UsageReport)]
    written = first.usage.cache_creation_input_tokens or 0
    assert written + (first.usage.cached_input_tokens or 0) > 0
    assert (second.usage.cached_input_tokens or 0) > 0


async def test_prompt_that_is_too_long_is_a_context_length_error(
    provider: AnthropicProvider,
) -> None:
    huge = UserMessage.from_text("word " * (provider.profile.context_window + 50_000))
    with pytest.raises(ContextLengthExceeded):
        await ask(provider, [huge])


async def test_unknown_model_is_a_provider_error() -> None:
    config = ProviderConfig(kind="anthropic", model="claude-no-such-model", max_retries=0)
    instance = build_provider(config, SystemClock(), env=os.environ)
    assert isinstance(instance, AnthropicProvider)
    try:
        with pytest.raises(ProviderError) as caught:
            await ask(instance, [UserMessage.from_text("hi")])
        assert caught.value.status_code == 404
    finally:
        await instance.close()
