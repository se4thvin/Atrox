"""Integration tests against a real OpenAI-compatible server (LM Studio, llama-server).

Skipped unless enabled with ``--run-llm`` or ``ATROX_RUN_LLM=1``. Settings:

* ``ATROX_TEST_BASE_URL``: API root, default ``http://localhost:1234/v1``;
* ``ATROX_TEST_MODEL``: model id; default: the first non-embedding model the
  server lists;
* ``ATROX_TEST_CONTEXT_TOKENS``: the loaded context size, default 32768 (only used
  to build a prompt that is too long).

The tests run one after another and keep prompts short: a local server usually has
a single slot.
"""

import os
from collections.abc import AsyncIterator, Sequence
from contextlib import aclosing

import httpx
import pytest

from atrox.core import (
    AssistantMessage,
    ContextLengthExceeded,
    Message,
    ProviderConfig,
    ReasoningPart,
    SystemClock,
    TextPart,
    TimeoutsConfig,
    ToolMessage,
    ToolSpec,
    UserMessage,
)
from atrox.providers import (
    CallSource,
    ChatCompletionsProvider,
    Finish,
    FinishReason,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
    select_profile,
)

pytestmark = pytest.mark.llm

BASE_URL = os.environ.get("ATROX_TEST_BASE_URL", "http://localhost:1234/v1")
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
NO_THINKING = StreamSettings(thinking=ThinkingEffort.OFF, max_output_tokens=200)
THINKING = StreamSettings(thinking=ThinkingEffort.LOW, max_output_tokens=800)


async def _model_id() -> str:
    configured = os.environ.get("ATROX_TEST_MODEL")
    if configured:
        return configured
    async with httpx.AsyncClient(timeout=10) as client:
        listing = (await client.get(BASE_URL.rstrip("/") + "/models")).json()
    ids = [str(entry["id"]) for entry in listing["data"]]
    chat = [model for model in ids if "embed" not in model.lower()]
    return (chat or ids)[0]


@pytest.fixture
async def provider() -> AsyncIterator[ChatCompletionsProvider]:
    model = await _model_id()
    config = ProviderConfig(
        base_url=BASE_URL,
        model=model,
        max_retries=1,
        timeouts=TimeoutsConfig(connect_s=10, read_s=300, total_s=600),
    )
    instance = ChatCompletionsProvider(
        httpx.AsyncClient(), config, select_profile(None, model), SystemClock()
    )
    yield instance
    await instance.close()


async def ask(
    provider: ChatCompletionsProvider,
    messages: Sequence[Message],
    settings: StreamSettings,
    tools: Sequence[ToolSpec] = (),
) -> list[StreamItem]:
    async with aclosing(provider.stream(messages, tools, settings=settings)) as stream:
        return [item async for item in stream]


def text_of(items: Sequence[StreamItem]) -> str:
    return "".join(item.text for item in items if isinstance(item, TextDelta))


def reasoning_of(items: Sequence[StreamItem]) -> str:
    return "".join(item.text for item in items if isinstance(item, ReasoningDelta))


async def test_plain_completion(provider: ChatCompletionsProvider) -> None:
    items = await ask(
        provider, [UserMessage.from_text("Reply with exactly one word: pong")], NO_THINKING
    )
    assert "pong" in text_of(items).lower()
    assert items[-1] == Finish(FinishReason.STOP, "stop")
    assert not any(isinstance(item, ToolCallComplete) for item in items)


async def test_streaming_delivers_several_deltas(provider: ChatCompletionsProvider) -> None:
    prompt = "Count from 1 to 12, separated by spaces. Output only the numbers."
    items = await ask(provider, [UserMessage.from_text(prompt)], NO_THINKING)
    deltas = [item for item in items if isinstance(item, TextDelta)]
    assert len(deltas) > 3
    assert "12" in text_of(items)
    assert isinstance(items[-1], Finish)


async def test_reasoning_and_usage_are_reported(provider: ChatCompletionsProvider) -> None:
    items = await ask(
        provider, [UserMessage.from_text("What is 17 + 25? Answer briefly.")], THINKING
    )
    assert reasoning_of(items).strip()
    assert "42" in text_of(items)
    (report,) = [item for item in items if isinstance(item, UsageReport)]
    assert report.usage.input_tokens is not None
    assert report.usage.input_tokens > 0
    assert report.usage.output_tokens is not None
    assert report.usage.output_tokens > 0
    if report.usage.reasoning_tokens is not None:
        assert 0 < report.usage.reasoning_tokens <= report.usage.output_tokens
    # reasoning comes before the answer and the report before the finish
    kinds = [type(item) for item in items]
    assert kinds.index(ReasoningDelta) < kinds.index(TextDelta)
    assert kinds[-2:] == [UsageReport, Finish]


async def test_thinking_can_be_switched_off(provider: ChatCompletionsProvider) -> None:
    items = await ask(provider, [UserMessage.from_text("Say hi.")], NO_THINKING)
    assert reasoning_of(items) == ""
    assert text_of(items).strip()


async def test_tool_call_round_trip(provider: ChatCompletionsProvider) -> None:
    question = UserMessage.from_text("What is the weather in Paris in celsius? Use the tool.")
    items = await ask(provider, [question], THINKING, [WEATHER])
    (call,) = [item for item in items if isinstance(item, ToolCallComplete)]
    assert call.valid, call.call.error
    assert call.call.name == "get_weather"
    assert call.part.parsed is not None
    assert call.part.parsed["city"].lower() == "paris"
    assert call.part.parsed.get("unit", "c") == "c"
    assert items[-1].reason is FinishReason.TOOL_CALLS  # type: ignore[union-attr]
    if call.call.source is CallSource.NATIVE:
        assert any(isinstance(item, ToolCallDelta) for item in items)

    # Send the call and its result back, as the engine would, reasoning included.
    assistant = AssistantMessage(
        content=(
            *((ReasoningPart(text=reasoning_of(items)),) if reasoning_of(items) else ()),
            *((TextPart(text=text_of(items)),) if text_of(items) else ()),
            call.part,
        )
    )
    result = ToolMessage.from_text(call.id, "18 degrees celsius, cloudy")
    answer = await ask(provider, [question, assistant, result], THINKING, [WEATHER])
    assert "18" in text_of(answer)
    assert answer[-1] == Finish(FinishReason.STOP, "stop")


async def test_prompt_that_does_not_fit_raises_context_length_exceeded(
    provider: ChatCompletionsProvider,
) -> None:
    window = int(os.environ.get("ATROX_TEST_CONTEXT_TOKENS", "32768"))
    too_long = UserMessage.from_text("word " * (window + window // 4))
    with pytest.raises(ContextLengthExceeded):
        await ask(provider, [too_long], StreamSettings(max_output_tokens=5))
