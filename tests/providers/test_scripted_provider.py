import asyncio
from contextlib import aclosing

import pytest
from provider_fixtures import TOOLS

from atrox.core import (
    FakeClock,
    Message,
    ProviderUnavailable,
    ToolCallId,
    Usage,
    UserMessage,
)
from atrox.providers import (
    CallStatus,
    Finish,
    FinishReason,
    Provider,
    ReasoningDelta,
    StreamItem,
    StreamSettings,
    TextDelta,
    ThinkingEffort,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.fake import (
    Delay,
    Fail,
    Hold,
    RawToolCall,
    ScriptedProvider,
    ScriptStep,
    response,
)
from atrox.providers.toolcalls import parse_native_call

MESSAGES: tuple[Message, ...] = (UserMessage.from_text("hi"),)
SETTINGS = StreamSettings()


async def play(provider: Provider) -> list[StreamItem]:
    return [item async for item in provider.stream(MESSAGES, TOOLS, settings=SETTINGS)]


async def drain(provider: Provider, seen: list[StreamItem]) -> None:
    async for item in provider.stream(MESSAGES, (), settings=SETTINGS):
        seen.append(item)


async def test_text_response_gets_a_finish() -> None:
    provider = ScriptedProvider([response("Hello.", reasoning="Greet.")])
    assert isinstance(provider, Provider)
    assert await play(provider) == [
        ReasoningDelta("Greet."),
        TextDelta("Hello."),
        Finish(FinishReason.STOP, "stop"),
    ]


async def test_tool_calls_are_parsed_like_the_real_client() -> None:
    script = response(
        reasoning="Look.",
        tool_calls=[
            RawToolCall("bash", '{"command": "ls"}'),
            RawToolCall("bash", "{'command': 'pwd',}", id="mine"),
            RawToolCall("bash", '{"timeout": 1}'),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    items = await play(ScriptedProvider([script]))
    assert items[0] == ReasoningDelta("Look.")
    assert items[1] == ToolCallDelta(0, "call_1", "bash", '{"command": "ls"}')
    done = [item for item in items if isinstance(item, ToolCallComplete)]
    assert [(c.index, c.id, c.call.status) for c in done] == [
        (0, "call_1", CallStatus.OK),
        (1, "mine", CallStatus.REPAIRED),
        (2, "call_2", CallStatus.INVALID),
    ]
    assert done[1].part.parsed == {"command": "pwd"}
    assert done[2].call.error is not None
    # completed calls, then usage, then finish: the order of a real response
    assert items[-2] == UsageReport(Usage(input_tokens=10, output_tokens=5))
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_calls")
    assert items.index(done[2]) < len(items) - 2


async def test_explicit_finish_and_raw_items() -> None:
    call = parse_native_call("ping", "{}", TOOLS)
    explicit = ToolCallComplete(index=0, id=ToolCallId("x"), call=call)
    script: list[ScriptStep] = [TextDelta("cut"), explicit, Finish(FinishReason.LENGTH, "length")]
    assert await play(ScriptedProvider([script])) == script
    limited = await play(ScriptedProvider([response("x", finish=FinishReason.LENGTH)]))
    assert limited[-1] == Finish(FinishReason.LENGTH, "length")
    assert await play(ScriptedProvider([[]])) == [Finish(FinishReason.STOP, "stop")]


async def test_scripts_play_in_order_and_calls_are_recorded() -> None:
    provider = ScriptedProvider([response("one"), response("two")])
    assert provider.remaining == 2
    settings = StreamSettings(thinking=ThinkingEffort.OFF)
    first = [item async for item in provider.stream(MESSAGES, (), settings=settings)]
    second = await play(provider)
    assert first[0] == TextDelta("one")
    assert second[0] == TextDelta("two")
    assert provider.remaining == 0
    assert provider.calls[0].messages == MESSAGES
    assert provider.calls[0].tools == ()
    assert provider.calls[0].settings is settings
    assert provider.calls[1].tools == TOOLS
    with pytest.raises(AssertionError, match="call 3 was made but only 2 script"):
        await play(provider)


async def test_errors_are_raised_where_scripted() -> None:
    provider = ScriptedProvider([[TextDelta("partial"), Fail(ProviderUnavailable("gone"))]])
    seen: list[StreamItem] = []
    with pytest.raises(ProviderUnavailable, match="gone"):
        await drain(provider, seen)
    assert seen == [TextDelta("partial")]


async def test_delays_use_the_clock() -> None:
    clock = FakeClock()
    provider = ScriptedProvider([[Delay(5), TextDelta("late")]], clock=clock)
    task = asyncio.create_task(play(provider))
    await clock.run_for(4)
    assert not task.done()
    await clock.run_for(1)
    assert (await task)[0] == TextDelta("late")

    with pytest.raises(AssertionError, match="needs a clock"):
        await play(ScriptedProvider([[Delay(1)]]))


async def test_a_hold_keeps_the_response_open_until_released() -> None:
    release = asyncio.Event()
    seen: list[StreamItem] = []
    task = asyncio.create_task(
        drain(ScriptedProvider([[TextDelta("a"), Hold(release), TextDelta("b")]]), seen)
    )
    for _ in range(20):
        await asyncio.sleep(0)
    assert seen == [TextDelta("a")]
    assert not task.done()
    release.set()
    await task
    assert seen[1] == TextDelta("b")


async def test_cancel_during_a_delay_and_early_close() -> None:
    clock = FakeClock()
    provider = ScriptedProvider(
        [[TextDelta("a"), Delay(60), TextDelta("b")], response("x y")], clock=clock
    )
    task = asyncio.create_task(play(provider))
    await clock.run_for(1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert clock.pending_sleepers == 0

    async with aclosing(provider.stream(MESSAGES, (), settings=SETTINGS)) as items:
        async for item in items:
            assert item == TextDelta("x y")
            break


async def test_count_tokens_and_close() -> None:
    provider = ScriptedProvider([])
    assert provider.count_tokens(MESSAGES, TOOLS) > provider.count_tokens(MESSAGES, ()) > 0
    await provider.close()
    await provider.close()
    assert provider.close_calls == 2
