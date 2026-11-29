from collections.abc import Callable, Sequence
from typing import Any

import pytest
from provider_fixtures import TOOLS

from atrox.core import ContextLengthExceeded, ProviderError, ProviderUnavailable, ToolCallId, Usage
from atrox.providers import (
    QWEN3,
    CallFormat,
    CallSource,
    CallStatus,
    Finish,
    FinishReason,
    ReasoningDelta,
    StreamItem,
    TextDelta,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.assembly import ResponseAssembler
from atrox.providers.contentfilter import MAX_HELD_CHARS

Chunk = dict[str, Any]


def ids() -> Callable[[], ToolCallId]:
    counter = iter(range(1, 1000))
    return lambda: ToolCallId(f"gen_{next(counter)}")


def delta(finish: str | None = None, **fields: Any) -> Chunk:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


def call_piece(index: int | None, **function: Any) -> Chunk:
    piece: Chunk = {"type": "function", "function": function}
    if index is not None:
        piece["index"] = index
    return piece


def run(
    chunks: Sequence[Chunk],
    *,
    tools: Sequence[Any] = TOOLS,
    formats: Sequence[CallFormat] = QWEN3.leaked_call_formats,
    done: bool = True,
) -> list[StreamItem]:
    assembler = ResponseAssembler(tools, formats, ids())
    items = [item for chunk in chunks for item in assembler.accept(chunk)]
    return items + assembler.finish(done=done)


def completes(items: Sequence[StreamItem]) -> list[ToolCallComplete]:
    return [item for item in items if isinstance(item, ToolCallComplete)]


def test_text_and_reasoning_stream_through() -> None:
    items = run(
        [
            delta(role="assistant", reasoning_content="We"),
            delta(reasoning_content=" think"),
            delta(content="5"),
            delta(finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 65, "completion_tokens": 38}},
        ]
    )
    assert items == [
        ReasoningDelta("We"),
        ReasoningDelta(" think"),
        TextDelta("5"),
        UsageReport(Usage(input_tokens=65, output_tokens=38)),
        Finish(FinishReason.STOP, "stop"),
    ]


def test_reasoning_key_used_by_other_servers() -> None:
    items = run([delta(reasoning="hm"), delta(finish="stop")])
    assert items[0] == ReasoningDelta("hm")


def test_two_native_calls_are_assembled_by_index() -> None:
    # observed: the chunk sequence LM Studio streams for two parallel calls
    chunks = [
        delta(
            tool_calls=[
                {"index": 0, "id": "A1", **call_piece(None, name="get_weather", arguments="")}
            ]
        ),
        delta(tool_calls=[call_piece(0, arguments="{")]),
        delta(tool_calls=[call_piece(0, arguments='"city":"')]),
        delta(tool_calls=[call_piece(0, arguments='Paris"}')]),
        delta(
            tool_calls=[
                {"index": 1, "id": "B2", **call_piece(None, name="get_weather", arguments="")}
            ]
        ),
        delta(tool_calls=[call_piece(1, arguments='{"city":"Tok')]),
        delta(tool_calls=[call_piece(1, arguments='yo"}')]),
        delta(finish="tool_calls"),
    ]
    items = run(chunks)
    assert items[0] == ToolCallDelta(0, "A1", "get_weather", "")
    assert items[3] == ToolCallDelta(0, None, None, 'Paris"}')
    done = completes(items)
    assert [(c.index, c.id, c.call.name, c.call.parsed) for c in done] == [
        (0, "A1", "get_weather", {"city": "Paris"}),
        (1, "B2", "get_weather", {"city": "Tokyo"}),
    ]
    assert all(c.call.status is CallStatus.OK and c.valid and not c.repaired for c in done)
    assert done[1].part.arguments == '{"city":"Tokyo"}'
    assert done[1].part.id == "B2"
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_calls")


def test_interleaved_fragments_and_calls_without_index() -> None:
    items = run(
        [
            delta(tool_calls=[call_piece(1, name="ping", arguments="{")]),
            delta(tool_calls=[call_piece(0, name="bash", arguments='{"command":')]),
            delta(tool_calls=[call_piece(1, arguments="}")]),
            delta(tool_calls=[call_piece(0, arguments='"ls"}')]),
            delta(finish="tool_calls"),
        ]
    )
    assert [(c.index, c.call.name, c.call.parsed) for c in completes(items)] == [
        (0, "bash", {"command": "ls"}),
        (1, "ping", {}),
    ]

    no_index = run(
        [
            delta(tool_calls=[call_piece(None, name="ping", arguments="{}")]),
            delta(tool_calls=[call_piece(None, name="bash", arguments='{"command":')]),
            delta(tool_calls=[call_piece(None, arguments='"ls"}')]),
            delta(finish="stop"),
        ]
    )
    done = completes(no_index)
    assert [(c.call.name, c.call.parsed) for c in done] == [
        ("ping", {}),
        ("bash", {"command": "ls"}),
    ]
    # no id from the server: generated; "stop" with calls is still a tool-call turn
    assert [c.id for c in done] == ["gen_1", "gen_2"]
    assert no_index[-1] == Finish(FinishReason.TOOL_CALLS, "stop")


def test_arguments_sent_as_an_object_are_accepted() -> None:
    items = run(
        [delta(tool_calls=[call_piece(0, name="bash", arguments={"command": "ls"})]), delta("stop")]
    )
    assert completes(items)[0].call.parsed == {"command": "ls"}


def test_repaired_and_invalid_native_calls() -> None:
    items = run(
        [
            delta(tool_calls=[call_piece(0, name="bash", arguments="{'command': 'ls',}")]),
            delta(tool_calls=[call_piece(1, name="bash", arguments='{"timeout": 1}')]),
            delta(finish="tool_calls"),
        ]
    )
    repaired, invalid = completes(items)
    assert repaired.repaired
    assert repaired.valid
    assert repaired.part.parsed == {"command": "ls"}
    assert repaired.part.arguments == "{'command': 'ls',}"
    assert not invalid.valid
    assert invalid.part.parsed is None
    assert invalid.call.error is not None
    assert "missing required parameter `command`" in invalid.call.error
    assert items[-1].reason is FinishReason.TOOL_CALLS  # type: ignore[union-attr]


def texts(items: Sequence[StreamItem]) -> str:
    return "".join(item.text for item in items if isinstance(item, TextDelta))


def reasonings(items: Sequence[StreamItem]) -> str:
    return "".join(item.text for item in items if isinstance(item, ReasoningDelta))


def test_call_leaked_into_content_is_recovered_and_never_shown() -> None:
    # observed: the model wrote this as plain content
    text = '<tool_call>\n\n\nget_weather({\n  "city": "Paris",\n  "unit": "c"\n})'
    pieces = ["Sure.\n", text[:5], text[5:30], text[30:]]
    items = run([*(delta(content=piece) for piece in pieces), delta(finish="stop")])
    assert texts(items) == "Sure.\n"
    assert items[0] == TextDelta("Sure.\n")
    (done,) = completes(items)
    assert done.call.source is CallSource.CONTENT
    assert done.call.format is CallFormat.HERMES
    assert done.call.status is CallStatus.REPAIRED
    assert done.part.parsed == {"city": "Paris", "unit": "c"}
    assert done.id == "gen_1"
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "stop")


RM = '{"name": "bash", "arguments": {"command": "rm -rf build"}}'
LS = '{"name": "bash", "arguments": {"command": "ls"}}'

EXAMPLES_NOT_CALLS = [
    # the five cases of the PR 36 review: the model talks ABOUT a call
    "To run a command you would send:\n```json\n" + RM + "\n```\n"
    "But I will not do that now. Do you want me to?",
    "The Hermes format looks like this:\n```\n<tool_call>" + LS + "</tool_call>\n```\n"
    "That is only an example.",
    "Models emit `<tool_call>" + LS + "</tool_call>` in Hermes format.",
    "```xml\n<function=bash><parameter=command>ls</parameter></function>\n```\nEnd.",
    "Write <tool_call>your call</tool_call> to call.",
    # more of the same kind
    "An example call:\n```json\n" + RM + "\n```",
    "```json\n" + RM + "\n```",
    "<tool_call>" + RM + "</tool_call>\nis what I would send. Shall I?",
    "<function=bash>\n<parameter=command>\nrm -rf build\n</parameter>\n</function>\n"
    "would delete the build directory. Should I?",
    RM + "\nThat is the call I would make.",
    'First.\n<tool_call>{"name": "ping", "arguments": {}}</tool_call>\nThen this.',
]


@pytest.mark.parametrize("content", EXAMPLES_NOT_CALLS)
def test_text_about_a_tool_call_is_never_a_call(content: str) -> None:
    for pieces in ([content], list(content)):
        items = run([*(delta(content=piece) for piece in pieces), delta(finish="stop")])
        assert completes(items) == []
        assert texts(items) == content
        assert items[-1] == Finish(FinishReason.STOP, "stop")


def test_bare_json_call_is_held_from_the_first_character() -> None:
    bare = '{"name": "bash", "arguments": {"command": "ls"}}'
    items = run([*(delta(content=char) for char in bare), delta(finish="stop")])
    assert texts(items) == ""
    assert completes(items)[0].part.parsed == {"command": "ls"}


def test_text_before_a_leaked_call_streams_and_the_call_is_held() -> None:
    content = 'First.\n<tool_call>{"name": "ping", "arguments": {}}</tool_call>\n'
    assembler = ResponseAssembler(TOOLS, QWEN3.leaked_call_formats, ids())
    streamed = [item for char in content for item in assembler.accept(delta(content=char))]
    assert texts(streamed) == "First.\n"
    items = assembler.finish(done=True)
    assert texts(items) == ""
    assert [c.call.name for c in completes(items)] == ["ping"]


def test_calls_with_the_same_index_and_different_ids_are_separate_calls() -> None:
    # some servers send every call with index 0
    items = run(
        [
            delta(
                tool_calls=[{"index": 0, "id": "a", **call_piece(None, name="bash", arguments="")}]
            ),
            delta(tool_calls=[call_piece(0, arguments='{"command":"ls"}')]),
            delta(tool_calls=[{"index": 0, "id": "b", **call_piece(None, name="get_weather")}]),
            delta(tool_calls=[{"index": 0, "id": "b", **call_piece(None, arguments='{"city":')}]),
            delta(tool_calls=[call_piece(0, arguments='"Paris"}')]),
            delta(finish="tool_calls"),
        ]
    )
    assert [(c.index, c.id, c.call.name, c.call.parsed) for c in completes(items)] == [
        (0, "a", "bash", {"command": "ls"}),
        (1, "b", "get_weather", {"city": "Paris"}),
    ]


def test_arguments_glued_by_the_server_are_not_run() -> None:
    glued = '{"command":"ls"}{"command":"rm -rf build"}'
    items = run([delta(tool_calls=[call_piece(0, name="bash", arguments=glued)]), delta("stop")])
    (call,) = completes(items)
    assert not call.valid


def test_held_reasoning_is_released_before_the_answer_starts() -> None:
    reasoning = "I think <tool_call>{ is how it starts"
    items = run(
        [delta(reasoning_content=reasoning), delta(content="The answer."), delta(finish="stop")]
    )
    assert reasonings(items) == reasoning
    kinds = [type(item) for item in items]
    last_reasoning = len(kinds) - 1 - kinds[::-1].index(ReasoningDelta)
    assert last_reasoning < kinds.index(TextDelta)


def test_held_text_that_is_not_a_call_is_released_unchanged() -> None:
    for content in (
        '{"name": "launch_rocket", "arguments": {}}',  # unknown tool: an answer
        "The model writes a <tool_call> block when it wants a tool.",
        "  \n ",
    ):
        items = run([*(delta(content=char) for char in content), delta(finish="stop")])
        assert texts(items) == content
        assert completes(items) == []
        assert items[-1] == Finish(FinishReason.STOP, "stop")


def test_plain_json_and_code_answers_keep_streaming() -> None:
    data = '{"city": "Paris", "temperatures": [' + ", ".join(["18"] * 200) + "]}"
    assembler = ResponseAssembler(TOOLS, QWEN3.leaked_call_formats, ids())
    shown = "".join(
        item.text
        for char in data
        for item in assembler.accept(delta(content=char))
        if isinstance(item, TextDelta)
    )
    # released while streaming, as soon as it is clear no tool is being named
    assert shown == data

    code = "```python\nprint('hi')\n```"
    assembler = ResponseAssembler(TOOLS, QWEN3.leaked_call_formats, ids())
    first_line = [item for char in code[:11] for item in assembler.accept(delta(content=char))]
    assert "".join(item.text for item in first_line if isinstance(item, TextDelta)) == code[:11]


def test_held_text_is_bounded() -> None:
    opener = "<tool_call>"
    filler = "x" * (MAX_HELD_CHARS + 10)
    assembler = ResponseAssembler(TOOLS, QWEN3.leaked_call_formats, ids())
    assert assembler.accept(delta(content="Before. " + opener)) == [TextDelta("Before. ")]
    released = assembler.accept(delta(content=filler))
    assert released == [TextDelta(opener + filler)]
    items = assembler.accept(delta(content=" after")) + assembler.finish(done=True)
    assert texts(items) == " after"
    assert completes(items) == []


def test_think_block_in_content_becomes_reasoning() -> None:
    content = "<think>\nI should greet.\n</think>\n\nHello!"
    for size in (1, 3, 7, len(content)):
        pieces = [content[i : i + size] for i in range(0, len(content), size)]
        items = run([*(delta(content=piece) for piece in pieces), delta(finish="stop")], tools=())
        assert reasonings(items) == "\nI should greet.\n"
        assert texts(items) == "Hello!"
        kinds = [type(item) for item in items]
        assert kinds.index(ReasoningDelta) < kinds.index(TextDelta)


def test_think_block_then_leaked_call() -> None:
    content = '<think>Call it.</think>\n<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
    items = run([*(delta(content=char) for char in content), delta(finish="stop")])
    assert reasonings(items) == "Call it."
    assert texts(items) == ""
    assert [c.call.name for c in completes(items)] == ["ping"]


def test_unclosed_think_block_is_all_reasoning() -> None:
    items = run([delta(content="  <think>never ends"), delta(finish="length")])
    assert reasonings(items) == "never ends"
    assert texts(items) == ""


def test_lone_closing_think_tag_then_leaked_call() -> None:
    content = 'I will ping.\n</think>\n<tool_call>{"name": "ping", "arguments": {}}</tool_call>'
    assembler = ResponseAssembler(
        TOOLS, QWEN3.leaked_call_formats, ids(), content_may_start_in_think=True
    )
    items = [item for char in content for item in assembler.accept(delta(content=char))]
    items += assembler.finish(done=True)
    assert reasonings(items) == "I will ping.\n"
    assert texts(items) == ""
    assert [c.call.name for c in completes(items)] == ["ping"]

    # reasoning on its own channel: content is not kept waiting
    assembler = ResponseAssembler(
        TOOLS, QWEN3.leaked_call_formats, ids(), content_may_start_in_think=True
    )
    assert assembler.accept(delta(reasoning_content="hm")) == [ReasoningDelta("hm")]
    assert assembler.accept(delta(content="Hi")) == [TextDelta("Hi")]


def test_think_tag_later_in_the_answer_is_text() -> None:
    content = "Use <think> tags to reason. <think>like this</think>"
    items = run([*(delta(content=char) for char in content), delta(finish="stop")])
    assert texts(items) == content
    assert reasonings(items) == ""


def test_call_leaked_into_reasoning_is_recovered_only_without_content() -> None:
    xml = (
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    items = run([delta(reasoning_content="I'll look.\n" + xml), delta(finish="stop")])
    assert reasonings(items) == "I'll look.\n"
    (done,) = completes(items)
    assert done.call.source is CallSource.REASONING
    assert done.part.parsed == {"command": "ls"}

    with_answer = run(
        [delta(reasoning_content="Draft: " + xml), delta(content="All done."), delta(finish="stop")]
    )
    assert completes(with_answer) == []
    assert reasonings(with_answer) == "Draft: " + xml  # released, nothing lost
    assert with_answer[-1] == Finish(FinishReason.STOP, "stop")

    json_draft = '{"name": "bash", "arguments": {"command": "ls"}}'
    drafted = run([delta(reasoning_content=json_draft), delta(finish="stop")])
    assert completes(drafted) == []
    assert drafted[0] == ReasoningDelta(json_draft)  # JSON in reasoning is not held


def test_native_calls_win_over_leaked_text() -> None:
    held = '{"name": "ping", "arguments": {}}'
    items = run(
        [
            delta(content=held),
            delta(tool_calls=[call_piece(0, name="bash", arguments='{"command":"ls"}')]),
            delta(finish="tool_calls"),
        ]
    )
    assert [c.call.name for c in completes(items)] == ["bash"]
    assert texts(items) == held


def test_no_leak_recovery_without_tools_or_formats() -> None:
    text = '{"name": "ping", "arguments": {}}'
    assert completes(run([delta(content=text), delta(finish="stop")], tools=())) == []
    assert completes(run([delta(content=text), delta(finish="stop")], formats=())) == []
    assert len(completes(run([delta(content=text), delta(finish="stop")]))) == 1


def test_output_limit_never_produces_a_guessed_call() -> None:
    # observed: finish_reason "length" in the middle of the arguments
    cut = run(
        [
            delta(tool_calls=[call_piece(0, name="ping", arguments="{}")]),
            delta(tool_calls=[call_piece(1, name="bash", arguments='{"command":"echo \\"Lorem')]),
            delta(finish="length"),
        ]
    )
    first, second = completes(cut)
    assert first.valid
    assert not second.valid
    assert second.call.error is not None
    assert "cut off by the output limit" in second.call.error
    assert cut[-1] == Finish(FinishReason.LENGTH, "length")

    leaked = run(
        [delta(content="<function=bash>\n<parameter=command>\nrm -rf /tmp/bui"), delta("length")]
    )
    assert completes(leaked) == []
    assert texts(leaked) == "<function=bash>\n<parameter=command>\nrm -rf /tmp/bui"
    assert leaked[-1] == Finish(FinishReason.LENGTH, "length")


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("stop", FinishReason.STOP),
        ("eos", FinishReason.STOP),
        ("tool_calls", FinishReason.STOP),  # announced, but no call arrived
        ("length", FinishReason.LENGTH),
        ("content_filter", FinishReason.CONTENT_FILTER),
        ("weird", FinishReason.OTHER),
    ],
)
def test_finish_reasons(raw: str, reason: FinishReason) -> None:
    assert run([delta(content="x"), delta(finish=raw)])[-1] == Finish(reason, raw)


def test_stream_that_ends_without_finish() -> None:
    assert run([delta(content="x")], done=True)[-1] == Finish(FinishReason.OTHER, None)
    with pytest.raises(ProviderUnavailable, match="ended before the model finished"):
        run([delta(content="x")], done=False)
    assert run([delta(content="x"), delta(finish="stop")], done=False)[-1] == Finish(
        FinishReason.STOP, "stop"
    )


def test_usage_with_cached_tokens_and_llama_cpp_timings() -> None:
    final = {
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 1200,
            "completion_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 1100},
            "completion_tokens_details": {"reasoning_tokens": 30},
        },
        "timings": {
            "cache_n": 1100,
            "prompt_n": 100,
            "prompt_ms": 250.5,
            "predicted_n": 80,
            "predicted_ms": 2285.7,
            "predicted_per_second": 35.0,
        },
    }
    report = run([delta(content="x"), final])[-2]
    assert report == UsageReport(
        Usage(input_tokens=1200, output_tokens=80, cached_input_tokens=1100, reasoning_tokens=30),
        Timings(
            prompt_tokens_evaluated=100,
            prompt_tokens_cached=1100,
            prompt_ms=250.5,
            output_tokens=80,
            output_ms=2285.7,
            output_tokens_per_second=35.0,
        ),
    )


def test_usage_falls_back_to_timings() -> None:
    final = delta(finish="stop") | {"timings": {"cache_n": 40, "prompt_n": 10, "predicted_n": 7}}
    report = run([final])[-2]
    assert isinstance(report, UsageReport)
    assert report.usage == Usage(input_tokens=50, output_tokens=7, cached_input_tokens=40)

    cached_from_timings = delta(finish="stop") | {
        "usage": {"prompt_tokens": 50, "completion_tokens": 7},
        "timings": {"cache_n": 40, "prompt_n": 10},
    }
    report = run([cached_from_timings])[-2]
    assert isinstance(report, UsageReport)
    assert report.usage.cached_input_tokens == 40


def test_bad_usage_values_become_unknown() -> None:
    final = delta(finish="stop") | {
        "usage": {"prompt_tokens": "many", "completion_tokens": -3, "prompt_tokens_details": None}
    }
    report = run([final])[-2]
    assert isinstance(report, UsageReport)
    assert report.usage == Usage()
    assert report.timings is None


def test_no_usage_no_report() -> None:
    assert run([delta(content="x"), delta(finish="stop")]) == [
        TextDelta("x"),
        Finish(FinishReason.STOP, "stop"),
    ]


def test_error_chunks_raise_typed_errors() -> None:
    assembler = ResponseAssembler(TOOLS, (), ids())
    overflow = {
        "error": {
            "message": "request (40052 tokens) exceeds the available context size (32768 tokens)"
        }
    }
    with pytest.raises(ContextLengthExceeded):
        assembler.accept(overflow)
    with pytest.raises(ProviderError, match="model crashed"):
        assembler.accept({"error": {"message": "model crashed"}})


def test_malformed_chunks_are_ignored() -> None:
    items = run(
        [
            {},
            {"choices": []},
            {"choices": ["nonsense"]},
            {"choices": [{"delta": None}]},
            {"choices": [{"delta": {"content": None, "tool_calls": None}}]},
            {"choices": [{"delta": {"content": 5, "reasoning_content": ["x"]}}]},
            {"choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}]},
        ]
    )
    assert items == [TextDelta("whole"), Finish(FinishReason.STOP, "stop")]
