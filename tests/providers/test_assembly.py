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
    TextCorrection,
    TextDelta,
    Timings,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.assembly import ResponseAssembler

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


def test_call_leaked_into_content_is_recovered() -> None:
    # observed: the model wrote this as plain content
    text = '<tool_call>\n\n\nget_weather({\n  "city": "Paris",\n  "unit": "c"\n})'
    items = run([delta(content="Sure.\n"), delta(content=text), delta(finish="stop")])
    assert items[2] == TextCorrection("content", "Sure.")
    (done,) = completes(items)
    assert done.call.source is CallSource.CONTENT
    assert done.call.format is CallFormat.HERMES
    assert done.call.status is CallStatus.REPAIRED
    assert done.part.parsed == {"city": "Paris", "unit": "c"}
    assert done.id == "gen_1"
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "stop")


def test_call_leaked_into_reasoning_is_recovered_only_without_content() -> None:
    xml = (
        "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    items = run([delta(reasoning_content="I'll look.\n" + xml), delta(finish="stop")])
    assert TextCorrection("reasoning", "I'll look.") in items
    (done,) = completes(items)
    assert done.call.source is CallSource.REASONING
    assert done.part.parsed == {"command": "ls"}

    with_answer = run(
        [delta(reasoning_content="Draft: " + xml), delta(content="All done."), delta(finish="stop")]
    )
    assert completes(with_answer) == []
    assert with_answer[-1] == Finish(FinishReason.STOP, "stop")

    json_draft = '{"name": "bash", "arguments": {"command": "ls"}}'
    drafted = run([delta(reasoning_content=json_draft), delta(finish="stop")])
    assert completes(drafted) == []


def test_native_calls_win_over_leaked_text() -> None:
    items = run(
        [
            delta(content='{"name": "ping", "arguments": {}}'),
            delta(tool_calls=[call_piece(0, name="bash", arguments='{"command":"ls"}')]),
            delta(finish="tool_calls"),
        ]
    )
    assert [c.call.name for c in completes(items)] == ["bash"]
    assert not any(isinstance(item, TextCorrection) for item in items)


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
