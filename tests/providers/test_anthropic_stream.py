"""Anthropic stream events -> stream items (no I/O)."""

from collections.abc import Sequence
from typing import Any

import pytest
from anthropic_fixtures import (
    MESSAGE_STOP,
    PING,
    Event,
    block_delta,
    block_start,
    block_stop,
    error_event,
    message_delta,
    message_start,
    text_block,
    thinking_block,
    to_message,
    tool_block,
)
from provider_fixtures import TOOLS

from atrox.core import (
    ContextLengthExceeded,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ReasoningPart,
    ToolCallId,
    Usage,
    UserMessage,
)
from atrox.providers import (
    CallStatus,
    Finish,
    FinishReason,
    ReasoningComplete,
    ReasoningDelta,
    StreamItem,
    TextDelta,
    ToolCallComplete,
    ToolCallDelta,
    UsageReport,
)
from atrox.providers.anthropic_stream import MessageAssembler, error_from_event
from atrox.providers.anthropic_wire import to_wire_messages


def run(events: Sequence[Event], tools: Sequence[Any] = TOOLS) -> list[StreamItem]:
    assembler = MessageAssembler(tools)
    items = [item for event in events for item in assembler.accept(event)]
    return items + assembler.finish()


def calls(items: Sequence[StreamItem]) -> list[ToolCallComplete]:
    return [item for item in items if isinstance(item, ToolCallComplete)]


def test_text_usage_and_finish() -> None:
    items = run(
        [
            message_start(input_tokens=25, output_tokens=1),
            block_start(0, "text", text=""),
            PING,
            block_delta(0, "text_delta", text="Hello"),
            block_delta(0, "text_delta", text="!"),
            block_stop(0),
            message_delta("end_turn", output_tokens=15),
            MESSAGE_STOP,
        ]
    )
    assert items == [
        TextDelta("Hello"),
        TextDelta("!"),
        UsageReport(Usage(input_tokens=25, output_tokens=15)),
        Finish(FinishReason.STOP, "end_turn"),
    ]


def test_usage_adds_cached_tokens_to_the_input_and_reports_them() -> None:
    items = run(
        [
            message_start(
                input_tokens=12,
                cache_creation_input_tokens=300,
                cache_read_input_tokens=2000,
                output_tokens=1,
                cache_creation={"ephemeral_5m_input_tokens": 300, "ephemeral_1h_input_tokens": 0},
            ),
            *text_block(0, "ok"),
            # Cumulative counts; a null must not erase what message_start gave.
            message_delta(
                "end_turn",
                output_tokens=40,
                cache_read_input_tokens=None,
                output_tokens_details={"thinking_tokens": 28},
            ),
            MESSAGE_STOP,
        ]
    )
    (report,) = [item for item in items if isinstance(item, UsageReport)]
    assert report.usage == Usage(
        input_tokens=2312,
        output_tokens=40,
        cached_input_tokens=2000,
        reasoning_tokens=28,
        cache_creation_input_tokens=300,
    )
    assert report.timings is None


def test_no_usage_no_report() -> None:
    events = [{"type": "message_start", "message": {}}, message_delta("end_turn"), MESSAGE_STOP]
    assert run(events) == [Finish(FinishReason.STOP, "end_turn")]


def test_thinking_block_yields_deltas_and_the_signed_part() -> None:
    items = run(
        [
            message_start(),
            *thinking_block(0, "sig-abc", "Let me", " think."),
            *text_block(1, "42"),
            message_delta("end_turn", output_tokens=9),
            MESSAGE_STOP,
        ]
    )
    assert items[:4] == [
        ReasoningDelta("Let me"),
        ReasoningDelta(" think."),
        ReasoningComplete(ReasoningPart(text="Let me think.", signature="sig-abc")),
        TextDelta("42"),
    ]


def test_omitted_thinking_has_no_deltas_but_keeps_its_signature() -> None:
    # display "omitted": one empty thinking_delta, then the signature.
    items = run(
        [
            message_start(),
            *thinking_block(0, "sig-only", ""),
            *text_block(1, "Done."),
            message_delta("end_turn"),
            MESSAGE_STOP,
        ]
    )
    assert items[:2] == [
        ReasoningComplete(ReasoningPart(text="", signature="sig-only")),
        TextDelta("Done."),
    ]


def test_redacted_thinking_arrives_whole_and_is_kept_opaque() -> None:
    items = run(
        [
            message_start(),
            block_start(0, "redacted_thinking", data="EmwKAhgBEgy3va3"),
            block_stop(0),
            *text_block(1, "Hi."),
            message_delta("end_turn"),
            MESSAGE_STOP,
        ]
    )
    assert items[0] == ReasoningComplete(ReasoningPart(text="", redacted_data="EmwKAhgBEgy3va3"))


def test_tool_use_is_assembled_from_partial_json() -> None:
    items = run(
        [
            message_start(),
            *text_block(0, "Checking."),
            *tool_block(1, "toolu_01", "get_weather", "", '{"city":', ' "Os', 'lo"}'),
            message_delta("tool_use", output_tokens=30),
            MESSAGE_STOP,
        ]
    )
    assert items[1:5] == [
        ToolCallDelta(0, id="toolu_01", name="get_weather"),
        ToolCallDelta(0, arguments='{"city":'),
        ToolCallDelta(0, arguments=' "Os'),
        ToolCallDelta(0, arguments='lo"}'),
    ]
    (call,) = calls(items)
    assert call.index == 0
    assert call.id == ToolCallId("toolu_01")
    assert call.call.status is CallStatus.OK
    assert call.call.arguments == '{"city": "Oslo"}'
    assert call.call.parsed == {"city": "Oslo"}
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_use")


def test_a_call_without_arguments_is_an_empty_object() -> None:
    items = run([*tool_block(0, "toolu_01", "ping"), message_delta("tool_use"), MESSAGE_STOP])
    (call,) = calls(items)
    assert call.call.status is CallStatus.OK
    assert (call.call.arguments, call.call.parsed) == ("{}", {})


def test_parts_are_emitted_in_block_order_with_thinking_between_calls() -> None:
    items = run(
        [
            message_start(),
            *thinking_block(0, "sig-1", "Plan."),
            *tool_block(1, "toolu_01", "bash", '{"command": "ls"}'),
            *thinking_block(2, "sig-2", "Now the weather."),
            *tool_block(3, "toolu_02", "get_weather", '{"city": "Oslo"}'),
            message_delta("tool_use"),
            MESSAGE_STOP,
        ]
    )
    order = [
        item.part.signature if isinstance(item, ReasoningComplete) else item.id
        for item in items
        if isinstance(item, ReasoningComplete | ToolCallComplete)
    ]
    assert order == ["sig-1", "toolu_01", "sig-2", "toolu_02"]
    assert [call.index for call in calls(items)] == [0, 1]


def test_deltas_of_interleaved_blocks_are_kept_apart() -> None:
    items = run(
        [
            message_start(),
            block_start(0, "thinking", thinking="", signature=""),
            block_start(1, "tool_use", id="toolu_01", name="bash", input={}),
            block_start(2, "tool_use", id="toolu_02", name="get_weather", input={}),
            block_delta(1, "input_json_delta", partial_json='{"comm'),
            block_delta(0, "thinking_delta", thinking="Both "),
            block_delta(2, "input_json_delta", partial_json='{"city": '),
            block_delta(1, "input_json_delta", partial_json='and": "ls"}'),
            block_delta(0, "thinking_delta", thinking="at once."),
            block_delta(2, "input_json_delta", partial_json='"Oslo"}'),
            block_delta(0, "signature_delta", signature="sig"),
            block_stop(2),
            block_stop(0),
            block_stop(1),
            message_delta("tool_use"),
            MESSAGE_STOP,
        ]
    )
    first, second = sorted(calls(items), key=lambda call: call.index)
    assert (first.id, first.call.parsed) == ("toolu_01", {"command": "ls"})
    assert (second.id, second.call.parsed) == ("toolu_02", {"city": "Oslo"})
    assert ReasoningComplete(ReasoningPart(text="Both at once.", signature="sig")) in items
    assert ToolCallDelta(1, arguments='{"city": ') in items


def test_stream_round_trip_reproduces_the_blocks_the_model_sent() -> None:
    items = run(
        [
            message_start(),
            *thinking_block(0, "sig-1", "Plan."),
            *text_block(1, "Listing", " files."),
            *tool_block(2, "toolu_01", "bash", '{"command": "ls"}'),
            block_start(3, "redacted_thinking", data="blob"),
            block_stop(3),
            *thinking_block(4, "sig-2", ""),
            *tool_block(5, "toolu_02", "get_weather", '{"city": "Oslo"}'),
            message_delta("tool_use"),
            MESSAGE_STOP,
        ]
    )
    history = (UserMessage.from_text("go"), to_message(items))
    assert to_wire_messages(history, keep_reasoning=True)[1]["content"] == [
        {"type": "thinking", "thinking": "Plan.", "signature": "sig-1"},
        {"type": "text", "text": "Listing files."},
        {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"command": "ls"}},
        {"type": "redacted_thinking", "data": "blob"},
        {"type": "thinking", "thinking": "", "signature": "sig-2"},
        {"type": "tool_use", "id": "toolu_02", "name": "get_weather", "input": {"city": "Oslo"}},
    ]


def test_invalid_tool_call_is_a_value_with_feedback_not_an_error() -> None:
    items = run(
        [
            *tool_block(0, "toolu_01", "get_weather", '{"town": "Oslo"}'),
            *tool_block(1, "toolu_02", "no_such_tool", "{}"),
            message_delta("tool_use"),
            MESSAGE_STOP,
        ]
    )
    wrong_argument, unknown_tool = calls(items)
    assert wrong_argument.call.status is CallStatus.INVALID
    assert "city" in (wrong_argument.call.error or "")
    assert unknown_tool.call.status is CallStatus.INVALID
    assert items[-1] == Finish(FinishReason.TOOL_CALLS, "tool_use")


def test_call_cut_off_by_the_output_limit_is_rejected_not_repaired() -> None:
    # Eager input streaming: the block is closed although its JSON is incomplete.
    cut = [
        *tool_block(0, "toolu_01", "bash", '{"command": "ls"}'),
        *tool_block(1, "toolu_02", "bash", '{"command": "rm -rf build"'),
        message_delta("max_tokens"),
        MESSAGE_STOP,
    ]
    complete, truncated = calls(run(cut))
    assert complete.call.status is CallStatus.OK
    assert truncated.call.status is CallStatus.INVALID
    assert "cut off" in (truncated.call.error or "")
    assert run(cut)[-1] == Finish(FinishReason.LENGTH, "max_tokens")
    # The same text in a response that was not cut off is repaired as usual.
    repaired = calls(run([*cut[3:6], message_delta("tool_use"), MESSAGE_STOP]))[0]
    assert repaired.call.status is CallStatus.REPAIRED


def test_call_whose_block_never_closed_is_rejected() -> None:
    items = run(
        [
            block_start(0, "tool_use", id="toolu_01", name="bash", input={}),
            block_delta(0, "input_json_delta", partial_json='{"command": "l'),
            message_delta("max_tokens"),
            MESSAGE_STOP,
        ]
    )
    (call,) = calls(items)
    assert call.call.status is CallStatus.INVALID


@pytest.mark.parametrize(
    ("raw", "reason"),
    [
        ("end_turn", FinishReason.STOP),
        ("stop_sequence", FinishReason.STOP),
        ("max_tokens", FinishReason.LENGTH),
        ("model_context_window_exceeded", FinishReason.LENGTH),
        ("refusal", FinishReason.CONTENT_FILTER),
        ("pause_turn", FinishReason.OTHER),
        ("a_future_reason", FinishReason.OTHER),
        # Tool use announced, but no call arrived: the turn just ends.
        ("tool_use", FinishReason.STOP),
    ],
)
def test_stop_reasons(raw: str, reason: FinishReason) -> None:
    items = run([*text_block(0, "x"), message_delta(raw), MESSAGE_STOP])
    assert items[-1] == Finish(reason, raw)


def test_a_call_makes_the_finish_reason_tool_calls_unless_cut_off() -> None:
    tool = tool_block(0, "toolu_01", "ping")
    assert run([*tool, message_delta("end_turn"), MESSAGE_STOP])[-1] == Finish(
        FinishReason.TOOL_CALLS, "end_turn"
    )
    assert run([*tool, MESSAGE_STOP])[-1] == Finish(FinishReason.TOOL_CALLS, None)
    assert run([MESSAGE_STOP])[-1] == Finish(FinishReason.OTHER, None)


def test_unknown_events_blocks_and_deltas_are_ignored() -> None:
    items = run(
        [
            message_start(),
            {"type": "a_future_event", "data": 1},
            block_start(0, "server_tool_use", id="srvtoolu_1", name="web_search", input={}),
            block_delta(0, "input_json_delta", partial_json='{"query": "x"}'),
            block_stop(0),
            block_start(1, "text", text=""),
            block_delta(1, "citations_delta", citation={"type": "char_location"}),
            block_delta(1, "text_delta", text="ok"),
            block_delta(1, "thinking_delta", thinking="wrong kind for this block"),
            block_stop(1),
            block_delta(7, "text_delta", text="no such block"),
            block_stop(7),
            {"type": "content_block_start", "content_block": {"type": "text", "text": "x"}},
            message_delta("end_turn"),
            MESSAGE_STOP,
        ]
    )
    assert [item for item in items if not isinstance(item, UsageReport)] == [
        TextDelta("ok"),
        Finish(FinishReason.STOP, "end_turn"),
    ]


def test_stream_that_ends_without_a_stop_reason_was_cut() -> None:
    assembler = MessageAssembler(TOOLS)
    for event in (message_start(), block_start(0, "text", text=""), PING):
        assembler.accept(event)
    with pytest.raises(ProviderUnavailable, match="ended before the model finished"):
        assembler.finish()


@pytest.mark.parametrize(
    ("kind", "message", "expected"),
    [
        ("overloaded_error", "Overloaded", ProviderUnavailable),
        ("api_error", "Internal server error", ProviderUnavailable),
        ("timeout_error", "Request timed out", ProviderUnavailable),
        ("rate_limit_error", "Too many requests", RateLimited),
        ("invalid_request_error", "prompt is too long: 1200000 tokens", ContextLengthExceeded),
        (
            "invalid_request_error",
            "input length and `max_tokens` exceed context limit: 990000 + 64000 > 1000000",
            ContextLengthExceeded,
        ),
        ("request_too_large", "Request exceeds the maximum size", ContextLengthExceeded),
        ("invalid_request_error", "messages: roles must alternate", ProviderError),
        ("authentication_error", "invalid x-api-key", ProviderError),
    ],
)
def test_error_event_is_raised_as_a_typed_error(
    kind: str, message: str, expected: type[ProviderError]
) -> None:
    assembler = MessageAssembler(TOOLS)
    assembler.accept(message_start())
    with pytest.raises(ProviderError) as caught:
        assembler.accept(error_event(kind, message))
    assert type(caught.value) is expected
    assert kind in str(caught.value)
    assert message[:20] in str(caught.value)


def test_error_without_details_still_maps() -> None:
    assert type(error_from_event({"type": "error"})) is ProviderError
    assert type(error_from_event({"type": "error", "error": "boom"})) is ProviderError


def test_whole_message_is_converted_like_a_stream() -> None:
    message = {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Plan.", "signature": "sig"},
            {"type": "text", "text": "Hello."},
            {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"command": "ls"}},
            {"type": "tool_use", "id": "toolu_02", "name": "ping", "input": {}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }
    assembler = MessageAssembler(TOOLS)
    items = assembler.accept_message(message) + assembler.finish()
    assert items[:3] == [
        ReasoningDelta("Plan."),
        ReasoningComplete(ReasoningPart(text="Plan.", signature="sig")),
        TextDelta("Hello."),
    ]
    assert [(call.id, call.call.parsed) for call in calls(items)] == [
        ("toolu_01", {"command": "ls"}),
        ("toolu_02", {}),
    ]
    assert items[-2:] == [
        UsageReport(Usage(input_tokens=10, output_tokens=20)),
        Finish(FinishReason.TOOL_CALLS, "tool_use"),
    ]
    with pytest.raises(ProviderError, match="overloaded_error"):
        MessageAssembler(TOOLS).accept_message(error_event("overloaded_error", "Overloaded"))
