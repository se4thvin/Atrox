from datetime import UTC, datetime

import pytest

from atrox.core import ContextLengthExceeded, ProviderError, ProviderUnavailable, RateLimited
from atrox.providers.errormap import (
    error_from_payload,
    error_from_status,
    error_message,
    is_context_length_message,
    parse_retry_after,
)
from atrox.providers.sse import LineSplitter, SseDecoder, SseEvent

NOW = datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)

# observed: LM Studio sends this as `event: error` inside a 200 response
LM_STUDIO_OVERFLOW = (
    'Engine protocol predict request returned 400: {"error":{"code":400,"message":"request '
    "(40052 tokens) exceeds the available context size (32768 tokens), try increasing it"
    '","type":"exceed_context_size_error","n_prompt_tokens":40052,"n_ctx":32768}}'
)

CONTEXT_MESSAGES = [
    LM_STUDIO_OVERFLOW,
    # llama-server
    '{"error":{"code":400,"message":"the request exceeds the available context size, try '
    'increasing it","type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":8192}}',
    # OpenAI
    "This model's maximum context length is 128000 tokens. However, your messages resulted "
    "in 130001 tokens. Please reduce the length of the messages.",
    '{"error":{"message":"...","type":"invalid_request_error","code":"context_length_exceeded"}}',
    # LM Studio, older wording
    "Trying to keep the first 5000 tokens when context the overflows. However, the model is "
    "loaded with context length of only 4096 tokens",
    "The number of tokens to keep from the initial prompt is greater than the context length.",
    # vLLM
    "This model's maximum context length is 32768 tokens. However, you requested 40000 tokens",
    "prompt is too long: 210000 tokens > 200000 maximum",
    "Context overflow: the conversation no longer fits",
    "Input has too many tokens for this model",
]


@pytest.mark.parametrize("text", CONTEXT_MESSAGES)
def test_context_length_messages_are_recognised(text: str) -> None:
    assert is_context_length_message(text)
    error = error_from_status(400, {}, text, NOW)
    assert isinstance(error, ContextLengthExceeded)
    assert error.status_code == 400
    # llama.cpp has reported this with a 500 too: the message decides, not the status.
    assert isinstance(error_from_status(500, {}, text, NOW), ContextLengthExceeded)


@pytest.mark.parametrize(
    "text",
    [
        "Invalid API key",
        "model not found",
        "Unexpected token in JSON",
        "the context was cancelled",
        "",
    ],
)
def test_other_messages_are_not_context_errors(text: str) -> None:
    assert not is_context_length_message(text)


def test_status_mapping() -> None:
    limited = error_from_status(429, {"retry-after": "7"}, '{"error":"slow down"}', NOW)
    assert isinstance(limited, RateLimited)
    assert limited.retry_after == 7.0
    assert limited.status_code == 429
    assert "slow down" in str(limited)

    for status in (408, 500, 502, 503, 504):
        error = error_from_status(status, {}, "oops", NOW)
        assert isinstance(error, ProviderUnavailable)
        assert error.status_code == status

    for status in (400, 401, 403, 404, 422):
        error = error_from_status(status, {}, '{"error":{"message":"bad"}}', NOW)
        assert type(error) is ProviderError
        assert error.status_code == status
        assert str(error) == f"model server returned HTTP {status}: bad"

    assert str(error_from_status(500, {}, "", NOW)) == "model server returned HTTP 500"
    assert len(str(error_from_status(500, {}, "x" * 5000, NOW))) < 600


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({}, None),
        ({"retry-after": "3"}, 3.0),
        ({"retry-after": "1.5"}, 1.5),
        ({"retry-after": "-4"}, 0.0),
        ({"retry-after": "soon"}, None),
        ({"retry-after": "nan"}, None),
        ({"retry-after": "inf"}, None),
        ({"retry-after": "Thu, 01 Jan 2026 12:00:30 GMT"}, 30.0),
        ({"retry-after": "Thu, 01 Jan 2026 11:00:00 GMT"}, 0.0),
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        ({"retry-after-ms": "x", "retry-after": "9"}, 9.0),
    ],
)
def test_retry_after(headers: dict[str, str], expected: float | None) -> None:
    assert parse_retry_after(headers, NOW) == expected


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (
            {"error": {"message": "boom", "type": "server_error", "code": 500}},
            "boom / server_error",
        ),
        ({"error": "plain"}, "plain"),
        ({"message": "top"}, "top"),
        ({"detail": "fastapi"}, "fastapi"),
        ({"error": {}}, None),
        ({"ok": True}, None),
        (["not", "a", "mapping"], None),
    ],
)
def test_error_message(payload: object, expected: str | None) -> None:
    assert error_message(payload) == expected


def test_stream_error_payloads() -> None:
    overflow = error_from_payload({"error": {"message": LM_STUDIO_OVERFLOW}})
    assert isinstance(overflow, ContextLengthExceeded)
    assert "exceeds the available context size" in str(overflow)
    other = error_from_payload({"error": {"message": "model crashed"}})
    assert type(other) is ProviderError
    assert str(other) == "model server reported an error: model crashed"


# --- SSE ------------------------------------------------------------------------------


def decode(lines: list[str]) -> list[SseEvent]:
    decoder = SseDecoder()
    events = [event for line in lines if (event := decoder.feed(line)) is not None]
    last = decoder.flush()
    return events + ([last] if last is not None else [])


def test_events_are_split_on_blank_lines() -> None:
    assert decode(["data: one", "", "data: two", ""]) == [
        SseEvent("message", "one"),
        SseEvent("message", "two"),
    ]


def test_event_names_comments_and_unknown_fields() -> None:
    lines = [
        ": keep-alive",
        "event: error",
        "id: 7",
        "retry: 100",
        'data: {"x":1}',
        "",
        "data:y",
        "",
    ]
    assert decode(lines) == [SseEvent("error", '{"x":1}'), SseEvent("message", "y")]


def test_multi_line_data_and_unterminated_last_event() -> None:
    assert decode(["data: a", "data:  b", "", "event: x", "data: tail"]) == [
        SseEvent("message", "a\n b"),
        SseEvent("x", "tail"),
    ]


def test_blank_lines_without_data_produce_nothing() -> None:
    assert decode(["", "", "event: lonely", "", "data: z", ""]) == [SseEvent("message", "z")]


# --- line splitting -------------------------------------------------------------------


def lines_of(parts: list[bytes]) -> list[str]:
    splitter = LineSplitter()
    return [line for part in parts for line in splitter.feed(part)] + splitter.flush()


def test_lines_end_only_at_sse_line_endings() -> None:
    assert lines_of([b"a\nb\r\nc\rd\n\ne"]) == ["a", "b", "c", "d", "", "e"]
    # these are line breaks for str.splitlines, but not in an event stream
    text = "x\u2028y\u2029z\u0085w\x0bv\x0cu\x1ct"
    assert lines_of([text.encode() + b"\n"]) == [text]


def test_lines_survive_any_split_of_the_bytes() -> None:
    raw = "data: h\xe9llo \U0001f600\r\n\r\ndata: two\rdata: three\n".encode()
    expected = ["data: h\xe9llo \U0001f600", "", "data: two", "data: three"]
    for cut in range(len(raw) + 1):
        assert lines_of([raw[:cut], raw[cut:]]) == expected, cut
    assert lines_of([bytes([byte]) for byte in raw]) == expected


def test_trailing_carriage_return_and_unterminated_line() -> None:
    assert lines_of([b"a\r"]) == ["a"]
    assert lines_of([b"a\r", b"\nb"]) == ["a", "b"]
    assert lines_of([b"a\r", b"b"]) == ["a", "b"]
    assert lines_of([b""]) == []


def test_byte_order_mark_and_invalid_bytes() -> None:
    assert lines_of([b"\xef\xbb\xbfdata: x\n", b"\xef\xbb\xbfy\n"]) == ["data: x", "\ufeffy"]
    assert lines_of([b"bad \xff byte\n"]) == ["bad \ufffd byte"]
