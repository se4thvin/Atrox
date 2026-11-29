import gc
import json
import math
import random
import sys
from enum import Enum, IntEnum
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
from pydantic import ValidationError

from atrox.core import (
    AssistantMessage,
    Message,
    ReasoningPart,
    SerializationError,
    SystemMessage,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    ToolResult,
    ToolSpec,
    Usage,
    UserMessage,
    canonical_json,
    dump_message,
    dump_messages,
    load_message,
    load_messages,
)
from atrox.core.serialization import MAX_JSON_DEPTH, nested_deeper_than

CALL_ID = ToolCallId("call_1")


def conversation() -> tuple[Message, ...]:
    return (
        SystemMessage.from_text("You are ATROX."),
        UserMessage.from_text("List the files — naïve ünïcödé 🙂"),
        AssistantMessage(
            content=(
                ReasoningPart(text="I should run ls."),
                TextPart(text="Running ls."),
                ToolCallPart(
                    id=CALL_ID,
                    name="bash",
                    arguments='{"command": "ls",  "timeout": 5}',
                    parsed={"command": "ls", "timeout": 5},
                ),
            )
        ),
        ToolMessage.from_text(CALL_ID, "a.txt\nb.txt"),
        AssistantMessage(content=(TextPart(text="Two files."),)),
    )


# --- message model -----------------------------------------------------------------


def test_text_helpers() -> None:
    system, user, assistant, tool, final = conversation()
    assert isinstance(assistant, AssistantMessage)
    assert isinstance(final, AssistantMessage)
    assert isinstance(tool, ToolMessage)
    assert system.text == "You are ATROX."
    assert user.text.startswith("List the files")
    assert assistant.text == "Running ls."
    assert assistant.reasoning == "I should run ls."
    assert [call.name for call in assistant.tool_calls] == ["bash"]
    assert final.tool_calls == ()
    assert tool.text == "a.txt\nb.txt"
    assert tool.tool_call_id == assistant.tool_calls[0].id
    assert not tool.is_error
    assert ToolMessage.from_text(CALL_ID, "boom", is_error=True).is_error
    assert AssistantMessage().content == ()


def test_roles_and_part_tags() -> None:
    assert [m.role for m in conversation()] == ["system", "user", "assistant", "tool", "assistant"]
    assert TextPart(text="x").type == "text"
    assert ReasoningPart(text="x").type == "reasoning"
    assert ReasoningPart(text="x", signature="sig").signature == "sig"
    assert ToolCallPart(id=CALL_ID, name="n", arguments="{").parsed is None


def test_models_are_frozen_and_compare_by_value() -> None:
    message = UserMessage.from_text("hi")
    assert message == UserMessage.from_text("hi")
    assert message != UserMessage.from_text("ho")
    with pytest.raises(ValidationError):
        message.content = ()  # type: ignore[misc]
    with pytest.raises(ValidationError):
        TextPart(text="x").text = "y"  # type: ignore[misc]


def test_unknown_fields_and_wrong_parts_are_rejected() -> None:
    with pytest.raises(ValidationError):
        TextPart.model_validate({"type": "text", "text": "x", "colour": "red"})
    with pytest.raises(ValidationError):
        UserMessage.model_validate({"role": "user", "content": [{"type": "tool_call"}]})
    with pytest.raises(ValidationError):
        AssistantMessage.model_validate({"content": [{"type": "image", "url": "x"}]})


def test_tool_call_keeps_raw_arguments_verbatim() -> None:
    raw = '{"b": 1,   "a": [1.50, 2]}'
    part = ToolCallPart(id=CALL_ID, name="t", arguments=raw, parsed=json.loads(raw))
    restored = load_message(dump_message(AssistantMessage(content=(part,))))
    assert isinstance(restored, AssistantMessage)
    assert restored.tool_calls[0].arguments == raw
    assert restored.tool_calls[0].parsed == {"a": [1.5, 2], "b": 1}


def test_tool_spec() -> None:
    schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    spec = ToolSpec(name="read", description="Read a file.", parameters=schema)
    assert spec.annotations is None
    assert ToolSpec(
        name="read", description="", parameters=schema, annotations={"readOnlyHint": True}
    ).annotations == {"readOnlyHint": True}
    with pytest.raises(ValidationError):
        ToolSpec(name="", description="x", parameters={})
    assert canonical_json(spec) == (
        '{"annotations":null,"description":"Read a file.","name":"read","parameters":'
        '{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"}}'
    )


def test_tool_result_is_a_value() -> None:
    ok = ToolResult.ok("done", exit_code=0, raw_output_path=".agent/logs/out/1.log")
    assert not ok.is_error
    assert ok.metadata == {"exit_code": 0, "raw_output_path": ".agent/logs/out/1.log"}
    failed = ToolResult.error("exit 2", exit_code=2)
    assert failed.is_error
    assert failed.metadata["exit_code"] == 2
    assert ToolResult(content="x").metadata == {}
    assert ToolResult(content="x") == ToolResult.ok("x")


def test_usage() -> None:
    assert Usage() == Usage(
        input_tokens=None,
        output_tokens=None,
        cached_input_tokens=None,
        reasoning_tokens=None,
        cache_creation_input_tokens=None,
    )
    usage = Usage(input_tokens=1200, output_tokens=80, cached_input_tokens=1000, reasoning_tokens=5)
    assert usage.cached_input_tokens == 1000
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1)


# --- canonical_json ----------------------------------------------------------------


def test_canonical_form() -> None:
    value = {"b": [1, 2.5, True, None], "a": {"z": "é\n", "y": (1, 2)}}
    assert canonical_json(value) == '{"a":{"y":[1,2],"z":"é\\n"},"b":[1,2.5,true,null]}'


def test_scalars() -> None:
    assert canonical_json(None) == "null"
    assert canonical_json(True) == "true"
    assert canonical_json(3) == "3"
    assert canonical_json("ü") == '"ü"'
    assert canonical_json([]) == "[]"
    assert canonical_json({}) == "{}"


def test_float_formatting_is_stable() -> None:
    assert canonical_json(0.1) == "0.1"
    assert canonical_json(1.0) == "1.0"
    assert canonical_json(1e22) == "1e+22"
    assert canonical_json(0.1 + 0.2) == "0.30000000000000004"
    assert canonical_json(-0.0) == "0.0"
    assert canonical_json([1.5, 1.50, 3 / 2]) == "[1.5,1.5,1.5]"


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected(bad: float) -> None:
    with pytest.raises(SerializationError, match=r"\$\.x\[1\]: .* not representable"):
        canonical_json({"x": [1.0, bad]})


def test_enums_and_models() -> None:
    class Colour(Enum):
        RED = "red"

    class Level(IntEnum):
        HIGH = 3

    assert canonical_json({"c": Colour.RED, "l": Level.HIGH}) == '{"c":"red","l":3}'
    assert canonical_json(TextPart(text="x")) == '{"text":"x","type":"text"}'
    assert canonical_json([Usage(input_tokens=1)]) == (
        '[{"cache_creation_input_tokens":null,"cached_input_tokens":null,"input_tokens":1,'
        '"output_tokens":null,"reasoning_tokens":null}]'
    )


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({1: "a"}, r"\$: object key 1 is not a string"),
        ({"a": {None: 1}}, r"\$\.a: object key None is not a string"),
        ({"s": {1, 2}}, r"\$\.s: set has no deterministic"),
        ({"b": b"raw"}, r"\$\.b: bytes has no deterministic"),
        ([Path("x")], r"\$\[0\]: \w*Path has no deterministic"),
        (object(), r"\$: object has no deterministic"),
        ("\ud800", "not valid Unicode"),
    ],
)
def test_unsupported_values_are_rejected(bad: object, message: str) -> None:
    with pytest.raises(SerializationError, match=message):
        canonical_json(bad)


def test_cycles_are_rejected() -> None:
    loop: dict[str, Any] = {}
    loop["self"] = loop
    with pytest.raises(SerializationError, match="cycle"):
        canonical_json(loop)


def _nested(levels: int) -> dict[str, Any]:
    value: dict[str, Any] = {"type": "string"}
    for _ in range(levels):
        value = {"type": "object", "properties": {"x": value}}
    return value  # 2 * levels + 1 objects deep


def _stack_depth() -> int:
    frame: FrameType | None = sys._getframe()
    depth = 0
    while frame is not None:
        frame, depth = frame.f_back, depth + 1
    return depth


def test_nesting_is_bounded_by_a_check_not_by_the_recursion_limit() -> None:
    # The walk must stop at MAX_JSON_DEPTH with stack to spare, so give it only a
    # little more than that: reaching the interpreter's limit would raise
    # RecursionError here instead of SerializationError.
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + MAX_JSON_DEPTH + 60)
    try:
        assert json.loads(canonical_json(_nested((MAX_JSON_DEPTH - 1) // 2)))
        with pytest.raises(SerializationError, match=f"deeper than {MAX_JSON_DEPTH}") as caught:
            canonical_json(_nested(5_000))
        with pytest.raises(SerializationError, match="deeper than"):
            canonical_json([[[[{"x": _nested(MAX_JSON_DEPTH)}]]]])
    finally:
        sys.setrecursionlimit(saved)
    assert caught.value.__cause__ is None


def test_nested_deeper_than_walks_without_recursion() -> None:
    assert not nested_deeper_than("x", 0)
    assert not nested_deeper_than({"a": [1]}, 2)
    assert nested_deeper_than({"a": [1]}, 1)
    assert nested_deeper_than([[], [[[]]]], 3)
    saved = sys.getrecursionlimit()
    sys.setrecursionlimit(_stack_depth() + 30)
    try:
        assert nested_deeper_than(_nested(50_000), 64)
        assert not nested_deeper_than(_nested(31), 64)
    finally:
        sys.setrecursionlimit(saved)
    loop: dict[str, Any] = {}
    loop["self"] = loop
    assert nested_deeper_than(loop, 1_000)


class _Finalized:
    """Cyclic garbage whose finalizer needs a few frames, like a transport's close."""

    def __init__(self, depths: list[int]) -> None:
        self.cycle = self
        self.depths = depths

    def __del__(self) -> None:
        def nest(n: int) -> int:
            return nest(n - 1) if n else 0

        nest(20)
        self.depths.append(_stack_depth())


def test_finalizers_have_stack_left_while_a_hostile_value_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Issue #67: rejecting a 5000-level MCP schema used to recurse until
    # RecursionError. A garbage collection that happened to start at that depth
    # (when depends on what ran before) ran finalizers with no stack left; they
    # failed as "unraisable" exceptions and their clean-up was lost. Sweep the
    # collection point across the whole walk.
    unraisable: list[str] = []
    monkeypatch.setattr(sys, "unraisablehook", lambda u: unraisable.append(repr(u.exc_value)))
    depths: list[int] = []
    hostile = _nested(5_000)
    saved = gc.get_threshold()
    try:
        for threshold in range(1, 4_000, 4):
            gc.collect(0)
            gc.disable()
            for _ in range(3):
                _Finalized(depths)
            gc.set_threshold(threshold)
            gc.enable()
            with pytest.raises(SerializationError):
                canonical_json(hostile)
    finally:
        gc.set_threshold(*saved)
        gc.enable()
        gc.collect()
    assert unraisable == []
    assert depths  # the finalizers did run during the walks


def test_output_is_valid_json_that_round_trips() -> None:
    value = {"k": [1, 2.5, "x", None, {"n": -3}], "ü": "🙂"}
    assert json.loads(canonical_json(value)) == value


def _random_json(rng: random.Random, depth: int = 0) -> Any:  # noqa: PLR0911
    kinds = ["int", "float", "str", "bool", "none"]
    if depth < 4:
        kinds += ["list", "dict", "dict"]
    kind = rng.choice(kinds)
    if kind == "int":
        return rng.randint(-(10**12), 10**12)
    if kind == "float":
        return rng.choice([rng.uniform(-1e6, 1e6), rng.random(), float(rng.randint(-5, 5)), 1e-7])
    if kind == "str":
        return "".join(rng.choice('aZ0 _-é√語🙂"\\\n\t') for _ in range(rng.randint(0, 12)))
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "none":
        return None
    if kind == "list":
        return [_random_json(rng, depth + 1) for _ in range(rng.randint(0, 5))]
    return {
        f"k{rng.randint(0, 50)}{rng.choice('abé')}": _random_json(rng, depth + 1)
        for _ in range(rng.randint(0, 6))
    }


def _reshuffled(value: Any, rng: random.Random) -> Any:
    """Return an equal value built differently: new key order, lists as tuples."""
    if isinstance(value, dict):
        items = list(value.items())
        rng.shuffle(items)
        return {key: _reshuffled(item, rng) for key, item in items}
    if isinstance(value, list):
        return tuple(_reshuffled(item, rng) for item in value)
    return value


@pytest.mark.parametrize("seed", range(40))
def test_property_same_value_gives_identical_bytes(seed: int) -> None:
    rng = random.Random(seed)
    value = _random_json(rng)
    expected = canonical_json(value).encode("utf-8")
    for _ in range(5):
        assert canonical_json(_reshuffled(value, rng)).encode("utf-8") == expected
    # Canonical form is a fixed point: parsing and re-serialising changes nothing.
    assert canonical_json(json.loads(expected)).encode("utf-8") == expected
    assert json.loads(expected) == value


# --- message dump / load -----------------------------------------------------------


def test_dump_message_golden() -> None:
    assert dump_message(ToolMessage.from_text(CALL_ID, "ok")) == (
        '{"content":[{"text":"ok","type":"text"}],"is_error":false,'
        '"role":"tool","tool_call_id":"call_1"}'
    )
    assert dump_message(UserMessage.from_text("héllo")) == (
        '{"content":[{"text":"héllo","type":"text"}],"role":"user"}'
    )


def test_message_round_trip_is_lossless_and_byte_stable() -> None:
    for message in conversation():
        dumped = dump_message(message)
        assert "\n" not in dumped
        restored = load_message(dumped)
        assert restored == message
        assert type(restored) is type(message)
        assert dump_message(restored) == dumped
        assert load_message(dumped.encode("utf-8")) == message


def test_messages_round_trip() -> None:
    messages = conversation()
    dumped = dump_messages(messages)
    assert dumped == dump_messages(list(messages)) == dump_messages(iter(messages))
    assert load_messages(dumped) == messages
    assert dump_messages(load_messages(dumped)) == dumped
    assert dumped == "[" + ",".join(dump_message(m) for m in messages) + "]"
    assert dump_messages(()) == "[]"
    assert load_messages("[]") == ()


def test_dump_does_not_depend_on_how_the_message_was_built() -> None:
    built = AssistantMessage(content=(TextPart(text="hi"),))
    validated = AssistantMessage.model_validate(
        {"content": [{"text": "hi", "type": "text"}], "role": "assistant"}
    )
    parsed = load_message('{"role": "assistant",\n "content": [{"type": "text", "text": "hi"}]}')
    assert dump_message(built) == dump_message(validated) == dump_message(parsed)


@pytest.mark.parametrize(
    "data",
    [
        "not json",
        '{"role":"wizard","content":[]}',
        '{"role":"user"}',
        '{"role":"user","content":[{"type":"text","text":"x"}],"extra":1}',
        '{"role":"tool","content":[]}',
    ],
)
def test_load_message_rejects_bad_data(data: str) -> None:
    with pytest.raises(SerializationError, match="invalid message: "):
        load_message(data)


def test_load_messages_rejects_bad_data() -> None:
    with pytest.raises(SerializationError, match=r"invalid message list: 0\.user\.content"):
        load_messages('[{"role":"user"}]')
    with pytest.raises(SerializationError, match="invalid message list"):
        load_messages('{"role":"user"}')
