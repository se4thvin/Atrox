import dataclasses

import pytest
from provider_fixtures import TOOLS

from atrox.core import (
    AssistantMessage,
    ConfigError,
    Message,
    ProviderConfig,
    ReasoningPart,
    SystemMessage,
    TextPart,
    ToolCallId,
    ToolCallPart,
    ToolMessage,
    UserMessage,
    canonical_json,
)
from atrox.providers import (
    GENERIC,
    QWEN3,
    CallFormat,
    ModelProfile,
    StreamSettings,
    ThinkingControl,
    ThinkingEffort,
    estimate_request_tokens,
    estimate_text_tokens,
    select_profile,
)
from atrox.providers.wire import build_request, to_wire_messages, to_wire_tools

# --- profiles -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_id",
    [
        "huihui-qwen3.8-27b-abliterated",
        "Qwen/Qwen3-Coder-30B-A3B-Instruct",
        "qwen3",
        "qwen-3-max",
        "QWEN_3.6",
    ],
)
def test_qwen3_is_selected_by_model_id(model_id: str) -> None:
    assert select_profile(None, model_id) is QWEN3
    assert select_profile("auto", model_id) is QWEN3


@pytest.mark.parametrize("model_id", ["gpt-4o", "qwen2.5-coder-32b", "llama-3.3-70b", "", None])
def test_other_models_get_the_generic_profile(model_id: str | None) -> None:
    assert select_profile(None, model_id) is GENERIC


def test_a_configured_name_wins_over_the_model_id() -> None:
    assert select_profile("generic", "qwen3.8-27b") is GENERIC
    assert select_profile("qwen3", "gpt-4o") is QWEN3
    assert select_profile("qwen3", None) is QWEN3


def test_unknown_profile_name_is_a_config_error() -> None:
    with pytest.raises(ConfigError, match=r"unknown model profile 'qwen9'.*auto, generic, qwen3"):
        select_profile("qwen9", "qwen3")


def test_custom_profiles_can_be_selected() -> None:
    custom = ModelProfile(name="mine", id_patterns=(r"^my-model",))
    assert select_profile(None, "My-Model-7b", (custom, GENERIC)) is custom
    assert select_profile("mine", None, (custom,)) is custom
    assert select_profile(None, "other", (custom,)) is GENERIC


def test_profiles_are_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        QWEN3.name = "x"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        QWEN3.sampling_thinking.temperature = 0.0  # type: ignore[misc]


def test_qwen3_profile_values() -> None:
    thinking = QWEN3.sampling(ThinkingEffort.LOW)
    assert (thinking.temperature, thinking.top_p, thinking.top_k) == (1.0, 0.95, 20)
    assert QWEN3.sampling(None) == thinking
    off = QWEN3.sampling(ThinkingEffort.OFF)
    assert (off.temperature, off.top_p, off.top_k) == (0.7, 0.8, 20)
    assert QWEN3.keep_reasoning_in_history
    assert QWEN3.leaked_call_formats[0] is CallFormat.QWEN_XML
    assert QWEN3.output_reserve < QWEN3.context_window
    assert not GENERIC.keep_reasoning_in_history
    assert GENERIC.thinking_controls == ()
    assert GENERIC.default_thinking is None


# --- messages -------------------------------------------------------------------------

CALL = ToolCallPart(
    id=ToolCallId("call_1"),
    name="get_weather",
    arguments='{"unit":"c", "city":"Paris"}',
    parsed={"unit": "c", "city": "Paris"},
)
HISTORY: tuple[Message, ...] = (
    SystemMessage.from_text("You are helpful."),
    UserMessage(content=(TextPart(text="Weather "), TextPart(text="in Paris?"))),
    AssistantMessage(
        content=(
            ReasoningPart(text="I should call the tool."),
            TextPart(text="Checking."),
            CALL,
        )
    ),
    ToolMessage.from_text(ToolCallId("call_1"), "18C, cloudy"),
    AssistantMessage(content=(ReasoningPart(text="Done."), TextPart(text="It is 18C."))),
)


def test_messages_are_converted_with_reasoning_kept() -> None:
    assert to_wire_messages(HISTORY, keep_reasoning=True) == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "reasoning_content": "I should call the tool.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    # byte for byte what the model wrote, not re-serialised
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"unit":"c", "city":"Paris"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "18C, cloudy"},
        {"role": "assistant", "content": "It is 18C.", "reasoning_content": "Done."},
    ]


def test_reasoning_is_stripped_when_the_profile_says_so() -> None:
    wire = to_wire_messages(HISTORY, keep_reasoning=False)
    assert all("reasoning_content" not in message for message in wire)
    assert wire[2]["content"] == "Checking."


def test_assistant_with_only_a_tool_call_has_empty_content() -> None:
    wire = to_wire_messages([AssistantMessage(content=(CALL,))], keep_reasoning=True)
    assert wire[0]["content"] == ""
    assert "reasoning_content" not in wire[0]


@pytest.mark.parametrize(
    ("arguments", "parsed", "sent"),
    [
        # repaired call: the raw text is not JSON, so the repaired value is sent
        ("{'command': 'ls',}", {"command": "ls"}, '{"command":"ls"}'),
        # never usable: an empty object keeps the server's template working
        ("ls -la", None, "{}"),
        ('["ls"]', None, "{}"),
        # valid JSON object that failed validation is still replayed as written
        ('{"timeout": 5}', None, '{"timeout": 5}'),
    ],
)
def test_arguments_that_are_not_a_json_object_are_replaced_on_replay(
    arguments: str, parsed: dict[str, object] | None, sent: str
) -> None:
    call = ToolCallPart(id=ToolCallId("c"), name="bash", arguments=arguments, parsed=parsed)
    wire = to_wire_messages([AssistantMessage(content=(call,))], keep_reasoning=False)
    assert wire[0]["tool_calls"][0]["function"]["arguments"] == sent


def test_tools_keep_their_order_and_drop_annotations() -> None:
    wire = to_wire_tools(TOOLS)
    assert [tool["function"]["name"] for tool in wire] == [spec.name for spec in TOOLS]
    assert wire[0] == {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command.",
            "parameters": TOOLS[0].parameters,
        },
    }


# --- request body ---------------------------------------------------------------------


def test_qwen3_request_defaults() -> None:
    body = build_request(
        HISTORY[:2], TOOLS[:1], model="qwen3.8", profile=QWEN3, settings=StreamSettings()
    )
    assert body == {
        "model": "qwen3.8",
        "messages": to_wire_messages(HISTORY[:2], keep_reasoning=True),
        "tools": to_wire_tools(TOOLS[:1]),
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": True},
    }


def test_thinking_off_switches_sampling_and_both_controls() -> None:
    settings = StreamSettings(thinking=ThinkingEffort.OFF, max_output_tokens=256)
    body = build_request(HISTORY[:2], (), model=None, profile=QWEN3, settings=settings)
    assert body["reasoning_effort"] == "none"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.7, 0.8, 20)
    assert body["max_tokens"] == 256
    assert "model" not in body
    assert "tools" not in body
    assert "tool_choice" not in body


@pytest.mark.parametrize(
    ("effort", "wire"),
    [(ThinkingEffort.LOW, "low"), (ThinkingEffort.MEDIUM, "medium"), (ThinkingEffort.HIGH, "high")],
)
def test_effort_levels(effort: ThinkingEffort, wire: str) -> None:
    body = build_request(
        HISTORY[:2], (), model=None, profile=QWEN3, settings=StreamSettings(thinking=effort)
    )
    assert body["reasoning_effort"] == wire
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_settings_override_profile_sampling() -> None:
    settings = StreamSettings(
        temperature=0.2, top_p=0.5, top_k=5, stop=("</s>",), tool_choice="required"
    )
    body = build_request(HISTORY[:2], TOOLS, model="m", profile=QWEN3, settings=settings)
    assert (body["temperature"], body["top_p"], body["top_k"]) == (0.2, 0.5, 5)
    assert body["stop"] == ["</s>"]
    assert body["tool_choice"] == "required"


def test_response_format_and_grammar_are_passed_through() -> None:
    schema = {"type": "json_schema", "json_schema": {"name": "call", "schema": {"type": "object"}}}
    settings = StreamSettings(response_format=schema, grammar='root ::= "yes" | "no"')
    body = build_request(HISTORY[:2], (), model=None, profile=GENERIC, settings=settings)
    assert body["response_format"] == schema
    assert body["grammar"] == 'root ::= "yes" | "no"'
    plain = build_request(HISTORY[:2], (), model=None, profile=GENERIC, settings=StreamSettings())
    assert "response_format" not in plain
    assert "grammar" not in plain


def test_the_default_config_profile_selects_by_model_id() -> None:
    assert select_profile(ProviderConfig().profile, "qwen3.8-27b") is QWEN3
    assert select_profile(ProviderConfig().profile, "gpt-4o") is GENERIC


def test_generic_request_sends_nothing_model_specific() -> None:
    settings = StreamSettings(thinking=ThinkingEffort.HIGH)
    body = build_request(HISTORY, (), model="gpt-4o", profile=GENERIC, settings=settings)
    assert sorted(body) == ["messages", "model", "stream", "stream_options"]
    assert all("reasoning_content" not in message for message in body["messages"])


def test_single_thinking_control() -> None:
    profile = dataclasses.replace(QWEN3, thinking_controls=(ThinkingControl.ENABLE_THINKING,))
    body = build_request(HISTORY[:2], (), model=None, profile=profile, settings=StreamSettings())
    assert "reasoning_effort" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_request_serialisation_is_deterministic_and_prefix_stable() -> None:
    def encode(messages: tuple[Message, ...]) -> str:
        return canonical_json(to_wire_messages(messages, keep_reasoning=True))

    first = build_request(HISTORY, TOOLS, model="m", profile=QWEN3, settings=StreamSettings())
    second = build_request(HISTORY, TOOLS, model="m", profile=QWEN3, settings=StreamSettings())
    assert canonical_json(first) == canonical_json(second)
    # Appending a message never changes how the earlier ones are written.
    assert encode(HISTORY)[:-1].startswith(encode(HISTORY[:3])[:-1])


# --- token estimates ------------------------------------------------------------------


def test_text_estimate() -> None:
    assert estimate_text_tokens("") == 0
    assert estimate_text_tokens("a") == 1
    assert estimate_text_tokens("a" * 32) == 10
    assert estimate_text_tokens("é" * 16) == 10  # counted in UTF-8 bytes


def test_request_estimate_grows_with_content() -> None:
    base = estimate_request_tokens(HISTORY[:2])
    assert base > 0
    with_call = estimate_request_tokens(HISTORY)
    assert with_call > base
    assert estimate_request_tokens(HISTORY, TOOLS) > with_call
    assert estimate_request_tokens(HISTORY, include_reasoning=False) < with_call
