"""Neutral messages -> Anthropic Messages request bodies."""

import copy
from typing import Any

import pytest
from provider_fixtures import TOOLS

from atrox.core import (
    AssistantMessage,
    Message,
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
    CLAUDE,
    CLAUDE_BETWEEN_TOOLS,
    CLAUDE_LEGACY,
    CLAUDE_SWITCHABLE,
    GENERIC,
    ModelProfile,
    StreamSettings,
    ThinkingEffort,
)
from atrox.providers.anthropic_wire import (
    build_request,
    to_wire_messages,
    to_wire_system,
    to_wire_tools,
)

CALL_A = ToolCallId("toolu_01A")
CALL_B = ToolCallId("toolu_01B")
SETTINGS = StreamSettings()
CACHE = {"type": "ephemeral"}

HISTORY: tuple[Message, ...] = (
    SystemMessage.from_text("You are ATROX."),
    SystemMessage.from_text("Project notes."),
    UserMessage.from_text("List the files, then the weather."),
    AssistantMessage(
        content=(
            ReasoningPart(text="Two calls.", signature="sig-1"),
            TextPart(text="On it."),
            ToolCallPart(
                id=CALL_A, name="bash", arguments='{"command": "ls"}', parsed={"command": "ls"}
            ),
            ReasoningPart(text="", redacted_data="opaque-blob"),
            ToolCallPart(
                id=CALL_B, name="get_weather", arguments='{"city":"Oslo"}', parsed={"city": "Oslo"}
            ),
        )
    ),
    ToolMessage.from_text(CALL_A, "a.py\nb.py"),
    ToolMessage.from_text(CALL_B, "service down", is_error=True),
    UserMessage.from_text("Also say hi."),
)


def body(
    messages: tuple[Message, ...] = HISTORY,
    *,
    tools: tuple[Any, ...] = TOOLS,
    profile: ModelProfile = CLAUDE,
    settings: StreamSettings = SETTINGS,
    prompt_caching: bool = False,
) -> dict[str, Any]:
    return build_request(
        messages,
        tools,
        model="claude-opus-5-5",
        profile=profile,
        settings=settings,
        prompt_caching=prompt_caching,
    )


# --- messages -------------------------------------------------------------------------


def test_leading_system_messages_become_the_top_level_system_field() -> None:
    assert to_wire_system(HISTORY) == [
        {"type": "text", "text": "You are ATROX."},
        {"type": "text", "text": "Project notes."},
    ]
    request = body()
    assert request["system"] == to_wire_system(HISTORY)
    assert [message["role"] for message in request["messages"]] == ["user", "assistant", "user"]
    assert "system" not in body((UserMessage.from_text("hi"),))


def test_history_round_trip_keeps_block_order_signatures_and_redacted_data() -> None:
    wire = to_wire_messages(HISTORY, keep_reasoning=True)
    assert wire[1] == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Two calls.", "signature": "sig-1"},
            {"type": "text", "text": "On it."},
            {"type": "tool_use", "id": "toolu_01A", "name": "bash", "input": {"command": "ls"}},
            {"type": "redacted_thinking", "data": "opaque-blob"},
            {
                "type": "tool_use",
                "id": "toolu_01B",
                "name": "get_weather",
                "input": {"city": "Oslo"},
            },
        ],
    }


def test_consecutive_tool_results_share_one_user_turn_with_the_text_after_them() -> None:
    wire = to_wire_messages(HISTORY, keep_reasoning=True)
    assert wire[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_01A", "content": "a.py\nb.py"},
            {
                "type": "tool_result",
                "tool_use_id": "toolu_01B",
                "content": "service down",
                "is_error": True,
            },
            {"type": "text", "text": "Also say hi."},
        ],
    }


def test_omitted_thinking_is_replayed_with_its_empty_text() -> None:
    message = AssistantMessage(
        content=(ReasoningPart(text="", signature="sig-omitted"), TextPart(text="Done."))
    )
    (wire,) = to_wire_messages((message,), keep_reasoning=True)
    assert wire["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig-omitted"}


def test_unsigned_reasoning_is_left_out_and_so_is_all_reasoning_when_not_kept() -> None:
    local = AssistantMessage(
        content=(ReasoningPart(text="from a local model"), TextPart(text="Hello."))
    )
    assert to_wire_messages((local,), keep_reasoning=True) == [
        {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]}
    ]
    kinds = [
        block["type"] for block in to_wire_messages(HISTORY, keep_reasoning=False)[1]["content"]
    ]
    assert kinds == ["text", "tool_use", "tool_use"]


def test_whitespace_only_text_is_left_out_of_every_kind_of_message() -> None:
    history: tuple[Message, ...] = (
        SystemMessage.from_text(" \n"),
        SystemMessage.from_text("Rules."),
        UserMessage(content=(TextPart(text="\t"), TextPart(text=" hi "))),
        AssistantMessage(
            content=(
                ReasoningPart(text="Plan.", signature="sig"),
                TextPart(text="\n\n"),
                ToolCallPart(id=CALL_A, name="ping", arguments="{}", parsed={}),
            )
        ),
        ToolMessage.from_text(CALL_A, "pong"),
        UserMessage.from_text("  \n"),
    )
    assert to_wire_system(history) == [{"type": "text", "text": "Rules."}]
    wire = to_wire_messages(history, keep_reasoning=True)
    assert wire[0]["content"] == [{"type": "text", "text": " hi "}]
    assert [block["type"] for block in wire[1]["content"]] == ["thinking", "tool_use"]
    assert [block["type"] for block in wire[2]["content"]] == ["tool_result"]


def test_tool_results_come_first_in_a_user_turn_whatever_the_message_order() -> None:
    calls = AssistantMessage(
        content=(
            ToolCallPart(id=CALL_A, name="ping", arguments="{}", parsed={}),
            ToolCallPart(id=CALL_B, name="ping", arguments="{}", parsed={}),
        )
    )
    result_a = ToolMessage.from_text(CALL_A, "a")
    result_b = ToolMessage.from_text(CALL_B, "b")
    reminder = SystemMessage.from_text("reminder")
    user = UserMessage.from_text("and then?")
    expected = ["tool_result:toolu_01A", "tool_result:toolu_01B", "reminder", "and then?"]
    for middle in (
        (result_a, reminder, result_b, user),  # text between the results
        (reminder, result_a, result_b, user),  # text before the results
        (reminder, result_a, user, result_b),
        (result_a, result_b, reminder, user),
    ):
        history: tuple[Message, ...] = (UserMessage.from_text("go"), calls, *middle)
        turn = to_wire_messages(history, keep_reasoning=True)[2]["content"]
        assert [
            f"tool_result:{block['tool_use_id']}"
            if block["type"] == "tool_result"
            else block["text"]
            for block in turn
        ] == expected


def test_empty_text_and_empty_messages_are_left_out() -> None:
    history: tuple[Message, ...] = (
        SystemMessage.from_text(""),
        UserMessage.from_text("hi"),
        AssistantMessage(content=(TextPart(text=""),)),
        UserMessage(content=(TextPart(text=""), TextPart(text="again"))),
    )
    assert to_wire_system(history) == []
    # The empty assistant message vanishes and its neighbours merge into one turn.
    assert to_wire_messages(history, keep_reasoning=True) == [
        {
            "role": "user",
            "content": [{"type": "text", "text": "hi"}, {"type": "text", "text": "again"}],
        }
    ]


def test_a_system_message_inside_the_history_is_text_of_the_user_turn() -> None:
    history: tuple[Message, ...] = (
        SystemMessage.from_text("Rules."),
        UserMessage.from_text("hi"),
        AssistantMessage(content=(TextPart(text="Hello."),)),
        SystemMessage.from_text("The user switched to plan mode."),
        UserMessage.from_text("Plan it."),
    )
    assert to_wire_system(history) == [{"type": "text", "text": "Rules."}]
    assert to_wire_messages(history, keep_reasoning=True)[-1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "The user switched to plan mode."},
            {"type": "text", "text": "Plan it."},
        ],
    }


def test_consecutive_assistant_messages_are_merged() -> None:
    history: tuple[Message, ...] = (
        UserMessage.from_text("go"),
        AssistantMessage(content=(TextPart(text="Part one"),)),
        AssistantMessage(content=(TextPart(text=" and two."),)),
    )
    wire = to_wire_messages(history, keep_reasoning=True)
    assert [message["role"] for message in wire] == ["user", "assistant"]
    assert [block["text"] for block in wire[1]["content"]] == ["Part one", " and two."]


@pytest.mark.parametrize(
    ("arguments", "parsed", "expected"),
    [
        ('{"command": "ls"}', {"command": "ls"}, {"command": "ls"}),
        # After repair, the tool ran with `parsed`: that is what the model is shown.
        ("{command: ls", {"command": "ls"}, {"command": "ls"}),
        # Never usable, but the text is an object: send that object.
        ('{"cmd": "ls"}', None, {"cmd": "ls"}),
        ("not json", None, {}),
        ("[1, 2]", None, {}),
    ],
)
def test_tool_call_input_is_always_an_object(
    arguments: str, parsed: dict[str, Any] | None, expected: dict[str, Any]
) -> None:
    call = ToolCallPart(id=CALL_A, name="bash", arguments=arguments, parsed=parsed)
    (wire,) = to_wire_messages((AssistantMessage(content=(call,)),), keep_reasoning=True)
    assert wire["content"] == [
        {"type": "tool_use", "id": "toolu_01A", "name": "bash", "input": expected}
    ]


def test_appending_to_the_history_never_changes_what_was_sent_before() -> None:
    for cut in range(3, len(HISTORY)):
        shorter = to_wire_messages(HISTORY[:cut], keep_reasoning=True)
        longer = to_wire_messages(HISTORY[: cut + 1], keep_reasoning=True)
        assert longer[: len(shorter) - 1] == shorter[:-1]
        last = shorter[-1]["content"]
        assert longer[len(shorter) - 1]["content"][: len(last)] == last


def test_conversion_does_not_touch_the_messages() -> None:
    before = copy.deepcopy(HISTORY)
    body(prompt_caching=True)
    assert before == HISTORY


# --- tools and settings ---------------------------------------------------------------


def test_tools_keep_their_order_and_schema() -> None:
    wire = to_wire_tools(TOOLS)
    assert [tool["name"] for tool in wire] == [spec.name for spec in TOOLS]
    assert wire[0] == {
        "name": "bash",
        "description": "Run a shell command.",
        "input_schema": TOOLS[0].parameters,
    }
    assert all(tool["eager_input_streaming"] is True for tool in body()["tools"])
    assert "eager_input_streaming" not in body(profile=CLAUDE_LEGACY)["tools"][0]
    assert "tools" not in body(tools=())


def test_required_fields_and_output_limit() -> None:
    request = body()
    assert request["model"] == "claude-opus-5-5"
    assert request["stream"] is True
    assert request["max_tokens"] == CLAUDE.output_reserve
    assert body(settings=StreamSettings(max_output_tokens=512))["max_tokens"] == 512
    assert body(settings=StreamSettings(stop=("END", "STOP")))["stop_sequences"] == ["END", "STOP"]
    assert "stop_sequences" not in request


def test_settings_of_other_servers_are_never_sent() -> None:
    settings = StreamSettings(
        temperature=0.2,
        top_p=0.9,
        top_k=20,
        grammar="root ::= 'x'",
        response_format={"type": "json_object"},
    )
    request = body(settings=settings)
    assert not {"temperature", "top_p", "top_k", "grammar", "response_format"} & set(request)


@pytest.mark.parametrize(
    ("choice", "profile", "expected"),
    [
        ("auto", CLAUDE, {"type": "auto"}),
        ("none", CLAUDE, {"type": "none"}),
        ("required", CLAUDE_SWITCHABLE, {"type": "any"}),
        # These models reject a forced call: the documented replacement is auto.
        ("required", CLAUDE, {"type": "auto"}),
        ("required", CLAUDE_BETWEEN_TOOLS, {"type": "auto"}),
        ("required", CLAUDE_LEGACY, {"type": "any"}),  # no thinking requested
    ],
)
def test_tool_choice(choice: Any, profile: ModelProfile, expected: dict[str, str]) -> None:
    assert body(profile=profile, settings=StreamSettings(tool_choice=choice))["tool_choice"] == (
        expected
    )
    assert "tool_choice" not in body(profile=profile)
    assert "tool_choice" not in body(tools=(), settings=StreamSettings(tool_choice=choice))


def test_a_forced_call_is_never_sent_together_with_budgeted_thinking() -> None:
    def choice(effort: ThinkingEffort | None, max_output_tokens: int | None = None) -> Any:
        settings = StreamSettings(
            thinking=effort, tool_choice="required", max_output_tokens=max_output_tokens
        )
        request = body(profile=CLAUDE_LEGACY, settings=settings)
        return request["tool_choice"]["type"], request.get("thinking", {}).get("type")

    assert choice(ThinkingEffort.HIGH) == ("auto", "enabled")
    assert choice(ThinkingEffort.LOW) == ("auto", "enabled")
    assert choice(ThinkingEffort.OFF) == ("any", "disabled")
    assert choice(None) == ("any", None)
    # No room for a budget: thinking is not requested, so the call can be forced.
    assert choice(ThinkingEffort.HIGH, 1024) == ("any", None)
    settings = StreamSettings(thinking=ThinkingEffort.HIGH, tool_choice="none")
    assert body(profile=CLAUDE_LEGACY, settings=settings)["tool_choice"] == {"type": "none"}


# --- thinking -------------------------------------------------------------------------

ADAPTIVE = {"type": "adaptive", "display": "summarized"}


@pytest.mark.parametrize(
    ("profile", "effort", "thinking", "output_config"),
    [
        (CLAUDE, None, ADAPTIVE, None),
        (CLAUDE, ThinkingEffort.LOW, ADAPTIVE, {"effort": "low"}),
        (CLAUDE, ThinkingEffort.MEDIUM, ADAPTIVE, {"effort": "medium"}),
        (CLAUDE, ThinkingEffort.HIGH, ADAPTIVE, {"effort": "high"}),
        # Thinking cannot be switched off on these models: lowest effort instead.
        (CLAUDE, ThinkingEffort.OFF, ADAPTIVE, {"effort": "low"}),
        (CLAUDE_BETWEEN_TOOLS, ThinkingEffort.OFF, {"type": "between_tools"}, None),
        (CLAUDE_BETWEEN_TOOLS, ThinkingEffort.HIGH, ADAPTIVE, {"effort": "high"}),
        (CLAUDE_SWITCHABLE, ThinkingEffort.OFF, {"type": "disabled"}, None),
        (CLAUDE_SWITCHABLE, None, ADAPTIVE, None),
        (CLAUDE_LEGACY, None, None, None),
        (CLAUDE_LEGACY, ThinkingEffort.OFF, {"type": "disabled"}, None),
        (CLAUDE_LEGACY, ThinkingEffort.LOW, {"type": "enabled", "budget_tokens": 2048}, None),
        (CLAUDE_LEGACY, ThinkingEffort.HIGH, {"type": "enabled", "budget_tokens": 24576}, None),
        (GENERIC, ThinkingEffort.HIGH, None, None),
    ],
)
def test_thinking_configuration(
    profile: ModelProfile,
    effort: ThinkingEffort | None,
    thinking: dict[str, Any] | None,
    output_config: dict[str, Any] | None,
) -> None:
    request = body(profile=profile, settings=StreamSettings(thinking=effort))
    assert request.get("thinking") == thinking
    assert request.get("output_config") == output_config


def test_thinking_budget_stays_below_the_output_limit() -> None:
    def thinking(max_output_tokens: int) -> Any:
        settings = StreamSettings(thinking=ThinkingEffort.HIGH, max_output_tokens=max_output_tokens)
        return body(profile=CLAUDE_LEGACY, settings=settings).get("thinking")

    assert thinking(4096) == {"type": "enabled", "budget_tokens": 4095}
    assert thinking(1025) == {"type": "enabled", "budget_tokens": 1024}
    assert thinking(1024) is None  # no room for the smallest budget the API accepts


# --- prompt caching -------------------------------------------------------------------


def strip_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [strip_cache_control(item) for item in value]
    return value


def marked(value: Any, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(value, dict):
        if "cache_control" in value:
            assert value["cache_control"] == CACHE
            found.append(path)
        for key, item in value.items():
            found += marked(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += marked(item, f"{path}[{index}]")
    return found


def test_caching_off_sends_no_markers() -> None:
    assert marked(body()) == []
    assert "cache_control" not in canonical_json(body())


def test_caching_marks_the_frozen_prefix_and_the_end_of_the_history() -> None:
    request = body(prompt_caching=True)
    assert marked(request) == [
        ".messages[2].content[2]",  # the last block of the history
        ".system[1]",  # the last system block
        f".tools[{len(TOOLS) - 1}]",  # the last tool definition
    ]


def test_caching_changes_nothing_but_the_markers() -> None:
    for settings in (SETTINGS, StreamSettings(thinking=ThinkingEffort.LOW, tool_choice="auto")):
        with_cache = body(settings=settings, prompt_caching=True)
        assert strip_cache_control(with_cache) == body(settings=settings)


def test_cache_marker_goes_on_a_block_that_can_carry_one() -> None:
    # A tool result at the end of the history carries the marker.
    request = body(HISTORY[:-1], prompt_caching=True)
    assert marked(request["messages"]) == ["[2].content[1]"]
    # A thinking block cannot: the marker moves back to the block before it.
    trailing_thinking = (
        UserMessage.from_text("hi"),
        AssistantMessage(
            content=(TextPart(text="Hello."), ReasoningPart(text="hm", signature="sig"))
        ),
    )
    request = body(trailing_thinking, prompt_caching=True)
    assert marked(request["messages"]) == ["[1].content[0]"]
    # Nothing to mark at all.
    assert marked(body((), tools=(), prompt_caching=True)) == []


def test_caching_without_system_or_tools_marks_only_the_history() -> None:
    request = body((UserMessage.from_text("hi"),), tools=(), prompt_caching=True)
    assert marked(request) == [".messages[0].content[0]"]


# --- determinism ----------------------------------------------------------------------


def test_equal_input_gives_identical_bytes() -> None:
    first = canonical_json(body(copy.deepcopy(HISTORY), prompt_caching=True))
    second = canonical_json(body(copy.deepcopy(HISTORY), prompt_caching=True))
    assert first == second
    assert first.startswith('{"max_tokens":64000,"messages":[{"content":[{"text":"List the files')
