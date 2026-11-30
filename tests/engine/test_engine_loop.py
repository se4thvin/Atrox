"""The agent loop over a scripted provider and a fake sandbox: every way a turn can go."""

import asyncio
import itertools
import json
from typing import Any

import pytest
from engine_fixtures import (
    BrokenTool,
    ClockTool,
    GateTool,
    Rig,
    StaticTool,
    assert_valid_history,
    make_rig,
    wait_until,
)

from atrox.core import (
    AssistantMessage,
    ContextLengthExceeded,
    EngineConfig,
    IllegalTransition,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    ReasoningPart,
    TextPart,
    ToolCallId,
    ToolResult,
    Usage,
    UserMessage,
    dump_messages,
)
from atrox.engine import CANCELLED_TEXT, NOTE_PREFIX, LoopState
from atrox.events import (
    ContextBudgetUpdated,
    ErrorEvent,
    InterruptRequested,
    LoopGuardTriggered,
    ModelReasoningDelta,
    ModelRequestStarted,
    ModelResponseComplete,
    ModelTextDelta,
    ModelToolCallComplete,
    SessionEnded,
    SessionStarted,
    StateChanged,
    SteeringDelivered,
    SteeringQueued,
    ToolCallCompleted,
    ToolCallStarted,
    TurnEnded,
    WarningEvent,
)
from atrox.providers import (
    BUILTIN_PROFILES,
    GENERIC,
    QWEN3,
    FinishReason,
    ModelProfile,
    ReasoningComplete,
    ReasoningDelta,
    TextDelta,
    ThinkingEffort,
    UsageReport,
)
from atrox.providers.fake import Delay, Fail, RawToolCall, response
from atrox.sandbox.fake import fake_result


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def loop_states(rig: Rig) -> list[str]:
    return [e.new for e in rig.of(StateChanged) if e.machine == "agent_loop"]


def notes(rig: Rig) -> list[str]:
    return [
        m.text
        for m in rig.agent.history
        if isinstance(m, UserMessage) and m.text.startswith(NOTE_PREFIX)
    ]


# --- the happy paths ------------------------------------------------------------------


async def test_a_reply_without_tool_calls_ends_the_turn() -> None:
    rig = make_rig([response("Hello!", reasoning="Greet.")])

    result = await rig.agent.run_turn("hi")

    assert (result.reason, result.state, result.steps) == ("completed", LoopState.DONE, 1)
    assert result.completed
    assert not result.resumable
    assert result.text == "Hello!"
    assert rig.agent.state is LoopState.DONE
    assert [m.role for m in rig.agent.history] == ["user", "assistant"]
    assert rig.types() == [
        "session.started",
        "state.changed",
        "turn.started",
        "context.budget_updated",
        "model.request_started",
        "model.reasoning_delta",
        "model.text_delta",
        "model.response_complete",
        "state.changed",
        "turn.ended",
    ]
    assert loop_states(rig) == ["awaiting_model", "done"]
    started = rig.of(SessionStarted)[0]
    assert (started.model, started.workspace, started.resumed) == (
        "scripted-model",
        "/workspace",
        False,
    )
    complete = rig.of(ModelResponseComplete)[0]
    assert complete.finish_reason == "stop"
    assert complete.message == rig.agent.history[-1]
    assert rig.of(ModelReasoningDelta)[0].text == "Greet."
    assert rig.of(ModelTextDelta)[0].text == "Hello!"


async def test_signed_reasoning_blocks_are_stored_in_block_order() -> None:
    # A provider with ordered blocks (Anthropic) ends each reasoning block with the
    # part to keep: same text, plus the signature that must be sent back unchanged.
    signed = ReasoningPart(text="Check the file first.", signature="sig-1")
    redacted = ReasoningPart(text="", redacted_data="opaque")
    rig = make_rig(
        [
            [
                ReasoningDelta("Check the "),
                ReasoningDelta("file first."),
                ReasoningComplete(signed),
                ReasoningComplete(redacted),
                TextDelta("Reading."),
                call("read", path="a.txt"),
            ],
            response("Done."),
        ],
        files={"a.txt": "x\n"},
    )

    await rig.agent.run_turn("go")

    first = rig.agent.history[1]
    assert isinstance(first, AssistantMessage)
    assert first.content[:3] == (signed, redacted, TextPart(text="Reading."))
    assert [part.type for part in first.content] == ["reasoning", "reasoning", "text", "tool_call"]
    # What goes back to the provider is exactly what it sent.
    assert rig.requests()[1][2] == first
    assert rig.of(ModelResponseComplete)[0].content == first.content
    assert "".join(e.text for e in rig.of(ModelReasoningDelta)) == "Check the file first."


async def test_tool_calls_run_and_their_results_go_back_to_the_model() -> None:
    rig = make_rig(
        [
            response(
                "Writing.",
                tool_calls=[
                    call("write", path="notes/a.txt", content="alpha\n"),
                    call("read", path="notes/a.txt"),
                ],
            ),
            response("Done."),
        ],
        config=EngineConfig(verify_nudge=False),
    )

    result = await rig.agent.run_turn("make a file")

    assert (result.reason, result.steps, result.text) == ("completed", 2, "Done.")
    assert rig.sandbox.text("notes/a.txt") == "alpha\n"
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "tool", "tool", "assistant"]
    written, read = rig.tool_messages()
    assert "Created notes/a.txt" in written.text
    assert read.text == "1\talpha"
    assert not written.is_error
    assert_valid_history(rig.agent.history)
    # The second request carries the first response and both results, in call order.
    second = rig.requests()[1]
    assert second[0] == rig.agent.prefix.system
    assert [m.role for m in second] == ["system", "user", "assistant", "tool", "tool"]
    assert loop_states(rig) == ["awaiting_model", "running_tools", "awaiting_model", "done"]
    assert [e.type for e in rig.events() if e.type.startswith("tool.")] == [
        "tool.requested",
        "tool.approved",
        "tool.started",
        "tool.completed",
    ] * 2
    parsed = rig.of(ModelToolCallComplete)
    assert [(e.index, e.call.name, e.parse_status, e.source) for e in parsed] == [
        (0, "write", "ok", "native"),
        (1, "read", "ok", "native"),
    ]


async def test_every_request_is_the_frozen_prefix_plus_an_append_only_history() -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("write", path="a.txt", content="1\n")]),
            response(tool_calls=[call("bash", command="ls")]),
            response("Done."),
        ]
    )

    await rig.agent.run_turn("go")

    requests = rig.requests()
    assert len(requests) == 3
    for request in requests:
        assert request[0] is rig.agent.prefix.system
    for earlier, later in itertools.pairwise(requests):
        assert later[: len(earlier)] == earlier
        # Same bytes, not just equal values: the server's prompt cache depends on it.
        assert dump_messages(later).startswith(dump_messages(earlier)[:-1])
    assert all(c.tools == rig.agent.prefix.tools for c in rig.provider.calls)
    assert rig.agent.request_messages()[1:] == rig.agent.history
    assert all(c.settings.thinking is ThinkingEffort.LOW for c in rig.provider.calls)


async def test_tool_output_goes_through_the_output_pipeline() -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("bash", command="make")]),
            response(tool_calls=[call("read", path="raw.txt")]),
            response("Done."),
        ],
        files={"raw.txt": "plain \x1b[31mred\x1b[0m text\n"},
    )
    words = ("alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta")
    noisy = "".join(
        "\x1b[32m" + " ".join(words[(n * k) % 8] for k in range(1, 3 + n % 7)) + "\x1b[0m\n"
        for n in range(4000)
    )
    rig.sandbox.backend.on("make", fake_result(stdout=noisy, exit_code=2))

    await rig.agent.run_turn("build")

    bash, read = rig.tool_messages()
    assert bash.text.startswith("[exit 2]")
    assert "\x1b" not in bash.text
    assert "[output truncated:" in bash.text
    assert "/workspace/.agent/logs/out/" in bash.text
    assert len(bash.text) < len(noisy) // 10
    completed = rig.of(ToolCallCompleted)[0]
    assert completed.capped
    assert completed.exit_code == 2
    assert completed.raw_output_path is not None
    assert completed.raw_output_path in rig.sink.outputs
    assert not bash.is_error  # a non-zero exit is a normal result
    # File content is never cleaned: the read tool's output keeps its escape codes.
    assert "\x1b[31mred" in read.text
    budget = rig.of(ContextBudgetUpdated)
    assert len(budget) == 3
    assert budget[0].prefix_tokens > 0
    assert budget[1].history_tokens > budget[0].history_tokens


async def test_read_only_calls_of_one_response_run_at_the_same_time() -> None:
    first, second = GateTool("look_a", read_only=True), GateTool("look_b", read_only=True)
    rig = make_rig(
        [response(tool_calls=[call("look_a"), call("look_b")]), response("Done.")],
        extra_tools=[first, second],
    )

    task = asyncio.create_task(rig.agent.run_turn("look"))
    # Both are running before either has finished.
    await wait_until(lambda: first.started.is_set() and second.started.is_set())
    assert (first.finished, second.finished) == (0, 0)
    second.release.set()
    first.release.set()
    result = await task

    assert result.completed
    assert [m.tool_call_id for m in rig.tool_messages()] == ["call_1", "call_2"]
    assert_valid_history(rig.agent.history)


@pytest.mark.parametrize("parallel", [True, False])
async def test_other_responses_run_their_calls_one_by_one(parallel: bool) -> None:
    gate = GateTool("gate", read_only=not parallel)
    probe = StaticTool("probe")
    rig = make_rig(
        [response(tool_calls=[call("gate"), call("probe")]), response("Done.")],
        extra_tools=[gate, probe],
        config=EngineConfig(parallel_read_only_tools=parallel),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    await asyncio.sleep(0.01)
    assert probe.runs == []  # waits for the call before it
    gate.release.set()
    await task

    assert len(probe.runs) == 1
    assert_valid_history(rig.agent.history)


# --- malformed calls ------------------------------------------------------------------


async def test_a_malformed_call_is_answered_with_feedback_and_the_turn_goes_on() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("read", '{"path": 12, "limit": "many"}')]),
            response(tool_calls=[call("read", path="a.txt")]),
            response("Done."),
        ],
        files={"a.txt": "x\n"},
    )

    result = await rig.agent.run_turn("read it")

    assert result.completed
    feedback, good = rig.tool_messages()
    assert feedback.is_error
    assert feedback.text.startswith("Invalid tool call:")
    assert "Example of a correct call" in feedback.text
    assert good.text == "1\tx"
    assert rig.of(ModelToolCallComplete)[0].parse_status == "failed"
    assert not rig.of(ToolCallStarted)[:1] or rig.of(ToolCallStarted)[0].tool_call_id == "call_2"
    assert_valid_history(rig.agent.history)


async def test_a_repaired_call_runs() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("READ", '{"path": "a.txt", "limit": "5"}')]),
            response("Done."),
        ],
        files={"a.txt": "x\n"},
    )

    await rig.agent.run_turn("read it")

    assert rig.of(ModelToolCallComplete)[0].parse_status == "repaired"
    assert rig.tool_messages()[0].text == "1\tx"


async def test_two_failures_on_the_same_tool_make_the_next_request_constrained() -> None:
    bad = RawToolCall("read", '{"file": "a.txt"}')
    rig = make_rig(
        [
            response(tool_calls=[bad]),
            response(tool_calls=[RawToolCall("read", '{"filename": "a.txt"}')]),
            response(tool_calls=[call("read", path="a.txt")]),
            response("Done."),
        ],
        files={"a.txt": "x\n"},
    )

    result = await rig.agent.run_turn("read it")

    assert result.completed
    settings = [c.settings for c in rig.provider.calls]
    assert [s.response_format is not None for s in settings] == [False, False, True, False]
    constrained = settings[2]
    assert constrained.thinking is ThinkingEffort.OFF
    assert constrained.response_format is not None
    schema = constrained.response_format["json_schema"]["schema"]
    assert schema["properties"]["name"] == {"type": "string", "enum": ["read"]}
    assert schema["properties"]["arguments"]["required"] == ["path"]
    assert schema["required"] == ["name", "arguments"]
    assert [e.code for e in rig.of(WarningEvent)] == ["engine.constrained_retry"]
    assert_valid_history(rig.agent.history)


async def test_failures_of_different_tools_do_not_constrain() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("read", "{}")]),
            response(tool_calls=[RawToolCall("write", "{}")]),
            response("Done."),
        ]
    )

    await rig.agent.run_turn("go")

    assert all(c.settings.response_format is None for c in rig.provider.calls)


async def test_an_unknown_tool_name_constrains_to_any_tool() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("teleport", "{}")]),
            response(tool_calls=[RawToolCall("teleport", "{}")]),
            response("Done."),
        ],
        registry=None,
    )

    await rig.agent.run_turn("go")

    fmt = rig.provider.calls[2].settings.response_format
    assert fmt is not None
    names = [v["properties"]["name"]["enum"][0] for v in fmt["json_schema"]["schema"]["anyOf"]]
    assert names == list(rig.deps.registry.names)
    assert "Available tools:" in rig.tool_messages()[0].text


@pytest.mark.parametrize(
    ("profile", "setting", "constrained"),
    [
        (QWEN3, "auto", True),
        (GENERIC, "auto", False),
        (None, "auto", False),
        (GENERIC, "response_format", True),
        (None, "response_format", True),
        (QWEN3, "off", False),
    ],
)
async def test_the_profile_decides_and_the_engine_setting_overrides(
    profile: ModelProfile | None, setting: Any, constrained: bool
) -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("read", "{}")]),
            response(tool_calls=[RawToolCall("read", "{}")]),
            response("Done."),
        ],
        profile=profile,
        config=EngineConfig(constrained_retry=setting),
    )

    await rig.agent.run_turn("go")

    assert (rig.provider.calls[2].settings.response_format is not None) is constrained


def test_only_qwen3_declares_constrained_output_so_far() -> None:
    declared = {p.name: p.constrained_output for p in BUILTIN_PROFILES}

    assert declared["qwen3"] == "json_schema"
    assert declared["generic"] == "none"
    assert set(declared.values()) <= {"none", "json_schema", "grammar"}


async def test_constrained_retry_can_be_switched_off() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("read", "{}")]),
            response(tool_calls=[RawToolCall("read", "{}")]),
            response("Done."),
        ],
        config=EngineConfig(constrained_retry="off"),
    )

    await rig.agent.run_turn("go")

    assert all(c.settings.response_format is None for c in rig.provider.calls)


async def test_a_server_that_refuses_the_constrained_request_is_asked_again_without() -> None:
    rig = make_rig(
        [
            response(tool_calls=[RawToolCall("read", "{}")]),
            response(tool_calls=[RawToolCall("read", "{}")]),
            [Fail(ProviderError("response_format is not supported", status_code=400))],
            response(tool_calls=[RawToolCall("read", "{}")]),
            response("Giving up."),
        ]
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    formats = [c.settings.response_format is not None for c in rig.provider.calls]
    assert formats == [False, False, True, False, False]  # never tried again
    assert "engine.constrained_unsupported" in [e.code for e in rig.of(WarningEvent)]


# --- loop guard -----------------------------------------------------------------------


async def test_three_identical_calls_get_a_nudge_and_five_stop_the_turn() -> None:
    same = call("bash", command="ls")
    rig = make_rig([response(tool_calls=[same]) for _ in range(5)])

    result = await rig.agent.run_turn("list")

    assert (result.reason, result.state, result.steps) == ("loop_guard", LoopState.FAILED, 5)
    assert result.detail == "stopped: `bash` repeated the same call 5 times"
    assert [(e.kind, e.count, e.action) for e in rig.of(LoopGuardTriggered)] == [
        ("identical_call", 3, "nudge"),
        ("identical_call", 5, "stop"),
    ]
    (note,) = notes(rig)
    assert "same `bash` call 3 times" in note
    assert "Try a different approach" in note
    # The nudge comes right after the third result.
    roles = [m.role for m in rig.agent.history]
    assert roles == ["user", *["assistant", "tool"] * 3, "user", *["assistant", "tool"] * 2]
    assert_valid_history(rig.agent.history)
    ended = rig.of(TurnEnded)[0]
    assert (ended.reason, ended.detail) == ("loop_guard", result.detail)


async def test_the_same_command_with_a_new_result_is_not_a_loop() -> None:
    same = call("bash", command="pytest -q")
    rig = make_rig([*[response(tool_calls=[same]) for _ in range(6)], response("Done.")])
    rig.sandbox.backend.queue(*[fake_result(stdout=f"{n} failed") for n in range(6, 0, -1)])

    result = await rig.agent.run_turn("fix the tests")

    assert result.completed
    assert rig.of(LoopGuardTriggered) == []


async def test_identical_errors_count_whatever_the_arguments() -> None:
    failing = StaticTool("lookup", ToolResult.error("service unavailable"))
    rig = make_rig(
        [response(tool_calls=[call("lookup", value=str(n))]) for n in range(5)],
        extra_tools=[failing],
    )

    result = await rig.agent.run_turn("look it up")

    assert result.reason == "loop_guard"
    assert result.detail == "stopped: `lookup` repeated the same error 5 times"
    assert [(e.kind, e.count, e.action) for e in rig.of(LoopGuardTriggered)] == [
        ("identical_error", 3, "nudge"),
        ("identical_error", 5, "stop"),
    ]
    assert "`lookup` has now failed 3 times with the same error" in notes(rig)[0]


async def test_guard_thresholds_come_from_the_configuration() -> None:
    same = call("bash", command="ls")
    rig = make_rig(
        [response(tool_calls=[same]) for _ in range(3)],
        config=EngineConfig(loop_guard_nudge_after=2, loop_guard_stop_after=3),
    )

    result = await rig.agent.run_turn("list")

    assert (result.reason, result.steps) == ("loop_guard", 3)
    assert [e.action for e in rig.of(LoopGuardTriggered)] == ["nudge", "stop"]


# --- degenerate responses -------------------------------------------------------------


async def test_a_repetition_loop_is_aborted_while_streaming_and_the_model_nudged() -> None:
    spam = [TextDelta("I will now fix the bug. " * 5) for _ in range(40)]
    rig = make_rig([spam, response("Fixed it.")])

    result = await rig.agent.run_turn("fix")

    assert result.completed
    aborted = rig.of(ModelResponseComplete)[0]
    assert aborted.finish_reason == "repetition"
    # Stopped early: far fewer deltas than the model wanted to send.
    assert len(rig.of(ModelTextDelta)) < 15
    assert [(e.kind, e.action) for e in rig.of(LoopGuardTriggered)] == [("repeated_text", "nudge")]
    # The degenerate text never enters the history; a note does.
    assert [m.role for m in rig.agent.history] == ["user", "user", "assistant"]
    assert "repeated the same text" in notes(rig)[0]


async def test_repetition_in_reasoning_is_caught_too_and_bounded() -> None:
    spam = response(reasoning="Let me think about this again. " * 200)
    rig = make_rig([spam] * 3, config=EngineConfig(max_recovery_nudges=1))

    result = await rig.agent.run_turn("fix")

    assert (result.reason, result.state) == ("loop_guard", LoopState.FAILED)
    assert result.detail == "the model kept repeating the same text"
    # The repetition is first asked again with thinking off (no note); only a
    # repetition with thinking off reaches the loop guard.
    efforts = [c.settings.thinking for c in rig.provider.calls]
    assert efforts == [ThinkingEffort.LOW, ThinkingEffort.OFF, ThinkingEffort.OFF]
    assert [e.action for e in rig.of(LoopGuardTriggered)] == ["nudge", "stop"]
    assert [e.finish_reason for e in rig.of(ModelResponseComplete)] == ["reasoning_budget"] * 3


async def test_a_reasoning_only_response_cut_off_by_the_limit_is_nudged() -> None:
    rig = make_rig(
        [
            response(reasoning="Thinking, thinking...", finish=FinishReason.LENGTH),
            response(tool_calls=[call("bash", command="ls")]),
            response("Done."),
        ]
    )

    result = await rig.agent.run_turn("list the files")

    assert result.completed
    (note,) = notes(rig)
    assert "whole output limit on thinking" in note
    # The thinking is not kept; the retry runs with thinking off, then back to normal.
    assert [m.role for m in rig.agent.history] == ["user", "user", "assistant", "tool", "assistant"]
    efforts = [c.settings.thinking for c in rig.provider.calls]
    assert efforts == [ThinkingEffort.LOW, ThinkingEffort.OFF, ThinkingEffort.LOW]
    warning = rig.of(WarningEvent)[0]
    assert (warning.code, warning.details) == (
        "engine.recovery_nudge",
        {"finish_reason": "length", "count": 1},
    )


async def test_an_answer_cut_off_by_the_limit_is_kept_and_continued() -> None:
    rig = make_rig(
        [response("The first half of", finish=FinishReason.LENGTH), response(" the answer.")]
    )

    result = await rig.agent.run_turn("explain")

    assert result.completed
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "user", "assistant"]
    assert "cut off by the output limit" in notes(rig)[0]
    assert all(c.settings.thinking is ThinkingEffort.LOW for c in rig.provider.calls)


async def test_an_empty_response_is_nudged() -> None:
    rig = make_rig([response(), response(reasoning="Hm."), response("Here.")])

    result = await rig.agent.run_turn("hello?")

    assert result.completed
    assert len(notes(rig)) == 2
    assert all("no answer and no tool call" in note for note in notes(rig))


async def test_nudging_is_bounded() -> None:
    rig = make_rig([response() for _ in range(3)], config=EngineConfig(max_recovery_nudges=2))

    result = await rig.agent.run_turn("hello?")

    assert (result.reason, result.state, result.steps) == ("no_progress", LoopState.FAILED, 3)
    assert result.detail == "the model returned nothing usable 3 times in a row"
    assert len(notes(rig)) == 2


async def test_a_useful_step_resets_the_nudge_budget() -> None:
    step = response(tool_calls=[call("bash", command="true")])
    rig = make_rig(
        [response(), step, response(), response("Done.")],
        config=EngineConfig(max_recovery_nudges=1),
    )

    result = await rig.agent.run_turn("go")

    assert result.completed


# --- verify nudge ---------------------------------------------------------------------


async def test_finishing_after_an_edit_without_a_check_gets_one_reminder() -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("write", path="app.py", content="print(1)\n")]),
            response("All done."),
            response("No check is needed: it is a one-line script."),
        ]
    )

    result = await rig.agent.run_turn("write app.py")

    assert result.completed
    assert result.text == "No check is needed: it is a one-line script."
    (note,) = notes(rig)
    assert "You changed files (app.py)" in note
    assert [e.code for e in rig.of(WarningEvent)] == ["engine.verify_nudge"]
    assert rig.agent.history[-3].role == "assistant"  # the first answer stays in the history


async def test_no_reminder_when_a_command_ran_after_the_edit() -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("write", path="app.py", content="print(1)\n")]),
            response(tool_calls=[call("bash", command="python app.py")]),
            response("Done and checked."),
        ]
    )

    result = await rig.agent.run_turn("write app.py")

    assert result.completed
    assert notes(rig) == []


async def test_no_reminder_when_the_edited_file_was_read_back() -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("write", path="notes.md", content="- milk\n")]),
            response(tool_calls=[call("read", path="notes.md")]),
            response("Written and read back."),
        ]
    )

    result = await rig.agent.run_turn("write notes.md")

    assert result.completed
    assert notes(rig) == []


async def test_a_failed_edit_or_a_disabled_reminder_does_not_nudge() -> None:
    failed = make_rig(
        [
            response(tool_calls=[call("edit", path="nope.py", old_text="a", new_text="b")]),
            response("Hm."),
        ]
    )
    disabled = make_rig(
        [response(tool_calls=[call("write", path="a.py", content="1\n")]), response("Done.")],
        config=EngineConfig(verify_nudge=False),
    )

    assert (await failed.agent.run_turn("edit")).completed
    assert (await disabled.agent.run_turn("write")).completed
    assert notes(failed) == notes(disabled) == []


# --- interrupt ------------------------------------------------------------------------


async def test_interrupt_during_the_model_stream_keeps_the_text_already_shown() -> None:
    rig = make_rig(
        [
            [TextDelta("I am going to "), Delay(60), TextDelta("delete everything")],
            response("Okay, stopping."),
        ]
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: bool(rig.of(ModelTextDelta)))
    assert rig.agent.interrupt("user pressed Esc")
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert result.resumable
    assert rig.agent.state is LoopState.INTERRUPTED
    assert rig.agent.history[-1] == AssistantMessage.model_validate(
        {"content": [{"type": "text", "text": "I am going to "}]}
    )
    assert rig.of(ModelResponseComplete)[0].finish_reason == "cancelled"
    request = rig.of(InterruptRequested)[0]
    assert (request.during, request.reason) == ("model", "user pressed Esc")
    assert rig.of(TurnEnded)[0].reason == "interrupted"
    assert not rig.agent.interrupt()  # nothing is running any more

    again = await rig.agent.run_turn("never mind")
    assert again.completed
    # The new message comes after the note that the request was cancelled (#128).
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "user", "user", "assistant"]
    assert rig.agent.history[2].text.startswith(NOTE_PREFIX)


async def test_interrupt_before_any_text_leaves_only_the_user_message() -> None:
    rig = make_rig([[Delay(60), TextDelta("late")], response("Resumed.")])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: bool(rig.of(ModelRequestStarted)))
    await wait_until(lambda: rig.clock.pending_sleepers > 0)
    assert rig.agent.interrupt()
    result = await task

    assert result.reason == "interrupted"
    assert [m.role for m in rig.agent.history] == ["user"]

    resumed = await rig.agent.resume_turn()
    assert resumed.completed
    # Resuming sends the same conversation again; no second user message.
    assert [m.role for m in rig.requests()[1]] == ["system", "user"]


async def test_interrupt_during_a_tool_gives_every_call_a_result() -> None:
    gate = GateTool()
    rig = make_rig(
        [
            response(
                tool_calls=[
                    call("bash", command="echo first"),
                    call("gate"),
                    call("write", path="never.txt", content="x\n"),
                ]
            ),
            response("Understood."),
        ],
        extra_tools=[gate],
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    assert rig.agent.interrupt()
    result = await task

    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    done, running, pending = rig.tool_messages()
    assert not done.is_error
    assert running.text == CANCELLED_TEXT + " It had already started and may have had some effect."
    assert pending.text == CANCELLED_TEXT
    assert running.is_error
    assert pending.is_error
    assert "/workspace/never.txt" not in rig.sandbox.backend.files
    assert gate.finished == 0
    assert_valid_history(rig.agent.history)
    assert rig.of(InterruptRequested)[0].during == "tools"
    assert [e.is_error for e in rig.of(ToolCallCompleted)] == [False, True, True]

    # The next request is valid: the model sees what was cancelled.
    assert (await rig.agent.run_turn("carry on")).completed
    assert [m.role for m in rig.requests()[1]][-5:] == ["tool", "tool", "tool", "user", "user"]


async def test_interrupt_during_parallel_tools_keeps_finished_results() -> None:
    fast, slow = StaticTool("fast"), GateTool("slow", read_only=True)
    rig = make_rig(
        [response(tool_calls=[call("slow"), call("fast")])],
        extra_tools=[fast, slow],
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: len(rig.of(ToolCallCompleted)) == 1)
    assert rig.agent.interrupt()
    await task

    slow_result, fast_result = rig.tool_messages()
    assert slow_result.text.startswith(CANCELLED_TEXT)
    assert fast_result.text == "ok"
    assert_valid_history(rig.agent.history)


async def test_cancelling_the_task_cleans_up_and_lets_the_cancellation_through() -> None:
    gate = GateTool()
    rig = make_rig([response(tool_calls=[call("gate")])], extra_tools=[gate])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert rig.agent.state is LoopState.INTERRUPTED
    assert rig.tool_messages()[0].text.startswith(CANCELLED_TEXT)
    assert_valid_history(rig.agent.history)
    ended = rig.of(TurnEnded)[0]
    assert (ended.reason, ended.detail) == ("interrupted", "the task was cancelled")
    assert rig.of(InterruptRequested) == []


async def test_cancelling_the_task_during_the_stream() -> None:
    rig = make_rig([[TextDelta("partial"), Delay(60)]])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: bool(rig.of(ModelTextDelta)))
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert rig.agent.state is LoopState.INTERRUPTED
    assert rig.agent.history[-1].role == "assistant"
    assert rig.of(ModelResponseComplete)[0].finish_reason == "cancelled"


async def test_interrupt_with_nothing_running_does_nothing() -> None:
    rig = make_rig([response("Hi.")])

    assert not rig.agent.interrupt()
    await rig.agent.run_turn("hi")
    assert not rig.agent.interrupt()
    assert rig.of(InterruptRequested) == []


# --- steering -------------------------------------------------------------------------


async def test_an_injected_message_is_delivered_at_the_next_safe_point() -> None:
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate")]), response("Using tabs then.")],
        extra_tools=[gate],
    )

    task = asyncio.create_task(rig.agent.run_turn("format the file"))
    await wait_until(gate.started.is_set)
    rig.agent.inject("Use tabs, not spaces.")
    assert list(rig.agent.pending_injected) == ["Use tabs, not spaces."]
    gate.release.set()
    result = await task

    assert result.completed
    # After the tool result, before the next request: never between call and result.
    assert [m.role for m in rig.requests()[1]] == ["system", "user", "assistant", "tool", "user"]
    assert rig.requests()[1][-1] == UserMessage.from_text("Use tabs, not spaces.")
    assert list(rig.agent.pending_injected) == []
    queued, delivered = rig.of(SteeringQueued)[0], rig.of(SteeringDelivered)[0]
    assert (queued.mode, queued.text, queued.pending) == ("inject", "Use tabs, not spaces.", 1)
    assert (delivered.mode, delivered.turn_id) == ("inject", result.turn_id)
    assert_valid_history(rig.agent.history)


async def test_an_injected_message_keeps_a_finishing_turn_going() -> None:
    rig = make_rig([[TextDelta("Done"), Delay(5), TextDelta(".")], response("Also done.")])

    task = asyncio.create_task(rig.agent.run_turn("do A"))
    await wait_until(lambda: bool(rig.of(ModelTextDelta)))
    rig.agent.inject("Also do B.")
    await rig.clock.run_for(5)
    result = await task

    assert (result.completed, result.steps, result.text) == (True, 2, "Also done.")
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "user", "assistant"]


async def test_a_message_injected_while_idle_goes_out_with_the_next_turn() -> None:
    rig = make_rig([response("Both noted.")])

    rig.agent.inject("Remember: British spelling.")
    await rig.agent.run_turn("write the docs")

    # In the order they were written: the note came first (#128).
    assert [m.text for m in rig.requests()[0][1:] if isinstance(m, UserMessage)] == [
        "Remember: British spelling.",
        "write the docs",
    ]


async def test_queued_messages_run_as_their_own_turns_afterwards() -> None:
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate")]), response("First done."), response("Second done.")],
        extra_tools=[gate],
    )

    task = asyncio.create_task(rig.agent.run("first task"))
    await wait_until(gate.started.is_set)
    rig.agent.queue("second task")
    assert list(rig.agent.pending_queued) == ["second task"]
    gate.release.set()
    first, second = await task

    assert (first.text, second.text) == ("First done.", "Second done.")
    assert first.turn_id != second.turn_id
    assert list(rig.agent.pending_queued) == []
    # The queued message did not leak into the first turn.
    assert [m.role for m in rig.requests()[1]] == ["system", "user", "assistant", "tool"]
    assert rig.requests()[2][-1] == UserMessage.from_text("second task")
    assert [(e.mode, e.pending) for e in rig.of(SteeringQueued)] == [("queue", 1)]
    delivered = rig.of(SteeringDelivered)[0]
    assert (delivered.mode, delivered.turn_id) == ("queue", second.turn_id)
    assert len(rig.of(TurnEnded)) == 2


async def test_queued_messages_wait_when_the_turn_did_not_complete() -> None:
    rig = make_rig([[Fail(ProviderUnavailable("down"))], response("Back."), response("Next.")])
    rig.agent.queue("next task")

    (only,) = await rig.agent.run("task")

    assert only.reason == "provider_unavailable"
    assert list(rig.agent.pending_queued) == ["next task"]

    again = await rig.agent.run("task again")

    assert [r.text for r in again] == ["Back.", "Next."]
    assert list(rig.agent.pending_queued) == []


# --- caps -----------------------------------------------------------------------------


async def test_the_step_cap_stops_the_turn_resumably() -> None:
    step = [response(tool_calls=[call("bash", command=f"echo {n}")]) for n in range(4)]
    rig = make_rig([*step, response("Done.")], config=EngineConfig(max_steps=3))

    result = await rig.agent.run_turn("count")

    assert (result.reason, result.state, result.steps) == ("step_limit", LoopState.INTERRUPTED, 3)
    assert result.detail == "stopped after 3 model requests (engine.max_steps)"
    assert_valid_history(rig.agent.history)

    resumed = await rig.agent.resume_turn()
    assert (resumed.completed, resumed.steps) == (True, 2)


async def test_the_token_cap_counts_reported_usage() -> None:
    usage = Usage(input_tokens=700, output_tokens=50)
    step = response(tool_calls=[call("bash", command="true")], usage=usage)
    rig = make_rig([step, step, step], config=EngineConfig(max_turn_tokens=1500))

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state, result.steps) == ("token_limit", LoopState.INTERRUPTED, 2)
    assert (result.input_tokens, result.output_tokens) == (1400, 100)
    assert result.detail == "stopped after 1500 tokens (engine.max_turn_tokens)"


async def test_unreported_usage_is_estimated() -> None:
    rig = make_rig([response("A short answer."), [TextDelta("x"), UsageReport(Usage())]])

    first = await rig.agent.run_turn("hi")
    second = await rig.agent.run_turn("again")

    assert first.input_tokens == rig.provider.count_tokens(
        rig.requests()[0], rig.agent.prefix.tools
    )
    assert first.output_tokens > 0
    assert second.input_tokens > first.input_tokens


async def test_a_request_the_server_never_received_costs_nothing() -> None:
    # Regression (soak test of #31): an outage charged an estimated prompt to the
    # turn, and so to a goal's token budget, for every request that was refused.
    rig = make_rig([[Fail(ProviderUnavailable("connection refused", sent=False))]])

    result = await rig.agent.run_turn("go")

    assert result.reason == "provider_unavailable"
    assert (result.input_tokens, result.output_tokens) == (0, 0)


async def test_a_request_that_timed_out_is_charged_the_estimate() -> None:
    # #31 review: after a read timeout or a 5xx the server may have read the prompt.
    rig = make_rig([[Fail(ProviderUnavailable("model server timed out (ReadTimeout)"))]])

    result = await rig.agent.run_turn("go")

    assert result.reason == "provider_unavailable"
    assert result.input_tokens > 0


async def test_the_time_cap_is_checked_between_steps() -> None:
    clock_rig = make_rig([])  # only to borrow a clock
    wait = ClockTool(clock_rig.clock, seconds=40)
    rig = make_rig(
        [response(tool_calls=[call("wait")]) for _ in range(5)],
        extra_tools=[wait],
        clock=clock_rig.clock,
        config=EngineConfig(max_turn_seconds=100),
    )

    result = await rig.agent.run_turn("wait a lot")

    assert (result.reason, result.state, result.steps) == ("time_limit", LoopState.INTERRUPTED, 3)
    assert result.detail == "stopped after 100 s (engine.max_turn_seconds)"
    assert_valid_history(rig.agent.history)


async def test_the_time_cap_cuts_a_model_request_short() -> None:
    rig = make_rig(
        [[TextDelta("thinking"), Delay(500), TextDelta("...")]],
        config=EngineConfig(max_turn_seconds=100),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(lambda: rig.clock.pending_sleepers >= 2)
    await rig.clock.run_for(100)
    result = await task

    assert (result.reason, result.state) == ("time_limit", LoopState.INTERRUPTED)
    assert rig.of(ModelResponseComplete)[0].finish_reason == "cancelled"


async def test_the_time_cap_cuts_a_tool_short() -> None:
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate")])],
        extra_tools=[gate],
        config=EngineConfig(max_turn_seconds=100),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    await rig.clock.run_for(100)
    result = await task

    assert result.reason == "time_limit"
    assert_valid_history(rig.agent.history)


# --- provider errors ------------------------------------------------------------------


async def test_context_overflow_stops_the_turn_with_a_clear_message() -> None:
    rig = make_rig([[Fail(ContextLengthExceeded("prompt too long", status_code=400))]])

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("context_overflow", LoopState.FAILED)
    assert result.detail is not None
    assert "no longer fits the model's context window" in result.detail
    error = rig.of(ErrorEvent)[0]
    assert (error.code, error.error_type, error.fatal) == (
        "context.length_exceeded",
        "ContextLengthExceeded",
        False,
    )
    assert rig.of(ModelResponseComplete)[0].finish_reason == "error"
    assert [m.role for m in rig.agent.history] == ["user"]


@pytest.mark.parametrize(
    "error", [ProviderUnavailable("connection refused"), RateLimited("slow down")]
)
async def test_an_unreachable_model_server_leaves_the_turn_resumable(error: ProviderError) -> None:
    rig = make_rig(
        [
            response(tool_calls=[call("bash", command="true")]),
            [TextDelta("so"), Fail(error)],
            response("Recovered."),
        ]
    )

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("provider_unavailable", LoopState.INTERRUPTED)
    assert result.resumable
    assert rig.of(ErrorEvent)[0].code == "provider.unavailable"
    assert_valid_history(rig.agent.history)
    before = rig.agent.history

    resumed = await rig.agent.resume_turn()

    assert (resumed.completed, resumed.text) == (True, "Recovered.")
    assert rig.agent.history[: len(before)] == before
    assert loop_states(rig)[-3:] == ["interrupted", "awaiting_model", "done"]


async def test_another_provider_error_fails_the_turn() -> None:
    rig = make_rig([[Fail(ProviderError("bad credentials", status_code=401))], response("Hi.")])

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state, result.detail) == (
        "error",
        LoopState.FAILED,
        "bad credentials",
    )
    assert rig.of(ErrorEvent)[0].code == "provider.error"
    assert (await rig.agent.run_turn("again")).completed  # FAILED is not final


async def test_a_bug_below_the_loop_fails_the_turn_instead_of_the_session() -> None:
    rig = make_rig([])  # the provider raises: no script

    result = await rig.agent.run_turn("go")

    assert (result.reason, result.state) == ("error", LoopState.FAILED)
    assert result.detail is not None
    assert result.detail.startswith("internal error: AssertionError")
    assert rig.of(ErrorEvent)[0].code == "engine.internal"


# --- tools that misbehave -------------------------------------------------------------


async def test_a_tool_that_raises_becomes_an_error_result() -> None:
    rig = make_rig(
        [response(tool_calls=[call("broken")]), response("Worked around it.")],
        extra_tools=[BrokenTool()],
    )

    result = await rig.agent.run_turn("go")

    assert result.completed
    (message,) = rig.tool_messages()
    assert message.is_error
    assert "failed internally (RuntimeError: tool bug)" in message.text
    error = rig.of(ErrorEvent)[0]
    assert (error.code, error.details["tool"]) == ("tool.crashed", "broken")


async def test_a_tool_that_hangs_is_stopped_by_the_tool_timeout() -> None:
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate")]), response("Moving on.")],
        extra_tools=[gate],
        config=EngineConfig(tool_timeout_s=30),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    await rig.clock.run_for(30)
    result = await task

    assert result.completed
    (message,) = rig.tool_messages()
    assert message.is_error
    assert message.text == "[gate did not finish within 30 s and was stopped]"
    assert rig.of(ToolCallCompleted)[0].duration_ms == 30_000


async def test_a_tool_without_output_gets_a_placeholder() -> None:
    silent = StaticTool("silent", ToolResult.ok(""))
    rig = make_rig([response(tool_calls=[call("silent")]), response("Ok.")], extra_tools=[silent])

    await rig.agent.run_turn("go")

    assert rig.tool_messages()[0].text == "[no output]"


async def test_model_call_ids_that_repeat_do_not_collide_in_the_spill() -> None:
    same_id = RawToolCall("bash", '{"command": "echo a"}', id="call_x")
    other = RawToolCall("bash", '{"command": "echo b"}', id="call_x")
    rig = make_rig([response(tool_calls=[same_id]), response(tool_calls=[other]), response("Ok.")])
    rig.sandbox.backend.on("echo a", fake_result(stdout="a\n"))
    rig.sandbox.backend.on("echo b", fake_result(stdout="b\n"))

    await rig.agent.run_turn("go")

    assert sorted(rig.sink.outputs.values()) == [b"a", b"b"]
    assert [m.tool_call_id for m in rig.tool_messages()] == [ToolCallId("call_x")] * 2
    assert not any(m.is_error for m in rig.tool_messages())


# --- session lifecycle ----------------------------------------------------------------


async def test_the_session_is_announced_once_and_closed_once() -> None:
    rig = make_rig([response("One."), response("Two.")])

    await rig.agent.run_turn("1")
    await rig.agent.run_turn("2")
    rig.agent.close()
    rig.agent.close()

    assert rig.types().count("session.started") == 1
    assert rig.types()[-1] == "session.ended"
    assert rig.of(SessionEnded) == [SessionEnded(reason="completed")]
    assert rig.agent.state is LoopState.CLOSED
    assert loop_states(rig) == ["awaiting_model", "done", "awaiting_model", "done", "closed"]
    with pytest.raises(IllegalTransition):
        await rig.agent.run_turn("3")


async def test_closing_a_session_that_never_ran_publishes_nothing() -> None:
    rig = make_rig([])

    rig.agent.close(reason="error", detail="start-up failed")

    assert rig.types() == ["state.changed"]


async def test_only_one_turn_runs_at_a_time() -> None:
    gate = GateTool()
    rig = make_rig([response(tool_calls=[call("gate")]), response("Ok.")], extra_tools=[gate])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    with pytest.raises(IllegalTransition):
        await rig.agent.run_turn("me too")
    with pytest.raises(IllegalTransition):
        rig.agent.close()
    gate.release.set()

    assert (await task).completed
    assert [m.text for m in rig.agent.history if isinstance(m, UserMessage)] == ["go"]
