"""Cancellation races: an interrupt or a task cancellation at any event-loop tick.

Each sweep test arms a trigger when the loop enters a state and fires it ``ticks``
event-loop iterations later, so the interrupt lands before a child task's first
step, in the middle of a section, between two sections and after the turn. Whatever
the tick, the history must be valid, an accepted interrupt must stop the turn, and a
cancelled caller must see ``CancelledError``.
"""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import pytest
from engine_fixtures import GateTool, Rig, StaticTool, assert_valid_history, make_rig, wait_until

from atrox.core import AssistantMessage, EngineConfig, UserMessage
from atrox.engine import CANCELLED_TEXT, NOTE_PREFIX, LoopState
from atrox.engine._async import DeadlineExceeded, run_with_deadline
from atrox.events import InterruptRequested, ModelTextDelta, ToolCallCompleted, TurnEnded
from atrox.providers import TextDelta
from atrox.providers.fake import Delay, RawToolCall, response

TICKS = range(12)


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def fire_after(ticks: int, action: Callable[[], object]) -> None:
    """Run ``action`` after ``ticks`` further iterations of the event loop."""
    loop = asyncio.get_running_loop()
    if ticks <= 0:
        loop.call_soon(action)
    else:
        loop.call_soon(fire_after, ticks - 1, action)


def on_state(rig: Rig, state: LoopState, action: Callable[[], object]) -> None:
    """Call ``action`` (once) when the loop enters ``state``."""
    armed = [True]

    def observer(old: LoopState, new: LoopState, reason: str | None) -> None:
        if new is state and armed:
            armed.clear()
            action()

    rig.agent.machine.subscribe(observer)


def two_tool_rig() -> tuple[Rig, StaticTool]:
    tool = StaticTool("fast", read_only=False)
    rig = make_rig(
        [response("Working.", tool_calls=[call("fast"), call("fast")]), response("Done.")],
        extra_tools=[tool],
    )
    return rig, tool


# --- blocking 1 and 3: interrupt at any tick -------------------------------------------


@pytest.mark.parametrize("state", [LoopState.AWAITING_MODEL, LoopState.RUNNING_TOOLS])
@pytest.mark.parametrize("ticks", TICKS)
async def test_an_interrupt_at_any_tick_stops_the_turn_with_a_valid_history(
    state: LoopState, ticks: int
) -> None:
    rig, _ = two_tool_rig()
    accepted: list[bool] = []
    on_state(rig, state, lambda: fire_after(ticks, lambda: accepted.append(rig.agent.interrupt())))

    result = await rig.agent.run_turn("go")

    assert_valid_history(rig.agent.history)
    if accepted and accepted[0]:
        # An accepted interrupt is never lost, wherever it landed.
        assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
        assert len(rig.of(InterruptRequested)) == 1
    else:
        assert result.completed
    # Every call that entered the history has a result and a tool.completed event.
    asked = sum(len(m.tool_calls) for m in rig.agent.history if isinstance(m, AssistantMessage))
    assert asked == len(rig.tool_messages()) == len(rig.of(ToolCallCompleted))


async def test_interrupt_before_the_dispatcher_starts_closes_every_call() -> None:
    rig, tool = two_tool_rig()
    loop = asyncio.get_running_loop()
    # call_soon from the transition: runs before the dispatcher task's first step.
    on_state(rig, LoopState.RUNNING_TOOLS, lambda: loop.call_soon(rig.agent.interrupt))

    result = await rig.agent.run_turn("go")

    assert result.reason == "interrupted"
    assert tool.runs == []
    assert [m.text for m in rig.tool_messages()] == [CANCELLED_TEXT, CANCELLED_TEXT]
    assert all(m.is_error for m in rig.tool_messages())
    assert_valid_history(rig.agent.history)
    completed = rig.of(ToolCallCompleted)
    assert [(e.name, e.is_error, e.content) for e in completed] == [
        ("fast", True, CANCELLED_TEXT)
    ] * 2


async def test_an_interrupt_between_two_sections_is_not_lost() -> None:
    # The response is complete, the tools have not started: no child task is running.
    rig, tool = two_tool_rig()
    accepted: list[bool] = []
    on_state(rig, LoopState.RUNNING_TOOLS, lambda: accepted.append(rig.agent.interrupt("Esc")))

    result = await rig.agent.run_turn("go")

    assert accepted == [True]
    assert (result.reason, result.state) == ("interrupted", LoopState.INTERRUPTED)
    assert tool.runs == []  # the calls of that response did not run
    assert_valid_history(rig.agent.history)
    request = rig.of(InterruptRequested)[0]
    assert (request.during, request.reason) == ("tools", "Esc")


async def test_several_interrupts_of_one_turn_are_one_request() -> None:
    gate = GateTool()
    rig = make_rig([response(tool_calls=[call("gate")])], extra_tools=[gate])

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    assert [rig.agent.interrupt(), rig.agent.interrupt(), rig.agent.interrupt()] == [True] * 3
    await task

    assert len(rig.of(InterruptRequested)) == 1
    assert not rig.agent.interrupt()  # no turn is running: nothing to stop
    assert (await rig.agent.resume_turn()).reason == "error"  # no script left; not interrupted


async def test_an_interrupt_does_not_leak_into_the_next_turn() -> None:
    rig, _ = two_tool_rig()
    on_state(rig, LoopState.RUNNING_TOOLS, rig.agent.interrupt)

    first = await rig.agent.run_turn("go")
    second = await rig.agent.run_turn("again")

    assert (first.reason, second.reason) == ("interrupted", "completed")


# --- blocking 2: the caller's cancellation ---------------------------------------------


@pytest.mark.parametrize("state", [LoopState.AWAITING_MODEL, LoopState.RUNNING_TOOLS])
@pytest.mark.parametrize("ticks", TICKS)
async def test_cancelling_the_caller_at_any_tick_is_never_swallowed(
    state: LoopState, ticks: int
) -> None:
    rig, _ = two_tool_rig()
    cancelled: list[bool] = []
    task = asyncio.create_task(rig.agent.run_turn("go"))
    on_state(rig, state, lambda: fire_after(ticks, lambda: cancelled.append(task.cancel())))

    try:
        result = await task
    except asyncio.CancelledError:
        result = None

    assert_valid_history(rig.agent.history)
    if cancelled and cancelled[0]:
        assert result is None, "cancel() was accepted but the turn carried on"
        assert rig.agent.state is LoopState.INTERRUPTED
        assert rig.of(TurnEnded)[-1].reason == "interrupted"
    else:
        assert result is not None
        assert result.completed


async def test_run_with_deadline_lets_a_cancellation_after_the_work_through() -> None:
    clock = make_rig([]).clock

    async def work() -> str:
        return "done"

    async def caller() -> str:
        return await run_with_deadline(clock, work(), 10)

    for ticks in range(6):
        task = asyncio.create_task(caller())
        fire_after(ticks, task.cancel)
        try:
            outcome: str | None = await task
        except asyncio.CancelledError:
            outcome = None
        # Either the work was returned before the cancel landed, or the cancel won;
        # never "cancel accepted and a result returned".
        assert outcome in ("done", None)
        assert task.cancelled() == (outcome is None)


async def test_run_with_deadline_gives_up_on_time() -> None:
    clock = make_rig([]).clock
    started = asyncio.Event()

    async def work() -> None:
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(run_with_deadline(clock, work(), 5))
    await started.wait()
    await clock.run_for(5)
    with pytest.raises(DeadlineExceeded):
        await task


# --- blocking 4: resume after a partial answer -----------------------------------------


async def test_resume_after_a_partial_answer_never_ends_the_request_on_the_assistant() -> None:
    rig = make_rig(
        [[TextDelta("The answer is "), Delay(60), TextDelta("42.")], response("42, as I said.")]
    )

    task = asyncio.create_task(rig.agent.run_turn("what is it?"))
    await wait_until(lambda: bool(rig.of(ModelTextDelta)))
    assert rig.agent.interrupt()
    await task
    assert [m.role for m in rig.agent.history] == ["user", "assistant"]

    resumed = await rig.agent.resume_turn()

    assert resumed.completed
    sent = rig.requests()[1]
    assert [m.role for m in sent] == ["system", "user", "assistant", "user"]
    note = sent[-1]
    assert isinstance(note, UserMessage)
    assert note.text.startswith(NOTE_PREFIX)
    assert "interrupted" in note.text
    assert [m.role for m in rig.agent.history] == ["user", "assistant", "user", "assistant"]


async def test_resume_after_tool_results_or_a_user_message_adds_no_note() -> None:
    rig = make_rig(
        [response(tool_calls=[call("bash", command="true")]), response("Done.")],
        config=EngineConfig(max_steps=1),
    )

    first = await rig.agent.run_turn("go")
    assert first.reason == "step_limit"
    await rig.agent.resume_turn()

    assert [m.role for m in rig.requests()[1]] == ["system", "user", "assistant", "tool"]


# --- non-blocking 3: say why a call was stopped ----------------------------------------


async def test_a_call_stopped_by_the_time_limit_is_not_blamed_on_the_user() -> None:
    gate = GateTool()
    rig = make_rig(
        [response(tool_calls=[call("gate"), call("bash", command="ls")])],
        extra_tools=[gate],
        config=EngineConfig(max_turn_seconds=100),
    )

    task = asyncio.create_task(rig.agent.run_turn("go"))
    await wait_until(gate.started.is_set)
    await rig.clock.run_for(100)
    result = await task

    assert result.reason == "time_limit"
    running, pending = rig.tool_messages()
    assert "time limit" in running.text
    assert "time limit" in pending.text
    assert "user" not in running.text.lower()
    assert running.is_error
    assert pending.is_error
