"""After an interrupt, the next user message comes after a note that the request was cancelled.

Issue #128: a request interrupted while the model was still thinking leaves no
assistant message, so the history showed two user messages in a row and the model
did the cancelled request before (or instead of) the new one. The note is appended
(the history stays append-only, so the server's prompt cache stays valid) right
before the user's next message, and only then: carrying on with ``resume_turn``
wants the interrupted work done.
"""

import asyncio
import json
from typing import Any

from engine_fixtures import GateTool, Rig, assert_valid_history, make_rig, wait_until

from atrox.core import AssistantMessage, Message, ToolMessage, UserMessage
from atrox.engine import CANCELLED_TEXT, NOTE_PREFIX, Agent
from atrox.engine.guard import interrupted_note
from atrox.events import ModelReasoningDelta, ModelTextDelta
from atrox.providers import ReasoningDelta, TextDelta
from atrox.providers.fake import Delay, RawToolCall, response

ESSAY = "Write a 1500-word essay about Rust into essay.md, then summarise it."
QUESTION = "What does notes.txt contain? Answer in one line."


def call(name: str, **arguments: Any) -> RawToolCall:
    return RawToolCall(name, json.dumps(arguments))


def shape(messages: tuple[Message, ...]) -> list[tuple[str, str]]:
    """Role and text of each message, for comparing a history's shape."""
    return [(message.role, message.text) for message in messages]


async def interrupt_when(rig: Rig, ready: Any) -> None:
    task = asyncio.create_task(rig.agent.run_turn(ESSAY))
    await wait_until(ready)
    assert rig.agent.interrupt("Esc")
    assert (await task).reason == "interrupted"


def thinking_forever() -> list[Any]:
    return [ReasoningDelta("The user wants an essay. Let me plan it. "), Delay(600)]


async def test_interrupted_while_thinking_the_next_request_says_the_task_was_cancelled() -> None:
    rig = make_rig([thinking_forever(), response("alpha")])
    await interrupt_when(rig, lambda: bool(rig.of(ModelReasoningDelta)))
    # Only reasoning had streamed: nothing of the answer is kept.
    assert shape(rig.agent.history) == [("user", ESSAY)]

    result = await rig.agent.run_turn(QUESTION)

    assert result.completed
    first, second = rig.requests()
    assert shape(second) == [
        ("system", rig.agent.prefix.system.text),
        ("user", ESSAY),
        ("user", interrupted_note()),
        ("user", QUESTION),
    ]
    # Append-only: the second request starts with the first one, byte for byte.
    assert second[: len(first)] == first
    note = second[2]
    assert isinstance(note, UserMessage)
    assert note.text.startswith(NOTE_PREFIX)
    assert "interrupted" in note.text
    assert "cancelled" in note.text
    assert_valid_history(rig.agent.history)


async def test_after_a_partial_answer_the_note_follows_the_kept_text() -> None:
    rig = make_rig([[TextDelta("Rust began in 2006 "), Delay(600)], response("alpha")])
    await interrupt_when(rig, lambda: bool(rig.of(ModelTextDelta)))

    await rig.agent.run_turn(QUESTION)

    assert shape(rig.agent.history) == [
        ("user", ESSAY),
        ("assistant", "Rust began in 2006 "),
        ("user", interrupted_note()),
        ("user", QUESTION),
        ("assistant", "alpha"),
    ]


async def test_after_cancelled_tool_calls_the_note_follows_their_results() -> None:
    gate = GateTool()
    rig = make_rig([response(tool_calls=[call("gate")]), response("alpha")], extra_tools=[gate])
    await interrupt_when(rig, gate.started.is_set)

    await rig.agent.run_turn(QUESTION)

    history = rig.agent.history
    assert [message.role for message in history] == [
        "user",
        "assistant",
        "tool",
        "user",
        "user",
        "assistant",
    ]
    assert isinstance(history[2], ToolMessage)
    assert history[2].text.startswith(CANCELLED_TEXT)
    assert history[3] == UserMessage.from_text(interrupted_note())
    assert history[4].text == QUESTION
    assert_valid_history(history)


async def test_the_note_is_given_once() -> None:
    rig = make_rig([thinking_forever(), response("alpha"), response("beta")])
    await interrupt_when(rig, lambda: bool(rig.of(ModelReasoningDelta)))

    await rig.agent.run_turn(QUESTION)
    await rig.agent.run_turn("and again?")

    notes = [m for m in rig.agent.history if m.text == interrupted_note()]
    assert len(notes) == 1


async def test_carrying_on_with_resume_turn_adds_no_cancel_note() -> None:
    rig = make_rig([thinking_forever(), response("Here is the essay."), response("alpha")])
    await interrupt_when(rig, lambda: bool(rig.of(ModelReasoningDelta)))

    resumed = await rig.agent.resume_turn()
    await rig.agent.run_turn(QUESTION)

    assert resumed.completed
    assert not any(m.text == interrupted_note() for m in rig.agent.history)
    assert shape(rig.agent.history) == [
        ("user", ESSAY),
        ("assistant", "Here is the essay."),
        ("user", QUESTION),
        ("assistant", "alpha"),
    ]


async def test_a_turn_that_ended_otherwise_adds_no_note() -> None:
    rig = make_rig([response("Done."), response("alpha")])

    await rig.agent.run_turn(ESSAY)
    await rig.agent.run_turn(QUESTION)

    assert [m.role for m in rig.agent.history] == ["user", "assistant", "user", "assistant"]


async def test_a_note_from_the_terminal_written_after_the_interrupt_comes_before_the_message() -> (
    None
):
    rig = make_rig([thinking_forever(), response("alpha")])
    await interrupt_when(rig, lambda: bool(rig.of(ModelReasoningDelta)))

    rig.agent.inject("[note from the user's terminal] The user undid the last write step.")
    await rig.agent.run_turn(QUESTION)

    assert shape(rig.agent.history)[1:4] == [
        ("user", interrupted_note()),
        ("user", "[note from the user's terminal] The user undid the last write step."),
        ("user", QUESTION),
    ]


async def test_a_resumed_session_whose_last_turn_was_interrupted_gets_the_note() -> None:
    rig = make_rig([response("alpha")])
    agent = Agent(
        rig.deps,
        rig.header,
        history=(UserMessage.from_text(ESSAY),),
        resumed=True,
        interrupted=True,
    )

    await agent.run_turn(QUESTION)

    assert shape(agent.history) == [
        ("user", ESSAY),
        ("user", interrupted_note()),
        ("user", QUESTION),
        ("assistant", "alpha"),
    ]
    assert isinstance(agent.history[-1], AssistantMessage)
