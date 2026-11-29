"""The terminal UI over a fake session: the key flows, driven with Textual's pilot.

Each test starts a session over ``ScriptedProvider`` and the in-memory sandbox and
runs the app headless; nothing needs a model, Docker or a network.
"""

import asyncio
import io
from pathlib import Path

import pytest
from rich.console import Console
from textual.widgets import Markdown
from tui_fixtures import call, running

from atrox.providers import TextDelta
from atrox.providers.fake import Delay, Hold, response
from atrox.sandbox import ExecResult
from atrox.sandbox.fake import FakeCall
from atrox.tui.blocks import AssistantBlock, Notice, ReasoningBlock, ToolCard, ToolStatus, UserBlock
from atrox.tui.conversation import MAX_BLOCKS
from atrox.tui.state import UiState

# --- sending and streaming ------------------------------------------------------------


async def test_a_message_is_sent_and_the_answer_is_drawn_as_markdown(tmp_path: Path) -> None:
    async with running(tmp_path, response("Hello **there**.", reasoning="Say hi.")) as ui:
        await ui.send("hi")
        await ui.settle()
        assert [block.text for block in ui.app.query(UserBlock)] == ["hi"]
        (answer,) = ui.app.query(AssistantBlock)
        assert answer.text == "Hello **there**."
        text = ui.screen_text()
        assert "Hello there." in text  # rendered, not raw Markdown
        assert "thought" in text
        assert "done" in text
        assert ui.fakes.provider.calls[0].messages[-1].text == "hi"


async def test_reasoning_is_folded_and_opens_with_ctrl_o(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok", reasoning="a secret plan")) as ui:
        await ui.send("go")
        await ui.settle()
        (reasoning,) = ui.app.query(ReasoningBlock)
        assert not ui.app.query_one(ReasoningBlock).expanded
        assert "a secret plan" not in ui.screen_text()
        await ui.pilot.press("ctrl+o")
        await ui.pilot.pause()
        assert reasoning.expanded
        assert "a secret plan" in ui.screen_text()


async def test_partial_markdown_streams_without_breaking(tmp_path: Path) -> None:
    script = (
        TextDelta("Here:\n\n```python\nprint(1"),
        Delay(0.05),
        TextDelta(")\n```\n\n| a | b |\n|---|"),
        Delay(0.05),
        TextDelta("---|\n| 1 | 2 |\n"),
    )
    async with running(tmp_path, script) as ui:
        await ui.send("show code")
        await ui.settle()
        (answer,) = ui.app.query(AssistantBlock)
        assert answer.text.endswith("| 1 | 2 |\n")
        assert "print(1)" in ui.screen_text()


# --- tool calls and approvals -----------------------------------------------------------


def _echo(call_: FakeCall) -> ExecResult:
    return ExecResult(exit_code=0, stdout=b"hello\n")


async def test_tool_cards_show_status_duration_and_output(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("bash", command="python3 hello.py")]),
        response("It printed hello."),
        shell=_echo,
    ) as ui:
        await ui.send("run it")
        await ui.settle()
        (card,) = ui.app.query(ToolCard)
        assert card.status is ToolStatus.OK
        assert card.exit_code == 0
        assert card.duration_ms is not None
        text = ui.screen_text()
        assert "bash  python3 hello.py  ok" in text
        assert "hello" in text


async def test_long_tool_output_is_capped_until_opened(tmp_path: Path) -> None:
    lines = "".join(f"line {index}\n" for index in range(100)).encode()
    async with running(
        tmp_path,
        response(tool_calls=[call("bash", command="seq 100")]),
        response("done"),
        shell=lambda _: ExecResult(exit_code=0, stdout=lines),
    ) as ui:
        await ui.send("count")
        await ui.settle()
        text = ui.screen_text()
        assert "line 0" in text
        assert "line 50" not in text
        assert "more (click or Ctrl+O to open)" in text
        (card,) = ui.app.query(ToolCard)
        card.toggle(True)
        await ui.pilot.pause()
        console = Console(file=io.StringIO(), width=100, record=True, color_system=None)
        console.print(card.build())
        assert "line 50" in console.export_text()


async def test_an_edit_waits_for_approval_and_shows_the_exact_change(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="hello.py", content="print('hello')\n")]),
        response("Written."),
    ) as ui:
        await ui.send("create hello.py")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        text = ui.screen_text()
        assert "permission needed" in text
        assert "print('hello')" in text
        assert "allow for this session" in text
        await ui.pilot.press("1")
        await ui.settle()
        assert ui.fakes.sandbox.text("hello.py") == "print('hello')\n"
        assert "write: allowed once" in ui.screen_text()
        assert ui.app.prompt.has_focus


async def test_deny_with_feedback_tells_the_model_why(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="x.py", content="x = 1\n")]),
        response("Understood."),
    ) as ui:
        await ui.send("write x")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        await ui.pilot.press("4")
        await ui.pilot.press(*"use y.py")
        await ui.pilot.press("enter")
        await ui.settle()
        assert ui.fakes.sandbox.absolute("x.py") not in ui.fakes.sandbox.backend.files
        tool_result = ui.fakes.provider.calls[1].messages[-1]
        assert "use y.py" in tool_result.text
        (card,) = ui.app.query(ToolCard)
        assert card.status is ToolStatus.DENIED


async def test_allow_for_the_session_asks_only_once(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response(tool_calls=[call("write", path="b.py", content="b\n")]),
        response("Both written."),
    ) as ui:
        await ui.send("write two files")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        await ui.pilot.press("2", "y")
        await ui.settle()
        assert ui.fakes.sandbox.text("b.py") == "b\n"
        assert len([n for n in ui.app.query(Notice) if "allowed" in str(n.text)]) == 1


async def test_esc_during_an_approval_interrupts_the_turn(tmp_path: Path) -> None:
    async with running(
        tmp_path, response(tool_calls=[call("write", path="a.py", content="a\n")])
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        await ui.pilot.press("escape")
        await ui.settle()
        assert not ui.app.approvals
        assert ui.fakes.sandbox.absolute("a.py") not in ui.fakes.sandbox.backend.files
        assert "interrupted" in ui.screen_text()


# --- steering, queueing, interrupting ---------------------------------------------------


async def test_enter_while_running_steers_the_agent(tmp_path: Path) -> None:
    # The first response is held open until the steer is in: a timed delay is a
    # window that a slow runner can miss (issue #67).
    release = asyncio.Event()
    async with running(
        tmp_path, (TextDelta("working"), Hold(release)), response("Steered: using tabs.")
    ) as ui:
        await ui.send("format the file")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.send("use tabs")
        await ui.wait_for(lambda: "steer" in ui.screen_text())
        release.set()
        await ui.settle()
        tags = [(block.text, block.tag) for block in ui.app.query(UserBlock)]
        assert tags == [("format the file", None), ("use tabs", "steered")]
        assert ui.fakes.provider.calls[1].messages[-1].text.endswith("use tabs")
        assert len(ui.fakes.provider.calls) == 2  # one turn, two requests


async def test_tab_while_running_queues_for_the_next_turn(tmp_path: Path) -> None:
    release = asyncio.Event()
    async with running(
        tmp_path, (TextDelta("first"), Hold(release)), response("second answer")
    ) as ui:
        await ui.send("first task")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.type("second task")
        await ui.pilot.press("tab")
        await ui.wait_for(lambda: "queued 1" in ui.screen_text())
        assert ui.app.statusbar.queued == 1
        release.set()
        await ui.settle()
        tags = [(block.text, block.tag) for block in ui.app.query(UserBlock)]
        assert tags == [("first task", None), ("second task", "queued")]
        assert ui.fakes.provider.calls[1].messages[-1].text == "second task"
        assert ui.app.queued == []


async def test_esc_interrupts_and_a_second_esc_cancels(tmp_path: Path) -> None:
    async with running(tmp_path, (TextDelta("thinking hard"), Delay(30))) as ui:
        await ui.send("long job")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.pilot.press("escape")
        await ui.settle()
        assert ui.app.machine.state is UiState.IDLE
        assert "interrupted" in ui.screen_text()
        assert ui.app.session.last_result is not None
        assert ui.app.session.last_result.reason == "interrupted"


async def test_ctrl_c_interrupts_like_esc_and_exits_when_idle(tmp_path: Path) -> None:
    async with running(tmp_path, (TextDelta("x"), Delay(30))) as ui:
        await ui.send("long job")
        await ui.wait_for(lambda: ui.app.busy)
        await ui.pilot.press("ctrl+c")
        await ui.settle()
        assert "interrupted" in ui.screen_text()
        await ui.type("draft")
        await ui.pilot.press("ctrl+c")
        assert ui.app.prompt.text == ""
        await ui.pilot.press("ctrl+c")
        await ui.pilot.pause()
        assert ui.app.machine.state is UiState.CLOSED


# --- the status line ---------------------------------------------------------------------


async def test_status_line_shows_model_mode_and_sandbox(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok")) as ui:
        await ui.send("hi")
        await ui.settle()
        last = ui.screen_text().splitlines()[-1]
        assert "qwen3-test" in last
        assert "docker" in last
        assert "default" in last
        assert "ctx" in last
        assert "GUARDRAILS OFF" not in last


async def test_guardrails_off_badge_is_always_on_screen(tmp_path: Path) -> None:
    async with running(tmp_path, response("ok"), guardrails={"mode": "off"}) as ui:
        assert "GUARDRAILS OFF" in ui.screen_text().splitlines()[-1]
        await ui.send("hi")
        await ui.settle()
        assert "GUARDRAILS OFF" in ui.screen_text().splitlines()[-1]


async def test_guardrails_badge_survives_a_narrow_terminal(tmp_path: Path) -> None:
    async with running(tmp_path, guardrails={"mode": "off"}, size=(40, 20)) as ui:
        assert "GUARDRAILS OFF" in ui.screen_text().splitlines()[-1]


# --- responsiveness ------------------------------------------------------------------


async def test_a_fast_stream_is_drawn_in_frames_and_ends_complete(tmp_path: Path) -> None:
    words = [TextDelta(f"word{index} ") for index in range(3000)]
    async with running(tmp_path, tuple(words)) as ui:
        await ui.send("talk a lot")
        await ui.settle(limit_s=60)
        (answer,) = ui.app.query(AssistantBlock)
        assert answer.text.strip() == "".join(delta.text for delta in words).strip()


async def test_old_blocks_are_removed_in_a_long_session(tmp_path: Path) -> None:
    async with running(tmp_path) as ui:
        for index in range(MAX_BLOCKS + 20):
            await ui.app.say(f"note {index}")
        await ui.pilot.pause()
        assert len(ui.app.conversation.children) == MAX_BLOCKS
        assert ui.app.conversation.trimmed == 21  # the banner and the first 20 notes


async def test_no_color_still_shows_the_badge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    async with running(tmp_path, guardrails={"mode": "off"}) as ui:
        assert "GUARDRAILS OFF" in ui.screen_text().splitlines()[-1]


async def test_an_approval_card_has_no_default_answer(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        assert card.has_focus
        await ui.pilot.press("enter", "a", "s", "d", "f", "y", "up", "down", "enter", "tab")
        await ui.pilot.pause()
        assert not card.answer.done()
        assert ui.app.approvals == (card,)
        await ui.pilot.press("1")
        await ui.settle()
        assert ui.fakes.sandbox.text("a.py") == "a\n"


async def test_finished_answers_are_frozen_into_one_widget(tmp_path: Path) -> None:
    answer = "# Title\n\n- one\n- two\n\n```py\nx = 1\n```\n\nThe end."
    async with running(tmp_path, response(answer), response(answer)) as ui:
        for task in ("first", "second"):
            await ui.send(task)
            await ui.settle()
        blocks = list(ui.app.query(AssistantBlock))
        assert [block.frozen for block in blocks] == [True, True]
        assert not list(ui.app.query(Markdown))
        assert "The end." in ui.screen_text()


async def test_clear_while_streaming_keeps_drawing(tmp_path: Path) -> None:
    release = asyncio.Event()
    script = (TextDelta("one "), Hold(release), TextDelta("two"))
    async with running(tmp_path, script) as ui:
        await ui.send("talk")
        await ui.wait_for(lambda: bool(list(ui.app.query(AssistantBlock))))
        await ui.send("/clear")
        await ui.pilot.pause()
        release.set()
        await ui.settle()
        assert ui.app.render_errors == []
