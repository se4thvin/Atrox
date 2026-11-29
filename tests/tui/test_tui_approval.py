"""The approval card: exact, bounded, and hard to answer by accident."""

import asyncio
import io
import time
from pathlib import Path

from rich.console import Console
from tui_fixtures import call, running

from atrox.providers.fake import Delay, response
from atrox.safety import Action, ApprovalChoice, ApprovalOrigin, ApprovalPrompt
from atrox.tui.approval import CARD_LINES, approval_body, full_text, render_body
from atrox.tui.exact import LINE_CHARS, diff_of, exact_lines, visible
from atrox.tui.responder import TuiResponder
from atrox.tui.theme import DARK
from atrox.tui.viewer import TextViewer

ESC = chr(0x1B)
RLO = chr(0x202E)
ZWSP = chr(0x200B)


def prompt_for(tool: str, **arguments: object) -> ApprovalPrompt:
    return ApprovalPrompt(
        approval_id="a1", action=Action(tool, arguments), rule_id="r", reason="why"
    )


def plain(prompt: ApprovalPrompt) -> str:
    console = Console(file=io.StringIO(), width=120, record=True, color_system=None)
    console.print(render_body(approval_body(prompt), DARK))
    return console.export_text()


# --- exact text -------------------------------------------------------------------------


def test_control_and_invisible_characters_are_written_out() -> None:
    text = f"echo ok{ESC}[2J{chr(13)}rm -rf /{RLO}txt.exe{ZWSP}"
    shown = visible(text)
    assert "\\x1b[2J" in shown
    assert "\\r" in shown
    assert "<U+202E>" in shown
    assert "<U+200B>" in shown
    assert ESC not in shown
    assert RLO not in shown
    card = plain(prompt_for("bash", command=text))
    assert "\\x1b[2J" in card
    assert "<U+202E>txt.exe" in card


def test_every_shell_argument_is_shown() -> None:
    card = plain(prompt_for("bash", command="npm run dev", run_in_background=True, timeout_s=600))
    assert "npm run dev" in card
    assert "run_in_background: true" in card
    assert "timeout_s: 600" in card
    assert "background" in card.split("npm run dev")[1]


def test_long_lines_are_marked_not_cut_silently() -> None:
    line = "x" * (LINE_CHARS + 500) + "TAIL"
    card = plain(prompt_for("write", path="min.js", content=line))
    assert "line cut: +504 chars" in card
    assert "long lines cut" not in card  # that note is the card's, not the body's
    body = approval_body(prompt_for("write", path="min.js", content=line))
    assert body.exact.cut_lines == 1
    assert full_text(prompt_for("write", path="min.js", content=line))[-1].endswith("TAIL")


def test_bodies_are_bounded() -> None:
    content = "".join(f"line {n}\n" for n in range(10_000))
    body = approval_body(prompt_for("write", path="big.txt", content=content))
    assert len(body.exact.lines) == CARD_LINES
    assert body.exact.hidden == 10_000 - CARD_LINES
    assert body.title == "big.txt  10000 lines"
    whole = exact_lines(content, max_lines=None, numbered=True)
    assert whole.total == 10_000
    assert whole.complete


def test_a_huge_edit_is_shown_without_matching() -> None:
    old = "a\n" * 150_000
    started = time.perf_counter()
    exact, added, removed = diff_of(old, old + "b\n", max_lines=10)
    assert time.perf_counter() - started < 1.0
    assert (added, removed) == (150_001, 150_000)
    assert len(exact.lines) == 10


# --- the card in the app --------------------------------------------------------------


async def test_a_5_mb_write_puts_its_card_up_fast(tmp_path: Path) -> None:
    content = "".join(f"{n:08d} some generated data line\n" for n in range(150_000))
    assert len(content) > 5_000_000
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="big.txt", content=content)]),
        response("ok"),
    ) as ui:
        awaiting: list[float] = []
        original = ui.app._ask

        async def timed(prompt: ApprovalPrompt) -> object:
            awaiting.append(time.perf_counter())
            return await original(prompt)

        ui.app._responder.attach(timed)  # type: ignore[arg-type]
        await ui.send("write a big file")
        await ui.wait_for(lambda: bool(ui.app.approvals), limit_s=60)
        shown = time.perf_counter() - awaiting[0]
        assert shown < 1.0, f"the card took {shown:.2f}s"
        text = ui.screen_text()
        assert f"{150_000 - CARD_LINES} more lines hidden" in text
        assert "press v to view all" in text
        await ui.pilot.press("v")
        await ui.wait_for(lambda: isinstance(ui.app.screen, TextViewer), limit_s=30)
        viewer = ui.app.screen
        assert isinstance(viewer, TextViewer)
        assert viewer.lines[-1].endswith("00149999 some generated data line")
        await ui.pilot.press("escape")
        await ui.wait_for(lambda: not isinstance(ui.app.screen, TextViewer))
        assert ui.app.approvals  # closing the viewer answers nothing
        await ui.pilot.press("3")
        await ui.settle(limit_s=60)


async def test_the_view_scrolls_from_the_keyboard(tmp_path: Path) -> None:
    content = "".join(f"line {n}\n" for n in range(100))
    async with running(
        tmp_path, response(tool_calls=[call("write", path="a.txt", content=content)])
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        scroll = card.query_one(".approval-view")
        assert scroll.scroll_y == 0
        assert "rows 1-" in ui.screen_text()
        await ui.pilot.press("pagedown")
        await ui.pilot.pause()
        assert scroll.scroll_y > 0
        await ui.pilot.press("end")
        await ui.pilot.pause()
        assert scroll.scroll_y == scroll.max_scroll_y
        await ui.pilot.press("home")
        await ui.pilot.pause()
        assert scroll.scroll_y == 0
        await ui.pilot.press("escape")
        await ui.settle()


async def test_allow_for_the_session_needs_a_confirmation(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        await ui.pilot.press("2")
        await ui.pilot.pause()
        assert not card.answer.done()
        assert "press y to allow for this session" in ui.screen_text()
        await ui.pilot.press("2")  # a repeat is not the confirmation
        await ui.pilot.pause()
        assert not card.answer.done()
        await ui.pilot.press("2", "y")
        await ui.settle()
        assert ui.app.session.policy is not None
        assert ui.app.session.policy.session_rules


async def test_answer_keys_wait_for_a_pause_in_typing(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        (Delay(0.2), *response(tool_calls=[call("write", path="a.py", content="a\n")])),
        response("ok"),
        quiet_s=0.7,
    ) as ui:
        await ui.send("write")
        await ui.type("retry step ")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        assert card.has_focus
        # Still typing when the card appeared: the digits are text, not answers.
        for key in ("2", "y", "space", "1", "backspace", "4"):
            await ui.pilot.press(key)
            await asyncio.sleep(0.1)
        await ui.pilot.pause()
        assert not card.answer.done()
        assert ui.app.prompt.text == "retry step 2y 4"
        # A paste is typing too.
        from textual.events import Paste  # noqa: PLC0415 - only here

        ui.app.post_message(Paste(" and more"))
        await ui.pilot.press("1")
        await ui.pilot.pause()
        assert not card.answer.done()
        assert ui.app.prompt.text == "retry step 2y 4 and more1"
        # After a pause, the digit answers.
        await asyncio.sleep(0.8)
        await ui.pilot.press("1")
        await ui.settle()
        assert ui.fakes.sandbox.text("a.py") == "a\n"
        assert ui.app.prompt.text == "retry step 2y 4 and more1"
        assert ui.app.prompt.has_focus


async def test_a_tainted_session_is_named_on_the_card(tmp_path: Path) -> None:
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
    ) as ui:
        ui.app.status.tainted = True
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        assert "this session has read untrusted content" in ui.screen_text()
        assert "untrusted content" in ui.screen_text().splitlines()[-1]
        await ui.pilot.press("3")
        await ui.settle()


async def test_only_a_pressed_key_is_a_human_answer(tmp_path: Path) -> None:
    unattached = TuiResponder()
    answer = await unattached.respond(prompt_for("bash", command="git push"))
    assert answer.origin is ApprovalOrigin.EXTENSION
    assert answer.choice is ApprovalChoice.DENY
    async with running(
        tmp_path,
        response(tool_calls=[call("write", path="a.py", content="a\n")]),
        response("ok"),
    ) as ui:
        await ui.send("write")
        await ui.wait_for(lambda: bool(ui.app.approvals))
        (card,) = ui.app.approvals
        await ui.pilot.press("1")
        await ui.settle()
        assert card.answer.result().origin is ApprovalOrigin.HUMAN
