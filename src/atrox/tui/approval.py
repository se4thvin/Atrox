"""The inline approval card: what will run, and four answers chosen with the keyboard.

The card shows exactly what the policy is asked about, never a summary of it: the
whole command line of a shell call, the complete diff of an edit, the complete
content of a write, the address of a request, and for anything else the call's
arguments as JSON. Long views scroll inside the card (it has a height limit), so a
large write cannot push the answers off screen.

Keys: ``1``..``4`` (or ``a``/``s``/``d``/``f``) pick an answer at once; Up and Down
move the selection and Enter confirms it. "Deny and say why" opens a line for the
feedback, which becomes the denial's reason the model reads; Enter sends it and Esc
goes back to the answers. Esc on the answers is left to the application (it
interrupts the turn, which withdraws the question).
"""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Final

from rich.console import Group, RenderableType
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.widgets import Input, Static

from atrox.safety import ApprovalChoice, ApprovalPrompt, ApprovalResponse
from atrox.tui.diff import call_view, code_block, payload_view
from atrox.tui.text import clean
from atrox.tui.theme import GLYPH, Palette, palette_named

__all__ = ["ANSWERS", "Answer", "ApprovalCard", "action_view", "describe_answer"]

_SHELL_TOOLS: Final[frozenset[str]] = frozenset({"bash", "shell", "bash_background"})
_URL_KEYS: Final[tuple[str, ...]] = ("url", "uri", "href", "endpoint")


@dataclass(frozen=True, slots=True)
class Answer:
    """One answer the card offers.

    Attributes:
        key: The digit that picks it.
        letter: The letter that picks it.
        label: What the card says.
        choice: The answer given to the policy.
        feedback: Whether the person is asked to say why.
    """

    key: str
    letter: str
    label: str
    choice: ApprovalChoice
    feedback: bool = False


ANSWERS: Final[tuple[Answer, ...]] = (
    Answer("1", "a", "allow once", ApprovalChoice.ALLOW_ONCE),
    Answer("2", "s", "allow for this session", ApprovalChoice.ALLOW_SESSION),
    Answer("3", "d", "deny", ApprovalChoice.DENY),
    Answer("4", "f", "deny and say why", ApprovalChoice.DENY, feedback=True),
)
"""The answers, in the order the card lists them."""


def action_view(prompt: ApprovalPrompt, palette: Palette) -> RenderableType:
    """Return the exact action of ``prompt``: command, diff, content, address or payload."""
    action = prompt.action
    arguments: Mapping[str, Any] = action.arguments
    if action.kind != "tool_call":
        # A plugin, a secret, a network domain: the thing itself is what matters.
        subject = Text(clean(action.tool), style=f"bold {palette.foreground}")
        return Group(subject, payload_view(arguments, palette)) if arguments else subject
    command = arguments.get("command")
    if action.tool in _SHELL_TOOLS and isinstance(command, str):
        return code_block(clean(command), "bash", palette)
    view = call_view(action.tool, arguments, palette, max_lines=None)
    if view is not None:
        return Group(Text(view.title, style=palette.muted), view.body)
    parts: list[RenderableType] = []
    for key in _URL_KEYS:
        value = arguments.get(key)
        if isinstance(value, str):
            method = arguments.get("method")
            line = Text()
            if isinstance(method, str):
                line.append(f"{clean(method).upper()} ", style=f"bold {palette.warning}")
            line.append(clean(value), style=f"underline {palette.foreground}")
            parts.append(line)
            break
    parts.append(payload_view(arguments, palette) if arguments else Text("(no arguments)"))
    return Group(*parts)


def _session_scope(prompt: ApprovalPrompt) -> str:
    if prompt.scope == "tool":
        return f"later `{clean(prompt.action.tool)}` calls that would ask for the same reason"
    return "this exact call, if it comes again"


class ApprovalCard(Vertical, can_focus=True):
    """One approval request, answered with the keyboard (or a click on an answer)."""

    DEFAULT_CSS: ClassVar[str] = """
    ApprovalCard {
        height: auto;
        margin: 1 0 1 0;
        padding: 0 1;
        border: round $warning;
        background: $surface;
    }
    ApprovalCard:focus-within { border: round $accent; }
    ApprovalCard > .approval-view { max-height: 18; height: auto; padding: 0 0 0 2; }
    ApprovalCard Input { margin: 0 0 0 2; border: tall $panel; }
    ApprovalCard Input.-hidden { display: none; }
    """

    def __init__(self, prompt: ApprovalPrompt) -> None:
        """Create the card for ``prompt``; :attr:`answer` resolves with the choice."""
        super().__init__(classes="approval")
        self.prompt: Final[ApprovalPrompt] = prompt
        self.answer: Final[asyncio.Future[ApprovalResponse]] = (
            asyncio.get_running_loop().create_future()
        )
        self.selected: int = 0
        self._head: Final[Static] = Static("", classes="approval-head")
        self._view: Final[Static] = Static("", classes="approval-body")
        self._answers: Final[Static] = Static("", classes="approval-answers")
        self._feedback: Final[Input] = Input(
            placeholder="what should the agent do instead? (Enter sends, Esc goes back)",
            classes="-hidden",
        )

    @property
    def palette(self) -> Palette:
        """The colours of the current theme."""
        return palette_named(self.app.theme)

    def compose(self) -> ComposeResult:
        """Yield the header, the scrollable view, the answers and the feedback line."""
        yield self._head
        with VerticalScroll(classes="approval-view"):
            yield self._view
        yield self._answers
        yield self._feedback

    def on_mount(self) -> None:
        """Draw the card."""
        self.paint()

    def paint(self) -> None:
        """Draw the card again (after a selection or theme change)."""
        palette, prompt = self.palette, self.prompt
        head = Text()
        head.append(f"{GLYPH.pending} ", style=f"bold {palette.warning}")
        head.append("permission needed  ", style=f"bold {palette.warning}")
        head.append(clean(prompt.action.tool), style=f"bold {palette.foreground}")
        head.append(f"  {GLYPH.dot}  mode {prompt.mode.value}", style=palette.muted)
        lines: list[RenderableType] = [head]
        lines.append(Text(f"  {clean(prompt.reason)}", style=palette.foreground))
        for finding in prompt.findings:
            lines.append(Text(f"  {GLYPH.dot} {clean(finding.detail)}", style=palette.warning))
        lines.append(Text(f"  rule {clean(prompt.rule_id)}", style=palette.muted))
        self._head.update(Group(*lines))
        self._view.update(action_view(prompt, palette))
        answers = Text()
        for index, answer in enumerate(ANSWERS):
            chosen = index == self.selected
            answers.append(f"{GLYPH.prompt if chosen else ' '} ", style=palette.accent)
            answers.append(
                f"{answer.key} {answer.label}",
                style=f"bold {palette.foreground}" if chosen else palette.foreground,
            )
            if answer.choice is ApprovalChoice.ALLOW_SESSION:
                answers.append(f"  ({_session_scope(prompt)})", style=palette.muted)
            answers.append("\n")
        answers.append(
            "  ↑↓ choose  ·  Enter confirms  ·  1-4 or a/s/d/f  ·  Esc interrupts the turn",
            style=palette.muted,
        )
        self._answers.update(answers)

    # --- answering ------------------------------------------------------------------------

    def choose(self, index: int) -> None:
        """Give answer ``index`` of :data:`ANSWERS` (or open the feedback line for it)."""
        if self.answer.done():
            return
        self.selected = index
        answer = ANSWERS[index]
        if answer.feedback:
            self.paint()
            self._feedback.remove_class("-hidden")
            self._feedback.focus()
            return
        self.answer.set_result(ApprovalResponse(answer.choice, approver="user"))

    def deny_with(self, feedback: str) -> None:
        """Deny, telling the model ``feedback`` (a plain denial if it is empty)."""
        if self.answer.done():
            return
        text = feedback.strip()
        self.answer.set_result(
            ApprovalResponse(ApprovalChoice.DENY, feedback=text or None, approver="user")
        )

    def on_key(self, event: events.Key) -> None:
        """Pick, move or confirm with the keyboard (the feedback line has its own keys)."""
        if self._feedback.has_focus:
            if event.key == "escape":
                event.stop()
                self._feedback.add_class("-hidden")
                self.focus()
            return
        key = event.key
        for index, answer in enumerate(ANSWERS):
            if key in (answer.key, answer.letter):
                event.stop()
                self.choose(index)
                return
        if key in ("up", "k"):
            event.stop()
            self.selected = (self.selected - 1) % len(ANSWERS)
            self.paint()
        elif key in ("down", "j"):
            event.stop()
            self.selected = (self.selected + 1) % len(ANSWERS)
            self.paint()
        elif key == "enter":
            event.stop()
            self.choose(self.selected)

    @on(Input.Submitted)
    def _feedback_sent(self, event: Input.Submitted) -> None:
        event.stop()
        self.deny_with(event.value)


def describe_answer(response: ApprovalResponse) -> str:
    """Return a short line about an answer, for the conversation."""
    if response.choice is ApprovalChoice.ALLOW_ONCE:
        return "allowed once"
    if response.choice is ApprovalChoice.ALLOW_SESSION:
        return "allowed for this session"
    return f"denied: {response.feedback}" if response.feedback else "denied"
