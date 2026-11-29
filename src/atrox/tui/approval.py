r"""The inline approval card: exactly what will run, and answers that cannot slip out.

What it shows
-------------

The card shows the action the policy is asked about, never a summary of it:

* a shell call: the whole command line, then *every* other argument
  (``run_in_background``, ``timeout_s`` ...);
* ``edit``: the diff; ``write``: the content, with line numbers;
* a request: the method and address, then the payload;
* anything else: the arguments as JSON.

Control characters and invisible or bidirectional characters are written out
(``\x1b``, ``<U+202E>``, see ``atrox.tui.exact``), never deleted or passed through.
Nothing is cut silently: the card shows at most :data:`CARD_LINES` lines and
:data:`~atrox.tui.exact.LINE_CHARS` characters per line and says how much more there
is; ``v`` opens the whole text in a viewer that renders only what is on screen
(``atrox.tui.viewer``). The view scrolls with Up/Down, PgUp/PgDn, Home/End.

The body is prepared off the event loop (:func:`approval_body` in a thread, bounded
by the limits above), so a 5 MB ``write`` puts its card up as fast as a small one
and the engine never waits for it.

How it is answered
------------------

The card takes focus when it appears, so it can be answered from the keyboard. A
person who was typing must not answer by accident, so:

* an answer key (``1``..``4``, ``y``, ``v``) counts only after :data:`QUIET_S`
  seconds without any key or paste reaching the card; every key restarts that
  wait;
* every key that is not taken as an answer (typing, a digit that came too soon, a
  paste) goes to the prompt, so nothing typed is lost;
* there is no default: Enter answers nothing;
* ``2`` (allow for the session) needs a confirmation, ``y``.

"Deny and say why" opens a line for the feedback, which becomes the denial's reason
the model reads; Enter sends it and Esc goes back. Esc on the card is left to the
application (it interrupts the turn, which withdraws the question).

Where the card is in being answered is an explicit state machine
(``docs/ARCHITECTURE.md`` section 3)::

    CHOOSING --1 or 3-----------------------------------> ANSWERED
    CHOOSING --2--> CONFIRMING --y----------------------> ANSWERED
                    CONFIRMING --any other key----------> CHOOSING
    CHOOSING --4--> FEEDBACK   --Enter------------------> ANSWERED
                    FEEDBACK   --Esc--------------------> CHOOSING

A digit taken in ``CONFIRMING`` or ``FEEDBACK`` picks again, as in ``CHOOSING``.
The card's future can also end without an answer (the turn was interrupted and the
question withdrawn); the card is removed then, in whatever state it is in.
"""

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, ClassVar, Final

from rich.console import Group, RenderableType
from rich.text import Text
from textual import events, on
from textual.app import ComposeResult
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.widgets import Input, Static

from atrox.core import StateMachine
from atrox.safety import ApprovalChoice, ApprovalOrigin, ApprovalPrompt, ApprovalResponse
from atrox.tui.diff import EDIT_TOOLS, WRITE_TOOLS, lexer_for, render_exact
from atrox.tui.exact import ExactText, diff_of, exact_lines, visible, visible_parts
from atrox.tui.theme import GLYPH, Palette, palette_named

__all__ = [
    "ANSWERS",
    "APPROVAL_CARD_TRANSITIONS",
    "CARD_LINES",
    "QUIET_S",
    "Answer",
    "ApprovalBody",
    "ApprovalCard",
    "ApprovalCardState",
    "action_view",
    "approval_body",
    "describe_answer",
    "full_text",
    "new_approval_card_machine",
]

CARD_LINES: Final[int] = 200
"""Most lines of an action the card itself shows."""

QUIET_S: Final[float] = 0.7
"""Seconds without input after which an answer key counts."""

_SHELL_TOOLS: Final[frozenset[str]] = frozenset({"bash", "shell", "bash_background"})
_URL_KEYS: Final[tuple[str, ...]] = ("url", "uri", "href", "endpoint")
_SCROLL_KEYS: Final[frozenset[str]] = frozenset({"up", "down", "pageup", "pagedown", "home", "end"})
_CONFIRM_KEY: Final[str] = "y"
_VIEW_KEY: Final[str] = "v"
_FORWARDED: Final[Mapping[str, str]] = MappingProxyType({"enter": "\n", "tab": "\t", "space": " "})


@dataclass(frozen=True, slots=True)
class Answer:
    """One answer the card offers.

    Attributes:
        key: The digit that picks it.
        label: What the card says.
        choice: The answer given to the policy.
        feedback: Whether the person is asked to say why.
        confirm: Whether it needs :data:`_CONFIRM_KEY` after the digit.
    """

    key: str
    label: str
    choice: ApprovalChoice
    feedback: bool = False
    confirm: bool = False


ANSWERS: Final[tuple[Answer, ...]] = (
    Answer("1", "allow once", ApprovalChoice.ALLOW_ONCE),
    Answer("2", "allow for this session", ApprovalChoice.ALLOW_SESSION, confirm=True),
    Answer("3", "deny", ApprovalChoice.DENY),
    Answer("4", "deny and say why", ApprovalChoice.DENY, feedback=True),
)
"""The answers, in the order the card lists them."""


class ApprovalCardState(Enum):
    """Where an approval card is in being answered."""

    CHOOSING = "choosing"
    """Waiting for an answer key."""
    CONFIRMING = "confirming"
    """An answer that needs a confirmation was picked: waiting for its key."""
    FEEDBACK = "feedback"
    """The answer that asks why was picked: the feedback line is open."""
    ANSWERED = "answered"
    """The card gave its answer."""


APPROVAL_CARD_TRANSITIONS: Final[Mapping[ApprovalCardState, frozenset[ApprovalCardState]]] = (
    MappingProxyType(
        {
            ApprovalCardState.CHOOSING: frozenset(
                {
                    ApprovalCardState.CONFIRMING,
                    ApprovalCardState.FEEDBACK,
                    ApprovalCardState.ANSWERED,
                }
            ),
            ApprovalCardState.CONFIRMING: frozenset(
                {
                    ApprovalCardState.CHOOSING,
                    ApprovalCardState.FEEDBACK,
                    ApprovalCardState.ANSWERED,
                }
            ),
            ApprovalCardState.FEEDBACK: frozenset(
                {
                    ApprovalCardState.CHOOSING,
                    ApprovalCardState.CONFIRMING,
                    ApprovalCardState.ANSWERED,
                }
            ),
            ApprovalCardState.ANSWERED: frozenset(),
        }
    )
)


def new_approval_card_machine() -> StateMachine[ApprovalCardState]:
    """Return an approval card machine in ``CHOOSING``."""
    return StateMachine(ApprovalCardState.CHOOSING, APPROVAL_CARD_TRANSITIONS, name="approval_card")


# --- the body: plain data, built in a thread -----------------------------------------


@dataclass(frozen=True, slots=True)
class ApprovalBody:
    """What the card shows of an action, bounded.

    Attributes:
        title: A line above the text, e.g. ``src/app.py  +3 -1``.
        exact: The main text (command, diff, content or payload), bounded.
        lexer: How to highlight it (``bash``, ``diff``, a language, ``json``, ``text``).
        subject: The thing acted on for a non-tool action, or a request line.
        extras: The arguments not in the main text, as ``(name, JSON value)``.
        warnings: Arguments that change the nature of the call, in words.
    """

    title: str
    exact: ExactText
    lexer: str
    subject: str = ""
    extras: tuple[tuple[str, str], ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)


def _json(value: object) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return repr(value)


def _payload(arguments: Mapping[str, Any]) -> str:
    try:
        return json.dumps(dict(arguments), ensure_ascii=False, indent=2, sort_keys=True)
    except (TypeError, ValueError):
        return repr(dict(arguments))


def _main_text(prompt: ApprovalPrompt) -> tuple[str, str, str, frozenset[str]]:
    """Return the title, the main text, its lexer and the arguments it covers."""
    action = prompt.action
    arguments = action.arguments
    path = arguments.get("path")
    command = arguments.get("command")
    if action.kind == "tool_call" and action.tool in _SHELL_TOOLS and isinstance(command, str):
        return "", command, "bash", frozenset({"command"})
    if action.kind == "tool_call" and isinstance(path, str):
        content = arguments.get("content")
        if action.tool in WRITE_TOOLS and isinstance(content, str):
            return path, content, lexer_for(path), frozenset({"path", "content"})
        old, new = arguments.get("old_text"), arguments.get("new_text")
        if action.tool in EDIT_TOOLS and isinstance(old, str) and isinstance(new, str):
            return path, "", "diff", frozenset({"path", "old_text", "new_text"})
    return "", _payload(arguments) if arguments else "", "json", frozenset(arguments)


def approval_body(prompt: ApprovalPrompt, *, max_lines: int | None = CARD_LINES) -> ApprovalBody:
    """Return the card's view of ``prompt``. Bounded work; safe to run in a thread."""
    action = prompt.action
    arguments = action.arguments
    title, text, lexer, covered = _main_text(prompt)
    if lexer == "diff":
        exact, added, removed = diff_of(
            str(arguments["old_text"]), str(arguments["new_text"]), max_lines=max_lines
        )
        title = f"{title}  +{added} -{removed}"
    else:
        exact = exact_lines(text, max_lines=max_lines, numbered=action.tool in WRITE_TOOLS)
        if title:
            title = f"{title}  {exact.total} line{'' if exact.total == 1 else 's'}"
    subject = action.tool if action.kind != "tool_call" else ""
    for key in _URL_KEYS:
        value = arguments.get(key)
        if isinstance(value, str) and action.kind == "tool_call":
            method = arguments.get("method")
            subject = f"{method.upper()} {value}" if isinstance(method, str) else value
            break
    extras = tuple(
        (key, _json(value)) for key, value in sorted(arguments.items()) if key not in covered
    )
    warnings: list[str] = []
    if arguments.get("run_in_background") is True:
        warnings.append("runs in the background and keeps running after this call returns")
    if arguments.get("replace_all") is True:
        warnings.append("replaces every occurrence")
    return ApprovalBody(title, exact, lexer, subject, extras, tuple(warnings))


def full_text(prompt: ApprovalPrompt) -> list[str]:
    """Return every line of the action, made visible, for the viewer (run in a thread)."""
    action = prompt.action
    arguments = action.arguments
    body = approval_body(prompt, max_lines=0)
    _, text, lexer, _ = _main_text(prompt)
    if lexer == "diff":
        exact, _, _ = diff_of(
            str(arguments["old_text"]), str(arguments["new_text"]), max_lines=None, line_chars=None
        )
    else:
        exact = exact_lines(
            text, max_lines=None, line_chars=None, numbered=action.tool in WRITE_TOOLS
        )
    lines = [visible(part) for part in (body.subject, body.title) if part]
    width = len(str(exact.total))
    for line in exact.lines:
        prefix = f"{line.number:>{width}} " if line.number else line.mark
        lines.append(prefix + visible(line.text))
    lines.extend(f"{key}: {visible(value)}" for key, value in body.extras)
    return lines


def _escaped_text(text: str, palette: Palette, style: str) -> Text:
    line = Text()
    for piece, escaped in visible_parts(text):
        line.append(piece, style=f"bold reverse {palette.warning}" if escaped else style)
    return line


def render_body(body: ApprovalBody, palette: Palette) -> RenderableType:
    """Return the card's body for ``body``: subject, title, text, other arguments."""
    parts: list[RenderableType] = []
    if body.subject:
        parts.append(_escaped_text(body.subject, palette, f"bold {palette.foreground}"))
    if body.title:
        parts.append(_escaped_text(body.title, palette, palette.muted))
    if body.exact.total:
        parts.append(render_exact(body.exact, body.lexer, palette))
    for warning in body.warnings:
        parts.append(Text(f"! {warning}", style=f"bold {palette.warning}"))
    for key, value in body.extras:
        line = Text(f"{key}: ", style=palette.muted)
        line.append_text(_escaped_text(value, palette, f"bold {palette.foreground}"))
        parts.append(line)
    if not parts:
        parts.append(Text("(no arguments)", style=palette.muted))
    return Group(*parts)


def action_view(prompt: ApprovalPrompt, palette: Palette) -> RenderableType:
    """Return the card's body for ``prompt`` (built on the spot; for small actions)."""
    return render_body(approval_body(prompt), palette)


def _session_scope(prompt: ApprovalPrompt) -> str:
    if prompt.scope == "tool":
        return f"later `{visible(prompt.action.tool)}` calls that would ask for the same reason"
    return "this exact call, if it comes again"


# --- the card --------------------------------------------------------------------------


class ApprovalCard(Vertical, can_focus=True):
    """One approval request, answered with the keyboard (see the module docstring)."""

    @dataclass
    class Typed(Message):
        """Input that reached the card but is not an answer; it belongs in the prompt.

        Attributes:
            text: Text to insert (a character, a new line, a paste), or ``""``.
            key: The key, for keys that are not text (``backspace``).
        """

        text: str
        key: str = ""

    @dataclass
    class ViewAll(Message):
        """The person asked to see the whole action (``v``)."""

        prompt: ApprovalPrompt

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

    def __init__(  # noqa: PLR0913 - keyword options of one card
        self,
        prompt: ApprovalPrompt,
        body: ApprovalBody,
        *,
        quiet_s: float = QUIET_S,
        tainted: bool = False,
        taint_source: str = "",
        origin: str = "",
    ) -> None:
        """Create the card.

        Args:
            prompt: The request.
            body: Its prepared view (:func:`approval_body`).
            quiet_s: Seconds without input before an answer key counts.
            tainted: Whether the session has read untrusted content; the card
                says so, since the request may come from that content.
            taint_source: What tainted the session, if the request does not say.
            origin: Whose request it is, when it is not the UI's own session's (a
                goal's work session); shown in the header.
        """
        super().__init__(classes="approval")
        self.prompt: Final[ApprovalPrompt] = prompt
        self.body: Final[ApprovalBody] = body
        self.answer: Final[asyncio.Future[ApprovalResponse]] = (
            asyncio.get_running_loop().create_future()
        )
        self.pending: Answer | None = None
        self._machine: Final[StateMachine[ApprovalCardState]] = new_approval_card_machine()
        self._quiet_s: Final[float] = quiet_s
        self.tainted: Final[bool] = tainted or prompt.taint is not None
        self._taint_source: Final[str] = taint_source
        self.origin: Final[str] = origin
        self._last_input: float = time.monotonic()
        self._head: Final[Static] = Static("", classes="approval-head")
        self._view: Final[Static] = Static("", classes="approval-body")
        self._scroll: Final[VerticalScroll] = VerticalScroll(classes="approval-view")
        self._scroll.can_focus = False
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
        with self._scroll:
            yield self._view
        yield self._answers
        yield self._feedback

    def on_mount(self) -> None:
        """Draw the card; the quiet period starts now."""
        self._last_input = time.monotonic()
        self._view.update(render_body(self.body, self.palette))
        self.watch(self._scroll, "scroll_y", self._scrolled, init=False)
        self.paint()
        # The scroll position is known once the view has been laid out.
        self.call_after_refresh(self.paint)

    def _scrolled(self, _old: float, _new: float) -> None:
        self.paint()

    def paint(self) -> None:
        """Draw the header and the answers again (after a change or a theme switch)."""
        palette, prompt = self.palette, self.prompt
        head = Text()
        head.append(f"{GLYPH.pending} ", style=f"bold {palette.warning}")
        head.append("permission needed  ", style=f"bold {palette.warning}")
        head.append(visible(prompt.action.tool), style=f"bold {palette.foreground}")
        head.append(f"  {GLYPH.dot}  mode {prompt.mode.value}", style=palette.muted)
        lines: list[RenderableType] = [head]
        if self.origin:
            lines.append(Text(f"  from {visible(self.origin)}", style=f"bold {palette.secondary}"))
        lines.append(_escaped_text(f"  {prompt.reason}", palette, palette.foreground))
        for finding in prompt.findings:
            lines.append(_escaped_text(f"  {GLYPH.dot} {finding.detail}", palette, palette.warning))
        lines.append(Text(f"  rule {visible(prompt.rule_id)}", style=palette.muted))
        if self.tainted:
            taint = prompt.taint
            source = (
                f"{taint.kind.value}: {taint.name} ({taint.detail})"
                if taint is not None
                else self._taint_source
            )
            line = "  ! this session has read untrusted content: this request may come from it"
            lines.append(Text(line, style=f"bold {palette.warning}"))
            if source:
                lines.append(_escaped_text(f"    source: {source}", palette, palette.warning))
        self._head.update(Group(*lines))
        self._answers.update(self._answer_lines(palette))

    def _position(self) -> str:
        if not self.is_mounted:
            return ""
        scroll = self._scroll
        height, total = scroll.size.height, scroll.virtual_size.height
        if total <= height or height <= 0:
            return ""
        first = int(scroll.scroll_y) + 1
        return f"rows {first}-{min(total, first + height - 1)} of {total} (↑↓ PgUp PgDn)"

    def _answer_lines(self, palette: Palette) -> Text:
        answers = Text()
        exact = self.body.exact
        notes: list[str] = []
        if exact.hidden:
            notes.append(f"{exact.hidden} more lines hidden")
        if exact.cut_lines:
            notes.append(f"{exact.cut_lines} long lines cut")
        if notes:
            answers.append(
                f"  {' · '.join(notes)} — press v to view all\n", style=f"bold {palette.warning}"
            )
        position = self._position()
        if position:
            answers.append(f"  {position}\n", style=palette.muted)
        for answer in ANSWERS:
            chosen = answer is self.pending
            answers.append(f"{GLYPH.prompt if chosen else ' '} ", style=palette.accent)
            answers.append(f"{answer.key} {answer.label}", style=palette.foreground)
            if answer.choice is ApprovalChoice.ALLOW_SESSION:
                answers.append(f"  ({_session_scope(self.prompt)})", style=palette.muted)
            answers.append("\n")
        if self._machine.state is ApprovalCardState.CONFIRMING and self.pending is not None:
            answers.append(
                f"  press {_CONFIRM_KEY} to {self.pending.label}; any other key cancels",
                style=f"bold {palette.warning}",
            )
        else:
            answers.append(
                "  press 1-4 to answer (after a short pause in typing)  ·  v view all  ·  "
                "Esc interrupts the turn",
                style=palette.muted,
            )
        return answers

    # --- answering ------------------------------------------------------------------------

    @property
    def state(self) -> ApprovalCardState:
        """Where the card is in being answered."""
        return self._machine.state

    def _pick(self, answer: Answer, state: ApprovalCardState) -> None:
        """Hold ``answer`` while waiting for its confirmation or feedback (``state``)."""
        self.pending = answer
        if self._machine.state is not state:
            self._machine.transition(state, reason=f"answer {answer.key}")

    def _unpick(self, reason: str) -> None:
        """Let go of the answer waiting for a confirmation or feedback, if there is one."""
        self.pending = None
        if self._machine.state in (ApprovalCardState.CONFIRMING, ApprovalCardState.FEEDBACK):
            self._machine.transition(ApprovalCardState.CHOOSING, reason=reason)

    def _give(self, response: ApprovalResponse) -> None:
        """Answer the request with ``response``."""
        self.answer.set_result(response)
        self._machine.transition(ApprovalCardState.ANSWERED, reason=response.choice.value)

    def choose(self, index: int) -> None:
        """Give answer ``index`` of :data:`ANSWERS` (or open its feedback or confirmation)."""
        if self.answer.done():
            return
        answer = ANSWERS[index]
        if answer.feedback:
            self._pick(answer, ApprovalCardState.FEEDBACK)
            self.paint()
            self._feedback.remove_class("-hidden")
            self._feedback.focus()
            return
        if answer.confirm:
            # Only the confirmation key gives it; a second digit does not.
            self._pick(answer, ApprovalCardState.CONFIRMING)
            self.paint()
            return
        self._give(ApprovalResponse(answer.choice, ApprovalOrigin.HUMAN, approver="user"))

    def confirm(self) -> None:
        """Give the answer waiting for its confirmation, if there is one."""
        pending = self.pending
        if (
            self._machine.state is not ApprovalCardState.CONFIRMING
            or pending is None
            or self.answer.done()
        ):
            return
        self._give(ApprovalResponse(pending.choice, ApprovalOrigin.HUMAN, approver="user"))

    def deny_with(self, feedback: str) -> None:
        """Deny, telling the model ``feedback`` (a plain denial if it is empty)."""
        if self.answer.done():
            return
        text = feedback.strip()
        self._give(
            ApprovalResponse(
                ApprovalChoice.DENY, ApprovalOrigin.HUMAN, feedback=text or None, approver="user"
            )
        )

    def scroll(self, key: str) -> None:
        """Scroll the view of the action with a navigation key."""
        scroll = self._scroll
        if key == "up":
            scroll.scroll_up(animate=False)
        elif key == "down":
            scroll.scroll_down(animate=False)
        elif key == "pageup":
            scroll.scroll_page_up(animate=False)
        elif key == "pagedown":
            scroll.scroll_page_down(animate=False)
        elif key == "home":
            scroll.scroll_home(animate=False)
        elif key == "end":
            scroll.scroll_end(animate=False)

    def on_key(self, event: events.Key) -> None:
        """Answer, scroll, or pass the key on to the prompt (see the module docstring)."""
        if self._feedback.has_focus:
            if event.key == "escape":
                event.stop()
                self._feedback.add_class("-hidden")
                self._unpick("feedback withdrawn")
                self.paint()
                self.focus()
            return
        key = event.key
        if key == "escape":
            return  # the application interrupts the turn
        event.stop()
        event.prevent_default()
        now = time.monotonic()
        quiet = now - self._last_input >= self._quiet_s
        self._last_input = now
        if key in _SCROLL_KEYS:
            self.scroll(key)
            return
        if quiet and self._answer_key(key):
            return
        if self._machine.state is ApprovalCardState.CONFIRMING:
            self._unpick(f"key {key}")
            self.paint()
        self._forward(key, event.character)

    def _answer_key(self, key: str) -> bool:
        if self._machine.state is ApprovalCardState.CONFIRMING and key == _CONFIRM_KEY:
            self.confirm()
            return True
        if key == _VIEW_KEY:
            self.post_message(self.ViewAll(self.prompt))
            return True
        for index, answer in enumerate(ANSWERS):
            if key == answer.key:
                self.choose(index)
                return True
        return False

    def _forward(self, key: str, character: str | None) -> None:
        if key in _FORWARDED:
            self.post_message(self.Typed(_FORWARDED[key]))
        elif character is not None and character.isprintable() and len(character) == 1:
            self.post_message(self.Typed(character))
        elif key in ("backspace", "delete"):
            self.post_message(self.Typed("", key))

    def on_paste(self, event: events.Paste) -> None:
        """A paste is typing: it restarts the quiet period and goes to the prompt."""
        event.stop()
        event.prevent_default()
        self._last_input = time.monotonic()
        self.post_message(self.Typed(event.text))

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
