"""The blocks of the conversation view: one widget per thing that happened.

* :class:`Banner`: the session's facts at the top (model, workspace, sandbox, mode);
* :class:`UserBlock`: a message of the user (typed, steered in, or queued);
* :class:`AssistantBlock`: the model's answer, rendered as Markdown while it streams;
* :class:`ReasoningBlock`: the model's reasoning, folded to one line unless opened;
* :class:`ToolCard`: one tool call with its state, duration, diff and capped output;
* :class:`Notice`: one line about the run (a warning, an error, a compaction).

Every block except the Markdown one is a ``Static`` that draws a Rich renderable
built from its own small state (:meth:`Block.build`), so a state change is one
``paint()`` and a theme change repaints everything. Text that came from the model
or a tool is stripped of control characters before it is drawn and is never parsed
as markup.

What a block shows is bounded whatever it was given: a tool card shows a few lines
of output until it is opened and at most :data:`EXPANDED_LINES` then, a reasoning
block at most :data:`REASONING_CHARS` characters. The complete output is in the file
the card names.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Final

from rich.console import Group, RenderableType
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.widgets import Markdown, Static

from atrox.tui.diff import CallView, call_view
from atrox.tui.text import clean, format_duration, format_tokens, summarize_arguments
from atrox.tui.theme import GLYPH, Palette, palette_named

__all__ = [
    "ANSWER_CHARS",
    "EXPANDED_LINES",
    "LIVE_TAIL_LINES",
    "PREVIEW_LINES",
    "REASONING_CHARS",
    "AssistantBlock",
    "Banner",
    "BannerFacts",
    "Block",
    "Notice",
    "NoticeKind",
    "ReasoningBlock",
    "ToolCard",
    "ToolStatus",
    "UserBlock",
]

PREVIEW_LINES: Final[int] = 6
"""Lines of a tool result (or diff) a closed card shows."""

EXPANDED_LINES: Final[int] = 200
"""Lines of a tool result (or diff) an opened card shows at most."""

LIVE_TAIL_LINES: Final[int] = 4
"""Lines of live output a running card shows."""

ANSWER_CHARS: Final[int] = 200_000
"""Characters of an answer a frozen block shows at most (the start of it)."""

REASONING_CHARS: Final[int] = 20_000
"""Characters of reasoning an opened block shows at most (the end of it)."""

_MAX_LINE_CHARS: Final[int] = 2000
_MS_PER_S: Final[int] = 1000


class Block(Static):
    """A conversation block that draws a Rich renderable built from its own state."""

    def __init__(self, *, classes: str | None = None) -> None:
        """Create the block; it draws itself when mounted."""
        super().__init__("", classes=classes, markup=False)

    @property
    def palette(self) -> Palette:
        """The colours of the current theme."""
        return palette_named(self.app.theme)

    def build(self) -> RenderableType:
        """Return what the block shows now."""
        raise NotImplementedError

    def paint(self) -> None:
        """Draw the block again after its state (or the theme) changed."""
        if self.is_mounted:
            self.update(self.build())

    def on_mount(self) -> None:
        """Draw the block for the first time."""
        self.update(self.build())


# --- banner ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BannerFacts:
    """What the banner shows.

    Attributes:
        version: The ATROX version.
        model: The model id.
        profile: The model profile in use, if any.
        workspace: The project directory, as it should be shown.
        sandbox: The backend and what it means, e.g. ``docker`` or
            ``host (no isolation)``.
        mode: The permission mode.
        guardrails: Whether the guardrails are on.
        session_id: Id of the session.
        resumed: Whether the session continues a stored one.
        context_tokens: The context window in tokens.
    """

    version: str
    model: str
    profile: str | None
    workspace: str
    sandbox: str
    mode: str
    guardrails: bool
    session_id: str
    resumed: bool
    context_tokens: int


class Banner(Block):
    """The session's facts, shown once at the top of the conversation."""

    def __init__(self, facts: BannerFacts) -> None:
        """Create the banner for ``facts``."""
        super().__init__(classes="banner")
        self.facts: BannerFacts = facts

    def build(self) -> RenderableType:
        """Return the wordmark and one line per fact."""
        palette, facts = self.palette, self.facts
        head = Text()
        head.append(f"{GLYPH.pending}{GLYPH.done}{GLYPH.pending} ", style=palette.accent)
        head.append("ATROX", style=f"bold {palette.accent}")
        head.append(f"  {facts.version}", style=palette.muted)
        model = clean(facts.model)
        if facts.profile:
            model += f"  {GLYPH.dot}  profile {clean(facts.profile)}"
        model += f"  {GLYPH.dot}  {format_tokens(facts.context_tokens)} context"
        mode = facts.mode + ("" if facts.guardrails else f"  {GLYPH.dot}  GUARDRAILS OFF")
        session = facts.session_id + ("  (resumed)" if facts.resumed else "")
        rows = (
            ("model", model),
            ("workspace", facts.workspace),
            ("sandbox", facts.sandbox),
            ("mode", mode),
            ("session", session),
        )
        lines = [head]
        for label, value in rows:
            line = Text()
            line.append(f"    {label:<10}", style=palette.muted)
            warn = label == "mode" and not facts.guardrails
            line.append(value, style=f"bold {palette.error}" if warn else palette.foreground)
            lines.append(line)
        hint = Text(
            "    /help for commands  ·  @ mentions a file  ·  Enter sends  ·  Esc interrupts",
            style=palette.muted,
        )
        return Group(*lines, hint)


# --- user ------------------------------------------------------------------------------


class UserBlock(Block):
    """A message of the user."""

    def __init__(self, text: str, *, tag: str | None = None) -> None:
        """Create the block.

        Args:
            text: The message.
            tag: How it got there if not typed at an idle prompt: ``"steered"``
                or ``"queued"``.
        """
        super().__init__(classes="user")
        self.text: Final[str] = text
        self.tag: Final[str | None] = tag

    def build(self) -> RenderableType:
        """Return the message, with its tag."""
        palette = self.palette
        text = Text()
        text.append(f"{GLYPH.prompt} ", style=palette.secondary)
        text.append(clean(self.text), style=f"bold {palette.foreground}")
        if self.tag:
            text.append(f"  ({self.tag})", style=palette.muted)
        return text


# --- assistant -------------------------------------------------------------------------


class AssistantBlock(Vertical):
    """The model's answer, rendered as Markdown while it streams.

    Deltas are collected with :meth:`feed` (cheap: a list append) and drawn with
    :meth:`flush`, which the conversation calls at its frame rate, so a fast stream
    costs one Markdown update per frame, not one per token. Textual's Markdown
    widget parses only from the last block on, and an unfinished construct (an open
    code fence, half a table) is drawn as far as it goes and corrected by the next
    update.

    Once the answer is final, :meth:`freeze` swaps the Markdown widget (one child
    widget per paragraph, list item and code block) for a single ``Static`` drawing
    the same Markdown, so a long session does not keep thousands of widgets that
    every layout pass has to visit. A frozen answer shows at most
    :data:`ANSWER_CHARS` characters.
    """

    def __init__(self, frozen_text: str | None = None) -> None:
        """Create an empty answer, or a frozen one showing ``frozen_text``."""
        super().__init__(classes="assistant")
        self._pending: list[str] = []
        self._shown = clean(frozen_text).strip() if frozen_text is not None else ""
        # Links in model output are shown, not opened: a click must not start a
        # browser on an address the model chose.
        self._markdown: Markdown | None = (
            Markdown("", open_links=False) if frozen_text is None else None
        )

    @property
    def frozen(self) -> bool:
        """Whether the answer is final and drawn as one widget."""
        return self._markdown is None

    def compose(self) -> ComposeResult:
        """Yield the Markdown widget, or the frozen drawing."""
        if self._markdown is not None:
            yield self._markdown
        else:
            yield Static(self._frozen_view(), classes="answer")

    def _frozen_view(self) -> RenderableType:
        text = self._shown
        if len(text) <= ANSWER_CHARS:
            return RichMarkdown(text, hyperlinks=False)
        more = len(text) - ANSWER_CHARS
        return Group(
            RichMarkdown(text[:ANSWER_CHARS], hyperlinks=False),
            Text(f"… {more} more characters not shown (the session file has them)"),
        )

    async def freeze(self) -> None:
        """Draw the final answer as one widget instead of a tree of Markdown widgets."""
        markdown = self._markdown
        if markdown is None or not self.is_mounted:
            return
        await self.flush()
        self._markdown = None
        await self.mount(Static(self._frozen_view(), classes="answer"))
        await markdown.remove()

    @property
    def text(self) -> str:
        """Everything fed so far, drawn or not."""
        return self._shown + "".join(self._pending)

    @property
    def dirty(self) -> bool:
        """Whether text is waiting to be drawn."""
        return bool(self._pending)

    def feed(self, text: str) -> None:
        """Add streamed text; it is drawn at the next :meth:`flush`."""
        text = clean(text)
        if not self._shown and not self._pending:
            # Models open with blank lines; do not start a block with them.
            text = text.lstrip()
        if text:
            self._pending.append(text)

    async def flush(self) -> None:
        """Draw what was fed since the last flush."""
        if not self._pending:
            return
        chunk = "".join(self._pending)
        self._pending.clear()
        self._shown += chunk
        if self._markdown is not None and self.is_mounted:
            await self._markdown.append(chunk)

    async def replace(self, text: str) -> None:
        """Show ``text`` instead of what was streamed (the final response differs)."""
        self._pending.clear()
        self._shown = clean(text).strip()
        if self._markdown is not None and self.is_mounted:
            await self._markdown.update(self._shown)


# --- reasoning -------------------------------------------------------------------------


class ReasoningBlock(Block):
    """The model's reasoning: one line, or the text when opened (click to toggle)."""

    def __init__(self, *, expanded: bool = False) -> None:
        """Create an empty reasoning block."""
        super().__init__(classes="reasoning")
        self._parts: list[str] = []
        self._chars = 0
        self.expanded: bool = expanded
        self.finished_ms: int | None = None
        self.dirty: bool = False

    @property
    def text(self) -> str:
        """The reasoning so far."""
        return "".join(self._parts)

    def feed(self, text: str) -> None:
        """Add streamed reasoning; drawn at the next frame."""
        text = clean(text)
        if not text:
            return
        self._parts.append(text)
        self._chars += len(text)
        self.dirty = True

    def replace(self, text: str) -> None:
        """Take ``text`` as the whole reasoning (the final response has more)."""
        self._parts = [clean(text)]
        self._chars = len(self._parts[0])
        self.dirty = True

    def finish(self, duration_ms: int | None) -> None:
        """Mark the reasoning as complete."""
        self.finished_ms = duration_ms if duration_ms is not None else 0
        self.dirty = True

    def toggle(self, expanded: bool | None = None) -> None:
        """Open or close the block."""
        self.expanded = (not self.expanded) if expanded is None else expanded
        self.paint()

    def on_click(self, event: events.Click) -> None:
        """Toggle on a click."""
        event.stop()
        self.toggle()

    def paint(self) -> None:
        """Draw the block and forget that it was dirty."""
        self.dirty = False
        super().paint()

    def build(self) -> RenderableType:
        """Return the fold line and, if opened, the text."""
        palette = self.palette
        head = Text()
        head.append(f"{GLYPH.expanded if self.expanded else GLYPH.collapsed} ", style=palette.muted)
        if self.finished_ms is None:
            head.append("thinking…", style=f"italic {palette.muted}")
        else:
            label = "thought"
            if self.finished_ms:
                label += f" for {format_duration(self.finished_ms)}"
            head.append(label, style=f"italic {palette.muted}")
        head.append(f"  {format_tokens(self._chars)} chars", style=palette.muted)
        if not self.expanded:
            return head
        text = self.text.strip()
        if len(text) > REASONING_CHARS:
            text = "… " + text[-REASONING_CHARS:]
        return Group(head, Text(text, style=f"italic {palette.muted}"))


# --- tool card -------------------------------------------------------------------------


class ToolStatus(Enum):
    """Where a tool call is, as the card shows it."""

    REQUESTED = "requested"
    AWAITING_APPROVAL = "awaiting approval"
    RUNNING = "running"
    OK = "ok"
    ERROR = "error"
    DENIED = "denied"


class ToolCard(Block):
    """One tool call: name, what it is called with, state, duration, capped output.

    A closed card shows the first :data:`PREVIEW_LINES` lines of the result (the last
    ones of a failed call, where the error is); a click, or Ctrl+O for all cards,
    opens it up to :data:`EXPANDED_LINES`. For ``edit`` and ``write`` the card shows
    the diff or the new content, highlighted.
    """

    def __init__(
        self,
        name: str,
        arguments: Mapping[str, Any] | None,
        *,
        routed_name: str | None = None,
        expanded: bool = False,
    ) -> None:
        """Create the card of a requested call."""
        super().__init__(classes="tool -requested")
        self.tool_name: Final[str] = clean(routed_name or name)
        self.arguments: Final[Mapping[str, Any] | None] = arguments
        self.status: ToolStatus = ToolStatus.REQUESTED
        self.expanded: bool = expanded
        self.output: str = ""
        self.note: str = ""
        self.duration_ms: int | None = None
        self.exit_code: int | None = None
        self.capped: bool = False
        self.raw_output_path: str | None = None
        self.elapsed_s: int = 0
        self.dirty: bool = False
        self._tail: deque[str] = deque(maxlen=LIVE_TAIL_LINES)
        self._views: dict[tuple[str, int], CallView | None] = {}
        self._partial = ""

    # --- state changes ------------------------------------------------------------------

    def set_status(self, status: ToolStatus, note: str = "") -> None:
        """Move the card to ``status`` and draw it."""
        self.remove_class(f"-{self.status.name.lower()}")
        self.status = status
        self.note = clean(note)
        self.add_class(f"-{status.name.lower()}")
        self.paint()

    def feed(self, text: str) -> None:
        """Add live output of the running call; drawn at the next frame."""
        lines = (self._partial + clean(text)).split("\n")
        self._partial = lines.pop()[-_MAX_LINE_CHARS:]
        for line in lines:
            self._tail.append(line[:_MAX_LINE_CHARS])
        self.dirty = True

    def tick(self, elapsed_s: int) -> None:
        """Show how long the running call has been going."""
        if self.status is ToolStatus.RUNNING and elapsed_s != self.elapsed_s:
            self.elapsed_s = elapsed_s
            self.dirty = True

    def complete(  # noqa: PLR0913 - the fields of `tool.completed`
        self,
        *,
        is_error: bool,
        content: str,
        duration_ms: int,
        exit_code: int | None,
        capped: bool,
        raw_output_path: str | None,
    ) -> None:
        """Take the result of the call and draw it."""
        self.output = clean(content)
        self.duration_ms = duration_ms
        self.exit_code = exit_code
        self.capped = capped
        self.raw_output_path = raw_output_path
        self._tail.clear()
        self._partial = ""
        if self.status is ToolStatus.DENIED:
            # The result of a denied call is the denial; the card keeps saying so.
            self.paint()
            return
        self.set_status(ToolStatus.ERROR if is_error else ToolStatus.OK)

    def toggle(self, expanded: bool | None = None) -> None:
        """Open or close the card."""
        self.expanded = (not self.expanded) if expanded is None else expanded
        self.paint()

    def on_click(self, event: events.Click) -> None:
        """Toggle on a click."""
        event.stop()
        self.toggle()

    def paint(self) -> None:
        """Draw the card and forget that it was dirty."""
        self.dirty = False
        super().paint()

    # --- drawing ------------------------------------------------------------------------

    def build(self) -> RenderableType:
        """Return the header and, as far as there is any, the diff, output and footer."""
        palette = self.palette
        parts: list[RenderableType] = [self._header(palette)]
        limit = EXPANDED_LINES if self.expanded else PREVIEW_LINES
        hidden = 0
        view = self._view(palette, limit)
        if view is not None and self.status is not ToolStatus.DENIED:
            parts.append(Text(f"  {view.title}", style=palette.muted))
            parts.append(view.body)
            hidden += view.hidden
        if self.status is ToolStatus.RUNNING:
            tail = [*self._tail, self._partial] if self._partial else list(self._tail)
            if tail:
                parts.append(Text("\n".join(f"  {line}" for line in tail), style=palette.muted))
        elif self.output.strip() and (view is None or self.status is ToolStatus.ERROR):
            shown, more = self._output_lines(limit)
            hidden += more
            parts.append(Text("\n".join(f"  {line}" for line in shown), style=palette.muted))
        footer = self._footer(hidden)
        if footer:
            parts.append(Text(f"  {footer}", style=f"italic {palette.muted}"))
        return Group(*parts) if len(parts) > 1 else parts[0]

    def _view(self, palette: Palette, limit: int) -> "CallView | None":
        key = (palette.name, limit)
        if key not in self._views:
            self._views[key] = call_view(self.tool_name, self.arguments, palette, max_lines=limit)
        return self._views[key]

    def _header(self, palette: Palette) -> Text:
        glyph, colour = {
            ToolStatus.REQUESTED: (GLYPH.pending, palette.muted),
            ToolStatus.AWAITING_APPROVAL: (GLYPH.pending, palette.warning),
            ToolStatus.RUNNING: (GLYPH.running, palette.accent),
            ToolStatus.OK: (GLYPH.done, palette.success),
            ToolStatus.ERROR: (GLYPH.done, palette.error),
            ToolStatus.DENIED: (GLYPH.denied, palette.error),
        }[self.status]
        head = Text()
        head.append(f"{glyph} ", style=colour)
        head.append(self.tool_name, style=f"bold {palette.foreground}")
        summary = summarize_arguments(self.arguments, 160)
        if summary:
            head.append(f"  {summary}", style=palette.foreground)
        head.append(f"  {self._facts()}", style=colour)
        return head

    def _facts(self) -> str:
        status = self.status
        if status is ToolStatus.RUNNING:
            return f"running {self.elapsed_s}s" if self.elapsed_s else "running"
        if status is ToolStatus.DENIED:
            return f"denied: {self.note}" if self.note else "denied"
        if status in (ToolStatus.OK, ToolStatus.ERROR):
            facts = ["ok" if status is ToolStatus.OK else "failed"]
            if self.duration_ms is not None:
                facts.append(format_duration(self.duration_ms))
            if self.exit_code is not None:
                facts.append(f"exit {self.exit_code}")
            return f" {GLYPH.dot} ".join(facts)
        return str(status.value)

    def _output_lines(self, limit: int) -> tuple[list[str], int]:
        lines = [line[:_MAX_LINE_CHARS] for line in self.output.rstrip("\n").split("\n")]
        if len(lines) <= limit:
            return lines, 0
        # The error of a failed call is at the end of its output.
        shown = lines[-limit:] if self.status is ToolStatus.ERROR else lines[:limit]
        return shown, len(lines) - limit

    def _footer(self, hidden: int) -> str:
        notes: list[str] = []
        if hidden > 0:
            action = "more" if self.expanded else "more (click or Ctrl+O to open)"
            notes.append(f"… {hidden} line{'' if hidden == 1 else 's'} {action}")
        if self.raw_output_path and (hidden > 0 or self.capped):
            notes.append(f"full output: {clean(self.raw_output_path)}")
        return f"  {GLYPH.dot}  ".join(notes)


# --- notices ---------------------------------------------------------------------------


class NoticeKind(Enum):
    """What a notice is about; decides its mark and colour."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    DONE = "done"


class Notice(Block):
    """One line (or a few) about the run: a warning, an error, a compaction, a turn's end."""

    def __init__(self, text: str | Text, kind: NoticeKind = NoticeKind.INFO) -> None:
        """Create the notice.

        Args:
            text: What to say. A plain string is cleaned of control characters; a
                ``Text`` is drawn as it is (for the UI's own formatted output).
            kind: What it is about.
        """
        super().__init__(classes=f"notice -{kind.value}")
        self.text: str | Text = text
        self.kind: NoticeKind = kind

    def set(self, text: str | Text, kind: NoticeKind | None = None) -> None:
        """Replace the notice's text (and kind) and draw it."""
        self.text = text
        if kind is not None and kind is not self.kind:
            self.remove_class(f"-{self.kind.value}")
            self.kind = kind
            self.add_class(f"-{kind.value}")
        self.paint()

    def build(self) -> RenderableType:
        """Return the mark and the text."""
        palette = self.palette
        colour = {
            NoticeKind.INFO: palette.muted,
            NoticeKind.WARNING: palette.warning,
            NoticeKind.ERROR: palette.error,
            NoticeKind.DONE: palette.success,
        }[self.kind]
        mark = {
            NoticeKind.INFO: GLYPH.dot,
            NoticeKind.WARNING: "!",
            NoticeKind.ERROR: "✗",
            NoticeKind.DONE: GLYPH.done,
        }[self.kind]
        line = Text()
        line.append(f"{mark} ", style=f"bold {colour}")
        if isinstance(self.text, Text):
            line.append_text(self.text)
        else:
            body = palette.muted if self.kind in (NoticeKind.INFO, NoticeKind.DONE) else colour
            line.append(clean(self.text), style=body)
        return line


def duration_between_ms(started_s: float, ended_s: float) -> int:
    """Return the whole milliseconds between two monotonic readings."""
    return max(0, round((ended_s - started_s) * _MS_PER_S))
