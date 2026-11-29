"""The composer at the bottom: queued messages, the completion menu and the prompt.

The prompt is a multi-line editor (``TextArea``) with these keys:

=================  =====================================================================
Enter              send (while the agent works: steer it with the message)
Tab                while the agent works: queue the message for after the turn;
                   with the completion menu open: take the highlighted entry
Ctrl+J, Alt+Enter  a new line (so does Shift+Enter where the terminal reports it, and
                   a backslash typed at the end of the line before Enter)
Up / Down          walk the input history (on the first / last line), or the menu
Esc                close the menu; otherwise left to the application (interrupt)
=================  =====================================================================

Pasted text is inserted as it is, new lines included: a paste never sends.

The widgets here know nothing about sessions. The prompt posts
:class:`PromptArea.Submitted` with what was typed and how (send or queue), and the
application decides what that means.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, Literal

from rich.text import Text
from textual import events
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.message import Message
from textual.widgets import OptionList, Static, TextArea
from textual.widgets.option_list import Option

from atrox.tui.commands import (
    Completion,
    CompletionContext,
    SlashCommand,
    complete_command,
    find_context,
)
from atrox.tui.history import InputHistory
from atrox.tui.mentions import WorkspaceIndex
from atrox.tui.text import NOTE_PREFIX, one_line
from atrox.tui.theme import GLYPH, palette_named

__all__ = ["CompletionMenu", "Composer", "PromptArea", "QueueStrip"]

_NEWLINE_KEYS: Final[frozenset[str]] = frozenset({"alt+enter", "ctrl+j", "shift+enter"})
_MENU_ROWS: Final[int] = 8


class CompletionMenu(OptionList):
    """The menu of completions above the prompt; hidden while it has nothing to offer."""

    DEFAULT_CSS: ClassVar[str] = """
    CompletionMenu {
        height: auto;
        max-height: 10;
        border: round $panel;
        background: $surface;
        display: none;
    }
    CompletionMenu.-open { display: block; }
    """

    def __init__(self) -> None:
        """Create the (closed) menu."""
        super().__init__(classes="completion")
        self.can_focus = False
        self.entries: list[Completion] = []
        self.context: CompletionContext | None = None

    @property
    def is_open(self) -> bool:
        """Whether the menu is shown."""
        return self.has_class("-open")

    def show(self, context: CompletionContext, entries: Sequence[Completion]) -> None:
        """Offer ``entries`` for ``context``; close the menu if there are none."""
        self.context = context
        self.entries = list(entries[:_MENU_ROWS])
        self.clear_options()
        if not self.entries:
            self.remove_class("-open")
            return
        palette = palette_named(self.app.theme)
        options = []
        for entry in self.entries:
            label = Text(entry.label, style=f"bold {palette.foreground}")
            if entry.detail:
                label.append(f"  {entry.detail}", style=palette.muted)
            options.append(Option(label))
        self.add_options(options)
        self.highlighted = 0
        self.add_class("-open")

    def close(self) -> None:
        """Hide the menu."""
        self.context = None
        self.entries = []
        self.remove_class("-open")

    def move(self, step: int) -> None:
        """Move the highlight by ``step`` entries, wrapping around."""
        if not self.entries:
            return
        current = self.highlighted if self.highlighted is not None else 0
        self.highlighted = (current + step) % len(self.entries)

    def current(self) -> Completion | None:
        """The highlighted entry, if the menu is open."""
        if not self.is_open or not self.entries:
            return None
        index = self.highlighted if self.highlighted is not None else 0
        return self.entries[min(index, len(self.entries) - 1)]


class QueueStrip(Static):
    """The messages waiting for the turn to end, and steering not yet read."""

    DEFAULT_CSS: ClassVar[str] = """
    QueueStrip { height: auto; padding: 0 1; display: none; }
    QueueStrip.-shown { display: block; }
    """

    def __init__(self) -> None:
        """Create the (hidden) strip."""
        super().__init__("", markup=False)
        self.queued: list[str] = []
        self.steering: list[str] = []

    def paint(self) -> None:
        """Draw the strip again; hide it when there is nothing to show."""
        if not self.queued and not self.steering:
            self.remove_class("-shown")
            self.update("")
            return
        palette = palette_named(self.app.theme)
        text = Text()
        for message in self.steering:
            label = "note " if message.startswith(NOTE_PREFIX) else "steer"
            text.append(f"{GLYPH.running} {label}  ", style=palette.accent)
            text.append(one_line(message, 100) + "\n", style=palette.foreground)
        for index, message in enumerate(self.queued, start=1):
            text.append(f"{GLYPH.pending} queued {index}  ", style=palette.secondary)
            text.append(one_line(message, 100) + "\n", style=palette.foreground)
        text.rstrip()
        self.update(text)
        self.add_class("-shown")


class PromptArea(TextArea):
    """The multi-line prompt; see the module docstring for its keys."""

    @dataclass
    class Submitted(Message):
        """The user sent (or queued) what is in the prompt.

        Attributes:
            text: What was typed.
            how: ``"send"`` (Enter) or ``"queue"`` (Tab).
        """

        text: str
        how: Literal["send", "queue"]

    DEFAULT_CSS: ClassVar[str] = """
    PromptArea {
        height: auto;
        min-height: 3;
        max-height: 12;
        border: round $panel;
        background: $surface;
        padding: 0 1;
    }
    PromptArea:focus { border: round $accent; }
    """

    def __init__(self, *, menu: CompletionMenu, history: InputHistory) -> None:
        """Create the prompt.

        Args:
            menu: The completion menu it fills.
            history: The input history Up and Down walk through.
        """
        super().__init__(
            "",
            soft_wrap=True,
            tab_behavior="focus",
            show_line_numbers=False,
            highlight_cursor_line=False,
            placeholder="Ask ATROX…  (/ for commands, @ for files)",
        )
        self.menu: Final[CompletionMenu] = menu
        self.input_history: Final[InputHistory] = history
        self.index: WorkspaceIndex | None = None
        # The plugins' slash commands, offered after the built-in ones.
        self.plugin_commands: tuple[SlashCommand, ...] = ()

    # --- keys -------------------------------------------------------------------------

    async def _on_key(self, event: events.Key) -> None:
        """Handle the prompt's own keys; everything else is typing."""
        if self._handle_key(event.key):
            event.stop()
            event.prevent_default()
            return
        await super()._on_key(event)

    def press(self, key: str, character: str | None) -> None:
        """Handle ``key`` as if it had been typed here (keys a card passed on)."""
        if key == "paste":
            self.insert(character or "")
            return
        if self._handle_key(key):
            return
        moves = {
            "left": self.action_cursor_left,
            "right": self.action_cursor_right,
            "up": self.action_cursor_up,
            "down": self.action_cursor_down,
            "home": self.action_cursor_line_start,
            "end": self.action_cursor_line_end,
            "backspace": self.action_delete_left,
            "delete": self.action_delete_right,
        }
        move = moves.get(key)
        if move is not None:
            move()
        elif character is not None and character.isprintable() and len(character) == 1:
            self.insert(character)

    def _menu_key(self, key: str) -> bool:
        menu = self.menu
        if key in ("tab", "enter"):
            return self.accept_completion()
        if key in ("up", "down"):
            menu.move(-1 if key == "up" else 1)
            return True
        if key == "escape":
            menu.close()
            return True
        return False

    def _handle_key(self, key: str) -> bool:  # noqa: PLR0911 - one exit per key
        if self.menu.is_open and self._menu_key(key):
            return True
        if key in _NEWLINE_KEYS:
            self.insert("\n")
            return True
        if key == "enter":
            return self._enter()
        if key == "tab":
            if self.text.strip():
                self._submit("queue")
            return True
        if key == "up" and self.cursor_location[0] == 0:
            older = self.input_history.previous(self.text)
            if older is not None:
                self._replace_all(older, at_end=False)
            return True
        if key == "down" and self.cursor_location[0] == self.document.line_count - 1:
            newer = self.input_history.following()
            if newer is not None:
                self._replace_all(newer, at_end=True)
            return True
        return False

    def _enter(self) -> bool:
        row, column = self.cursor_location
        line = self.document.get_line(row)
        if column > 0 and line[:column].endswith("\\") and column == len(line):
            # A backslash at the end of the line: a new line instead of sending.
            self.replace("\n", (row, column - 1), (row, column))
            return True
        if not self.text.strip():
            self.post_message(self.Submitted("", "send"))
            return True
        self._submit("send")
        return True

    def _submit(self, how: Literal["send", "queue"]) -> None:
        text = self.text.strip("\n")
        self.input_history.add(text)
        self.clear()
        self.menu.close()
        self.post_message(self.Submitted(text, how))

    def _replace_all(self, text: str, *, at_end: bool) -> None:
        self.load_text(text)
        if at_end:
            self.move_cursor(self.document.end)
        else:
            self.move_cursor((0, len(self.document.get_line(0))))

    # --- completion -------------------------------------------------------------------

    def refresh_completions(self) -> None:
        """Offer completions for what is before the cursor (or close the menu)."""
        row, column = self.cursor_location
        before = self.document.get_line(row)[:column]
        context = find_context(before, first_line=row == 0)
        if context is None:
            self.menu.close()
            return
        if context.kind == "mention":
            entries = self.index.complete(context.query) if self.index is not None else []
        else:
            entries = complete_command(context, self.plugin_commands)
        typed = before[context.start :]
        # What is typed already is no completion: Enter then sends it.
        entries = [entry for entry in entries if entry.replacement.rstrip() != typed.rstrip()]
        self.menu.show(context, entries)

    def accept_completion(self) -> bool:
        """Put the highlighted completion in place of what it completes."""
        entry, context = self.menu.current(), self.menu.context
        if entry is None or context is None:
            return False
        row, column = self.cursor_location
        start = context.start
        self.replace(entry.replacement, (row, start), (row, column))
        self.menu.close()
        if entry.replacement.endswith("/"):
            # A directory: offer what is in it at once.
            self.refresh_completions()
        return True

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        """Keep the completion menu in step with the text."""
        self.refresh_completions()


class Composer(Vertical):
    """The bottom of the screen: queued messages, the menu, the prompt and a key hint."""

    DEFAULT_CSS: ClassVar[str] = """
    Composer { height: auto; }
    Composer > .hint { height: 1; padding: 0 2; color: $text-muted; }
    """

    def __init__(self, history: InputHistory) -> None:
        """Create the composer with an input ``history``."""
        super().__init__()
        self.queue_strip: Final[QueueStrip] = QueueStrip()
        self.menu: Final[CompletionMenu] = CompletionMenu()
        self.prompt: Final[PromptArea] = PromptArea(menu=self.menu, history=history)
        self.hint: Final[Static] = Static("", classes="hint", markup=False)

    def compose(self) -> ComposeResult:
        """Yield the parts, top to bottom."""
        yield self.queue_strip
        yield self.menu
        yield self.prompt
        yield self.hint

    def set_hint(self, *, busy: bool, stopping: bool = False) -> None:
        """Show the keys that matter now."""
        if stopping:
            hint = "stopping…  Esc again cancels at once"
        elif busy:
            hint = "Enter steers  ·  Tab queues  ·  Esc interrupts  ·  Ctrl+O opens tool output"
        else:
            hint = "Enter sends  ·  Ctrl+J new line  ·  / commands  ·  @ files  ·  Ctrl+D exits"
        self.hint.update(Text(hint))
