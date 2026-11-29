"""A full-screen, read-only view of a long text (the whole action of an approval).

Built on Textual's ``Log``, which keeps the lines and renders only the rows on
screen, so a 5 MB file scrolls as well as a short one. Long lines are not wrapped
or cut: the view scrolls sideways. The text is given already made visible
(``atrox.tui.exact.visible``). Esc or ``q`` closes it.
"""

from collections.abc import Sequence
from typing import ClassVar, Final

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.screen import ModalScreen
from textual.widgets import Log, Static

__all__ = ["TextViewer"]


class TextViewer(ModalScreen[None]):
    """Shows ``lines`` in a scrollable log; Esc or ``q`` closes it."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "dismiss_viewer", "close", show=False),
        Binding("q", "dismiss_viewer", "close", show=False),
    ]

    DEFAULT_CSS: ClassVar[str] = """
    TextViewer { background: $background 80%; }
    TextViewer > Static { height: 1; padding: 0 1; background: $panel; }
    TextViewer > Log { height: 1fr; border: round $accent; background: $surface; }
    """

    def __init__(self, title: str, lines: Sequence[str]) -> None:
        """Create the viewer for ``lines`` under ``title``."""
        super().__init__()
        self._title: Final[str] = title
        self.lines: Final[tuple[str, ...]] = tuple(lines)
        self.log_view: Final[Log] = Log(highlight=False, auto_scroll=False)

    def compose(self) -> ComposeResult:
        """Yield the title line and the log."""
        yield Static(
            f"{self._title}  ·  {len(self.lines)} lines  ·  ↑↓ PgUp PgDn Home End  ·  "
            "Esc or q closes",
            markup=False,
        )
        yield self.log_view

    def on_mount(self) -> None:
        """Fill the log and focus it."""
        self.log_view.write_lines(self.lines, scroll_end=False)
        self.log_view.scroll_home(animate=False)
        self.log_view.focus()

    def action_dismiss_viewer(self) -> None:
        """Close the viewer."""
        self.dismiss(None)
