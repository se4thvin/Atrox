"""The goal panel: the live status of the goal the terminal UI follows.

Shown above the prompt while a goal runs in the workspace (``atrox.tui.goalwatch``)::

    ◈ goal G-20261129-ab12  working  ·  supervised here  ·  Fix add() in calc.py
      sessions 2 of 20  ·  tokens 12.3k of 2.0M  ·  5h58m left
      verifier: failed (exit 1) at 2026-11-29T10:02:11Z
        | add is wrong
      /goal pause · /goal cancel · /goal wake — the chat is read-only while the goal runs

It draws a :class:`~atrox.tui.goalwatch.GoalView` and holds no logic of its own.
Everything the goal's files say is passed through
:func:`~atrox.tui.exact.visible` first: they are written by the supervisor, but
reasons and verifier output carry text the agent or its tools produced.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar, Final

from rich.console import Group, RenderableType
from rich.text import Text
from textual.widgets import Static

from atrox.goals import GoalState
from atrox.tui.exact import visible
from atrox.tui.goalwatch import GoalView, WatchState, budget_line
from atrox.tui.theme import GLYPH, Palette, palette_named

__all__ = ["GoalPanel", "goal_panel"]

_HOW: Final[Mapping[WatchState, str]] = MappingProxyType(
    {
        WatchState.SUPERVISING: "supervised here",
        WatchState.VIEWING: "watching: another process supervises it",
        WatchState.ENDED: "not supervised",
    }
)


def goal_panel(view: GoalView, palette: Palette) -> RenderableType:
    """Return the panel's content for ``view``."""
    head = Text(no_wrap=True, overflow="ellipsis")
    working = view.state in (GoalState.WORKING, GoalState.VERIFYING)
    mark = GLYPH.running if working else GLYPH.pending
    head.append(f"{mark} goal ", style=f"bold {palette.accent}")
    head.append(view.goal_id, style=f"bold {palette.foreground}")
    head.append(f"  {view.state.value}", style=f"bold {palette.secondary}")
    head.append(f"  {GLYPH.dot}  {_HOW[view.watch]}", style=palette.muted)
    head.append(f"  {GLYPH.dot}  {visible(view.title)}", style=palette.foreground)
    lines: list[RenderableType] = [head]
    lines.append(Text(f"  {budget_line(view)}", style=palette.muted))
    if view.reason:
        lines.append(Text(f"  {visible(view.reason)}", style=palette.muted, overflow="ellipsis"))
    for line in view.waiting:
        lines.append(Text(f"  {visible(line)}", style=palette.muted))
    if view.blocked:
        lines.append(Text(f"  blocked: {visible(view.blocked)}", style=palette.warning))
    if view.tainted:
        lines.append(
            Text("  ! the goal's sessions start tainted (untrusted content)", style=palette.warning)
        )
    if view.verifier is not None:
        failed = view.verifier_tail or view.verifier.startswith(("failed", "could not"))
        style = palette.warning if failed else palette.success
        lines.append(Text(f"  verifier: {visible(view.verifier)}", style=style))
        for line in view.verifier_tail:
            lines.append(Text(f"    | {visible(line)}", style=palette.muted))
    if view.error:
        lines.append(Text(f"  the supervisor failed: {visible(view.error)}", style=palette.error))
    keys = "/goal pause · /goal cancel"
    if view.state in (GoalState.SLEEPING, GoalState.WAITING_ON_JOB):
        keys += " · /goal wake"
    lines.append(
        Text(f"  {keys} — the chat is read-only while the goal runs", style=palette.secondary)
    )
    return Group(*lines)


class GoalPanel(Static):
    """The goal's live status above the prompt (see the module docstring)."""

    DEFAULT_CSS: ClassVar[str] = """
    GoalPanel {
        height: auto;
        max-height: 14;
        margin: 0 0 0 0;
        padding: 0 1;
        border: round $secondary;
        background: $surface;
    }
    """

    def __init__(self, view: GoalView) -> None:
        """Create the panel showing ``view``."""
        super().__init__("", markup=False)
        self.view: GoalView = view

    def show(self, view: GoalView) -> None:
        """Show ``view`` from now on."""
        self.view = view
        self.paint()

    def paint(self) -> None:
        """Draw the panel again (after a change or a theme switch)."""
        if self.is_mounted:
            self.update(goal_panel(self.view, palette_named(self.app.theme)))

    def on_mount(self) -> None:
        """Draw the panel for the first time."""
        self.paint()
