"""The status line at the bottom: what the agent is doing and the session's figures.

It draws a :class:`~atrox.tui.model.StatusModel` and holds no logic of its own::

    ◈ thinking 4s     qwen3 · ctx ━━━━┃━ 41% of 30k · 31 tok/s · docker · default  GUARDRAILS OFF

Parts that do not fit are dropped from the right, except the two badges, which are
always drawn (first, if the line is too narrow for everything): ``UNTRUSTED`` while
the session has read untrusted content and ``GUARDRAILS OFF`` while the master
switch is off. Both are bold reversed text, so they stand out without colour too
(``NO_COLOR``); hovering the line shows where the untrusted content came from.

While the UI waits for the model server (``atrox.tui.waiting``) the left side says so
instead of the activity, with the countdown to the next check::

    ! model server unavailable — retrying in 12s · Ctrl+R retry now · Esc stop   UNTRUSTED
"""

from typing import ClassVar, Final

from rich.text import Text
from textual.widgets import Static

from atrox.tui.model import StatusModel
from atrox.tui.text import format_tokens
from atrox.tui.theme import GLYPH, Palette, palette_named

__all__ = ["GAUGE_WIDTH", "SPINNER", "StatusBar", "gauge", "status_line"]

GAUGE_WIDTH: Final[int] = 10
"""Cells of the context gauge."""

SPINNER: Final[tuple[str, ...]] = ("◇", "◈", "◆", "◈")
"""Frames of the activity mark while the agent works."""

_BADGE: Final[str] = " GUARDRAILS OFF "
_TAINT_BADGE: Final[str] = " UNTRUSTED "
_PERCENT: Final[int] = 100
_WARN_FRACTION: Final[float] = 0.9


def gauge(fraction: float, mark: float, width: int = GAUGE_WIDTH) -> tuple[str, str, str]:
    """Return the filled part, the threshold mark and the empty part of a gauge.

    The mark sits at ``mark`` (a fraction of the width); the filled part covers
    ``fraction`` of the cells that are not the mark.
    """
    mark_at = min(width - 1, max(0, round(mark * width)))
    filled = min(width - 1, round(fraction * (width - 1)))
    cells = [GLYPH.gauge_full if index < filled else GLYPH.gauge_empty for index in range(width)]
    cells[mark_at] = GLYPH.gauge_mark
    line = "".join(cells)
    return line[:mark_at], line[mark_at], line[mark_at + 1 :]


def status_line(  # noqa: PLR0913 - the parts of one line
    status: StatusModel,
    palette: Palette,
    *,
    width: int,
    busy: bool,
    frame: int = 0,
    elapsed_s: int = 0,
    queued: int = 0,
    waiting: str = "",
) -> Text:
    """Return the status line for ``status``, cut to ``width`` cells.

    Args:
        status: The figures.
        palette: The theme's colours.
        width: Cells available.
        busy: Whether a turn is running (the activity mark turns).
        frame: The spinner frame.
        elapsed_s: Seconds the current turn has been running.
        queued: Messages waiting for the turn to end.
        waiting: What the wait for the model server shows (``""``: no wait).
    """
    if waiting:
        left = Text(no_wrap=True, overflow="ellipsis")
        left.append("! ", style=f"bold {palette.warning}")
        left.append(waiting, style=f"bold {palette.warning}")
        if queued:
            left.append(f"  {GLYPH.dot} {queued} queued", style=palette.secondary)
    else:
        left = _activity(
            status, palette, busy=busy, frame=frame, elapsed_s=elapsed_s, queued=queued
        )
    badge = Text()
    if status.tainted:
        # Untrusted content was read: outward actions ask every time, memory goes to
        # the inbox. Kept like the guardrails badge; its source is in the detail view.
        badge.append(_TAINT_BADGE, style=f"bold reverse {palette.warning}")
    if not status.guardrails:
        if badge.cell_len:
            badge.append(" ")
        badge.append(_BADGE, style=f"bold reverse {palette.error}")
    budget = width - badge.cell_len - left.cell_len - 3
    right = Text(no_wrap=True, overflow="ellipsis")
    for part in _figures(status, palette):
        extra = part.cell_len + (3 if right.cell_len else 0)
        if right.cell_len + extra > budget:
            break
        if right.cell_len:
            right.append(f" {GLYPH.dot} ", style=palette.muted)
        right.append_text(part)

    line = Text(no_wrap=True, overflow="ellipsis")
    if badge.cell_len and badge.cell_len + left.cell_len + 2 > width:
        # Too narrow for everything: the badge is the one part that must stay.
        line.append_text(badge)
        line.append(" ")
        line.append_text(left)
        line.truncate(width, overflow="ellipsis")
        return line
    line.append_text(left)
    gap = max(1, width - left.cell_len - right.cell_len - badge.cell_len - 1)
    line.append(" " * gap)
    line.append_text(right)
    if badge.cell_len:
        line.append(" ")
        line.append_text(badge)
    line.truncate(width, overflow="ellipsis")
    return line


def _activity(  # noqa: PLR0913 - the parts of the left side
    status: StatusModel, palette: Palette, *, busy: bool, frame: int, elapsed_s: int, queued: int
) -> Text:
    left = Text(no_wrap=True, overflow="ellipsis")
    mark = SPINNER[frame % len(SPINNER)] if busy else GLYPH.done
    left.append(f"{mark} ", style=palette.accent if busy else palette.muted)
    activity = status.activity if busy else "ready"
    left.append(activity, style=f"bold {palette.foreground}" if busy else palette.muted)
    if busy and elapsed_s:
        left.append(f" {elapsed_s}s", style=palette.muted)
    if queued:
        left.append(f"  {GLYPH.dot} {queued} queued", style=palette.secondary)
    return left


def _figures(status: StatusModel, palette: Palette) -> list[Text]:
    parts: list[Text] = [Text(status.model, style=palette.foreground)]
    if status.window_tokens > 0 and status.history_budget_tokens > 0:
        fraction, mark = status.context_fraction, status.compact_mark
        filled, mark_cell, empty = gauge(fraction, mark)
        near = fraction >= mark * _WARN_FRACTION
        context = Text("ctx ", style=palette.muted)
        context.append(filled, style=palette.warning if near else palette.secondary)
        context.append(mark_cell, style=palette.warning)
        context.append(empty, style=palette.muted)
        context.append(
            f" {round(fraction * _PERCENT)}% of {format_tokens(status.window_tokens)}",
            style=palette.warning if near else palette.muted,
        )
        parts.append(context)
    if status.cached_rate is not None:
        parts.append(Text(f"cache {round(status.cached_rate * _PERCENT)}%", style=palette.muted))
    if status.tokens_per_second is not None:
        approx = "~" if status.speed_estimated else ""
        parts.append(Text(f"{approx}{status.tokens_per_second:.0f} tok/s", style=palette.muted))
    sandbox = status.sandbox
    if status.sandbox_state:
        sandbox += f" {status.sandbox_state}"
    parts.append(Text(sandbox, style=palette.error if status.sandbox == "host" else palette.muted))
    parts.append(Text(status.mode, style=palette.secondary))
    return parts


class StatusBar(Static):
    """The one-line status at the bottom of the screen."""

    DEFAULT_CSS: ClassVar[str] = """
    StatusBar { height: 1; padding: 0 1; background: $panel; }
    """

    def __init__(self, status: StatusModel) -> None:
        """Create the line for ``status`` (the same object the app updates)."""
        super().__init__("", markup=False)
        self.status: Final[StatusModel] = status
        self.busy: bool = False
        self.frame: int = 0
        self.elapsed_s: int = 0
        self.queued: int = 0
        self.waiting: str = ""

    def paint(self) -> None:
        """Draw the line again from the model and the activity fields."""
        if not self.is_mounted:
            return
        self.tooltip = self.taint_text() or None
        self.update(
            status_line(
                self.status,
                palette_named(self.app.theme),
                width=max(10, self.size.width),
                busy=self.busy,
                frame=self.frame,
                elapsed_s=self.elapsed_s,
                queued=self.queued,
                waiting=self.waiting,
            )
        )

    def on_mount(self) -> None:
        """Draw the line for the first time."""
        self.paint()

    def taint_text(self) -> str:
        """The detail behind the UNTRUSTED badge (the line's tooltip), or ``""``."""
        status = self.status
        if not status.tainted:
            return ""
        text = f"untrusted content: {status.taint_source}"
        if status.taint_detail:
            text += f" ({status.taint_detail})"
        return text + ". Outward-facing actions ask every time; memory writes go to the inbox."

    def on_resize(self) -> None:
        """Fit the line to the new width."""
        self.paint()
