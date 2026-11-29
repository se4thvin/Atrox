"""The one-key trust prompt shown when the UI opens in a workspace the user has not trusted.

Until a project is trusted (``atrox trust``), its sessions start *tainted* (every
outward-facing or host-executed action needs a person each time, memory writes go
to the inbox) and its own settings, skills and hooks are not loaded. The card says
so and offers the choice once:

* ``t``: trust the project as its ``.atrox/config.toml`` is now (the same as
  ``atrox trust``); the UI then reopens the session with the trust applied;
* ``n`` or Esc: carry on untrusted (``/trust`` later does the same as ``t``).

Like an approval card, the card takes focus but counts a key only after
:data:`~atrox.tui.approval.QUIET_S` seconds without input, and sends anything else
that was typed to the prompt, so nobody trusts a project by typing into it.
"""

import time
from dataclasses import dataclass
from typing import ClassVar, Final

from rich.text import Text
from textual import events
from textual.message import Message
from textual.widgets import Static

from atrox.tui.approval import QUIET_S, ApprovalCard
from atrox.tui.exact import visible
from atrox.tui.theme import GLYPH, palette_named

__all__ = ["TrustCard"]

_TRUST_KEY: Final[str] = "t"
_DECLINE_KEYS: Final[frozenset[str]] = frozenset({"n", "escape"})


class TrustCard(Static, can_focus=True):
    """Offers to trust the workspace (see the module docstring)."""

    @dataclass
    class Decided(Message):
        """The person chose.

        Attributes:
            trust: Whether to trust the project.
        """

        trust: bool

    DEFAULT_CSS: ClassVar[str] = """
    TrustCard {
        height: auto;
        margin: 1 0 1 0;
        padding: 0 1;
        border: round $warning;
        background: $surface;
    }
    TrustCard:focus { border: round $accent; }
    """

    def __init__(self, workspace: str, *, quiet_s: float = QUIET_S) -> None:
        """Create the card for ``workspace`` (as it should be shown)."""
        super().__init__("", markup=False)
        self.workspace: Final[str] = workspace
        self._quiet_s: Final[float] = quiet_s
        self._last_input: float = time.monotonic()
        self.decided: bool = False

    def on_mount(self) -> None:
        """Draw the card; the quiet period starts now."""
        self._last_input = time.monotonic()
        palette = palette_named(self.app.theme)
        text = Text()
        text.append(f"{GLYPH.pending} ", style=f"bold {palette.warning}")
        text.append("this workspace is not trusted  ", style=f"bold {palette.warning}")
        text.append(visible(self.workspace), style=f"bold {palette.foreground}")
        text.append(
            "\n  Until you trust it, sessions here start tainted: outward-facing and "
            "host-run actions ask every time, memory writes go to the inbox, and the "
            "project's own settings, skills and hooks are not loaded.",
            style=palette.foreground,
        )
        text.append(
            f"\n  press {_TRUST_KEY} to trust it as its .atrox/config.toml is now (atrox "
            "trust)  ·  n or Esc to carry on untrusted",
            style=palette.muted,
        )
        self.update(text)

    def on_key(self, event: events.Key) -> None:
        """Decide with ``t`` or ``n``/Esc after a pause in typing; pass typing on."""
        event.stop()
        event.prevent_default()
        now = time.monotonic()
        quiet = now - self._last_input >= self._quiet_s
        self._last_input = now
        key = event.key
        if not self.decided and quiet and key in (_TRUST_KEY, *_DECLINE_KEYS):
            self.decided = True
            self.post_message(self.Decided(trust=key == _TRUST_KEY))
            return
        if key == "escape":
            return
        character = event.character
        if character is not None and character.isprintable() and len(character) == 1:
            self.post_message(ApprovalCard.Typed(character))
        elif key == "backspace":
            self.post_message(ApprovalCard.Typed("", key))

    def on_paste(self, event: events.Paste) -> None:
        """A paste is typing: it goes to the prompt and restarts the quiet period."""
        event.stop()
        event.prevent_default()
        self._last_input = time.monotonic()
        self.post_message(ApprovalCard.Typed(event.text))
