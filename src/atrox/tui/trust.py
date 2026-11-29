"""The trust prompt shown when the UI opens in a workspace the user has not trusted.

Until a project is trusted (``atrox trust``), its sessions start *tainted* (every
outward-facing or host-executed action needs a person each time, memory writes go
to the inbox) and its own settings and skills are not loaded. The card says so,
says what trusting would turn on, and offers the choice:

* ``t`` and then ``y``: trust the project as its ``.atrox/config.toml`` is now (the
  same as ``atrox trust``). Trusting is a deliberate act of two keys, because ``t``
  alone is the letter many messages start with;
* ``n`` or Esc: carry on untrusted (``/trust`` does the same as ``t y`` later).

The card takes focus, but a key counts only after
:data:`~atrox.tui.approval.QUIET_S` seconds without input (restarted on every key,
on focus and on a paste). Anything that is not taken as a card key is typing: the
card hands focus to the prompt and passes the key on (letters, Enter, arrows,
Backspace), so typing "tell me…" ends up in the prompt and never trusts anything.
A ``t`` that was waiting for its ``y`` is passed on too when another key follows.

Where the card is in that exchange is an explicit state machine
(``docs/ARCHITECTURE.md`` section 3)::

    OFFERED --t--> CONFIRMING --y--> DECIDED
       ^  |            |
       |  +--n/Esc-----|-----------> DECIDED
       +---any other key or a paste
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import ClassVar, Final

from rich.text import Text
from textual import events
from textual.message import Message
from textual.widgets import Static

from atrox.core import StateMachine
from atrox.tui.approval import QUIET_S
from atrox.tui.exact import visible
from atrox.tui.theme import GLYPH, palette_named

__all__ = [
    "TRUST_CARD_TRANSITIONS",
    "TrustCard",
    "TrustCardState",
    "TrustFacts",
    "new_trust_card_machine",
]

_TRUST_KEY: Final[str] = "t"
_CONFIRM_KEY: Final[str] = "y"
_DECLINE_KEYS: Final[frozenset[str]] = frozenset({"n", "escape"})


class TrustCardState(Enum):
    """Where the trust card is in its exchange with the person."""

    OFFERED = "offered"
    """The choice is on offer: ``t`` starts trusting, ``n``/Esc declines."""
    CONFIRMING = "confirming"
    """A ``t`` was taken: ``y`` trusts, any other key cancels and is passed on."""
    DECIDED = "decided"
    """The person chose; every further key is typing."""


TRUST_CARD_TRANSITIONS: Final[Mapping[TrustCardState, frozenset[TrustCardState]]] = (
    MappingProxyType(
        {
            TrustCardState.OFFERED: frozenset({TrustCardState.CONFIRMING, TrustCardState.DECIDED}),
            TrustCardState.CONFIRMING: frozenset({TrustCardState.OFFERED, TrustCardState.DECIDED}),
            TrustCardState.DECIDED: frozenset(),
        }
    )
)


def new_trust_card_machine() -> StateMachine[TrustCardState]:
    """Return a trust card machine in ``OFFERED``."""
    return StateMachine(TrustCardState.OFFERED, TRUST_CARD_TRANSITIONS, name="trust_card")


@dataclass(frozen=True, slots=True)
class TrustFacts:
    """What the card says about the workspace.

    Attributes:
        workspace: The workspace, as it should be shown.
        has_config: Whether the project has a ``.atrox/config.toml``.
        skills: Project skills held back until the project is trusted.
        stays_tainted: Whether this session stays tainted after trusting (it is
            a resumed session that already read untrusted content).
    """

    workspace: str
    has_config: bool
    skills: int = 0
    stays_tainted: bool = False


class TrustCard(Static, can_focus=True):
    """Offers to trust the workspace (see the module docstring)."""

    @dataclass
    class Decided(Message):
        """The person chose.

        Attributes:
            trust: Whether to trust the project.
        """

        trust: bool

    @dataclass
    class TypedPast(Message):
        """Typing reached the card: give the prompt the focus and these keys.

        Attributes:
            keys: The keys, in order, as ``(key, character)`` pairs.
        """

        keys: tuple[tuple[str, str | None], ...]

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

    def __init__(self, facts: TrustFacts, *, quiet_s: float = QUIET_S) -> None:
        """Create the card for ``facts``."""
        super().__init__("", markup=False)
        self.facts: Final[TrustFacts] = facts
        self._quiet_s: Final[float] = quiet_s
        self._last_input: float = time.monotonic()
        self._machine: Final[StateMachine[TrustCardState]] = new_trust_card_machine()

    @property
    def state(self) -> TrustCardState:
        """Where the card is in its exchange with the person."""
        return self._machine.state

    @property
    def confirming(self) -> bool:
        """Whether a ``t`` was taken and the card waits for its ``y``."""
        return self._machine.state is TrustCardState.CONFIRMING

    @property
    def decided(self) -> bool:
        """Whether the person has chosen."""
        return self._machine.state is TrustCardState.DECIDED

    def on_mount(self) -> None:
        """Draw the card; the quiet period starts now."""
        self._last_input = time.monotonic()
        self.paint()

    def on_focus(self) -> None:
        """Getting the focus restarts the quiet period."""
        self._last_input = time.monotonic()

    def paint(self) -> None:
        """Draw the card (again after ``t``)."""
        palette, facts = palette_named(self.app.theme), self.facts
        text = Text()
        text.append(f"{GLYPH.pending} ", style=f"bold {palette.warning}")
        text.append("this workspace is not trusted  ", style=f"bold {palette.warning}")
        text.append(visible(facts.workspace), style=f"bold {palette.foreground}")
        text.append(
            "\n  Until you trust it, sessions here start tainted: outward-facing and "
            "host-run actions ask every time and memory writes go to the inbox.",
            style=palette.foreground,
        )
        turns_on = [
            ".atrox/config.toml as it is now" if facts.has_config else "no .atrox/config.toml",
            f"{facts.skills} project skill{'' if facts.skills == 1 else 's'}",
            "new sessions start untainted",
        ]
        text.append(f"\n  Trusting turns on: {', '.join(turns_on)}.", style=palette.foreground)
        if facts.stays_tainted:
            text.append(
                "\n  This session already read untrusted content and stays tainted.",
                style=palette.warning,
            )
        if self.confirming:
            text.append(
                f"\n  trust {visible(facts.workspace)}? press {_CONFIRM_KEY} to trust it, "
                "any other key cancels",
                style=f"bold {palette.warning}",
            )
        else:
            text.append(
                f"\n  press {_TRUST_KEY} then {_CONFIRM_KEY} to trust it (atrox trust)  ·  "
                "n or Esc to carry on untrusted  ·  or just type",
                style=palette.muted,
            )
        self.update(text)

    def on_key(self, event: events.Key) -> None:
        """``t`` then ``y`` trusts, ``n``/Esc declines, after a pause; the rest is typing."""
        event.stop()
        event.prevent_default()
        now = time.monotonic()
        quiet = now - self._last_input >= self._quiet_s
        self._last_input = now
        key, character = event.key, event.character
        if self.decided:
            self._pass_on(((key, character),))
            return
        if self.confirming:
            self._machine.transition(TrustCardState.OFFERED, reason=f"key {key}")
            self.paint()
            if quiet and key == _CONFIRM_KEY:
                self._decide(trust=True)
                return
            # Not confirmed: the t was the start of something typed.
            self._pass_on(((_TRUST_KEY, _TRUST_KEY), (key, character)))
            return
        if quiet and key == _TRUST_KEY:
            self._machine.transition(TrustCardState.CONFIRMING, reason="trust key")
            self.paint()
            return
        if quiet and key in _DECLINE_KEYS:
            self._decide(trust=False)
            return
        if key == "escape":
            return
        self._pass_on(((key, character),))

    def _decide(self, *, trust: bool) -> None:
        self._machine.transition(TrustCardState.DECIDED, reason="trusted" if trust else "declined")
        self.post_message(self.Decided(trust=trust))

    def _pass_on(self, keys: tuple[tuple[str, str | None], ...]) -> None:
        self.post_message(self.TypedPast(keys))

    def on_paste(self, event: events.Paste) -> None:
        """A paste is typing: it goes to the prompt and restarts the quiet period."""
        event.stop()
        event.prevent_default()
        self._last_input = time.monotonic()
        if self.confirming:
            self._machine.transition(TrustCardState.OFFERED, reason="paste")
        self.post_message(self.TypedPast((("paste", event.text),)))
