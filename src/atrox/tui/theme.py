"""The look of the terminal UI: two themes and the palette widgets draw with.

ATROX is named after *Crotalus atrox*, the western diamondback, and the UI takes its
marks from it: diamonds for the prompt and for the state of a tool call, and a
desert palette (bone, sand, ember, sage) instead of the usual blue-on-black.

* ``atrox-dusk`` is the dark theme (the default);
* ``atrox-dune`` is the light theme.

The theme is chosen with ``ATROX_TUI_THEME=dark|light`` or, at run time, with
``/theme``. ``NO_COLOR`` is honoured by Textual itself, which renders the whole
application in monochrome; nothing in the UI depends on colour alone (states have
their own glyphs and words, and the guardrails badge is bold reversed text).
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from textual.theme import Theme

__all__ = [
    "DARK",
    "GLYPH",
    "LIGHT",
    "THEME_VARIABLE",
    "Glyphs",
    "Palette",
    "choose_palette",
    "palette_named",
    "textual_theme",
]

THEME_VARIABLE: Final[str] = "ATROX_TUI_THEME"
"""Environment variable that picks the theme: ``dark`` or ``light``."""


@dataclass(frozen=True, slots=True)
class Glyphs:
    """The marks the UI draws with. All are in the Windows Terminal default fonts."""

    prompt: str = "◆"
    pending: str = "◇"
    running: str = "◈"
    done: str = "◆"
    denied: str = "⊘"
    bar: str = "▎"
    gauge_full: str = "━"
    gauge_empty: str = "─"
    gauge_mark: str = "┃"
    collapsed: str = "▸"
    expanded: str = "▾"
    dot: str = "·"


GLYPH: Final[Glyphs] = Glyphs()


@dataclass(frozen=True, slots=True)
class Palette:
    """The colours of one theme, as hex strings Rich and Textual both read.

    Attributes:
        name: The Textual theme name.
        dark: Whether it is a dark theme.
        background: The screen.
        surface: Cards and the prompt.
        panel: Raised parts of a card (the header of an approval).
        foreground: Normal text.
        muted: Secondary text.
        accent: The brand colour: prompts, the running state.
        secondary: Calm highlights: user messages, completions.
        success: A tool call that worked; added lines.
        warning: Warnings, questions.
        error: Failures, denials, removed lines, the guardrails badge.
        syntax: The Rich syntax theme for code and diffs.
    """

    name: str
    dark: bool
    background: str
    surface: str
    panel: str
    foreground: str
    muted: str
    accent: str
    secondary: str
    success: str
    warning: str
    error: str
    syntax: str


DARK: Final[Palette] = Palette(
    name="atrox-dusk",
    dark=True,
    background="#15120f",
    surface="#1e1a16",
    panel="#2a241e",
    foreground="#e9e0d1",
    muted="#978a7a",
    accent="#e8823f",
    secondary="#9dbb96",
    success="#8fbf7f",
    warning="#e7b955",
    error="#ee5d50",
    syntax="ansi_dark",
)

LIGHT: Final[Palette] = Palette(
    name="atrox-dune",
    dark=False,
    background="#f7f2e8",
    surface="#efe7d8",
    panel="#e4d9c5",
    foreground="#2b2520",
    muted="#7b6f61",
    accent="#b24a12",
    secondary="#3f6f4c",
    success="#3b7a3a",
    warning="#996800",
    error="#c2261d",
    syntax="ansi_light",
)

_BY_NAME: Final[Mapping[str, Palette]] = MappingProxyType({DARK.name: DARK, LIGHT.name: LIGHT})
_LIGHT_WORDS: Final[frozenset[str]] = frozenset({"light", "dune", LIGHT.name})


def palette_named(theme_name: str) -> Palette:
    """Return the palette of a Textual theme name; the dark one for a foreign theme."""
    return _BY_NAME.get(theme_name, DARK)


def choose_palette(env: Mapping[str, str]) -> Palette:
    """Return the palette the environment asks for (``ATROX_TUI_THEME``); dark by default."""
    wanted = env.get(THEME_VARIABLE, "").strip().lower()
    return LIGHT if wanted in _LIGHT_WORDS else DARK


def textual_theme(palette: Palette) -> Theme:
    """Return the Textual theme of ``palette``."""
    return Theme(
        name=palette.name,
        primary=palette.accent,
        secondary=palette.secondary,
        accent=palette.accent,
        warning=palette.warning,
        error=palette.error,
        success=palette.success,
        foreground=palette.foreground,
        background=palette.background,
        surface=palette.surface,
        panel=palette.panel,
        dark=palette.dark,
        variables={
            "muted": palette.muted,
            "block-cursor-background": palette.accent,
            "block-cursor-foreground": palette.background,
            "input-selection-background": f"{palette.accent} 35%",
            "scrollbar": palette.panel,
            "scrollbar-hover": palette.muted,
            "scrollbar-active": palette.accent,
            "scrollbar-background": palette.background,
            "scrollbar-corner-color": palette.background,
        },
    )
