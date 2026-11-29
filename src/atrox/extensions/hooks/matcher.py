"""Matcher semantics of Claude Code's hooks settings.

* ``""``, ``"*"`` or no matcher: every value matches.
* A matcher made only of letters, digits, ``_``, ``-``, spaces, ``,`` and ``|`` is a
  list of exact names: ``"Edit|Write"``, ``"bash"``. ATROX compares these without
  regard to case, so a Claude Code matcher such as ``"Bash"`` matches ATROX's
  ``bash`` tool.
* Anything else is a regular expression searched anywhere in the value
  (``"mcp__github__.*"``, ``"^read"``), case-sensitive, as in Claude Code.
"""

import re
from typing import Final

__all__ = ["matcher_error", "matches"]

_EXACT: Final[re.Pattern[str]] = re.compile(r"[A-Za-z0-9_\- ,|]*")
_SEPARATORS: Final[re.Pattern[str]] = re.compile(r"[|,]")


def matches(matcher: str, value: str | None) -> bool:
    """Return whether ``matcher`` selects ``value``.

    Args:
        matcher: The group's matcher, as configured.
        value: What the event is matched on (a tool name, a source, a trigger);
            ``None`` matches only a match-all matcher.
    """
    text = matcher.strip()
    if text in {"", "*"}:
        return True
    if value is None:
        return False
    if _EXACT.fullmatch(text):
        names = {name.strip().casefold() for name in _SEPARATORS.split(text)}
        return value.casefold() in names - {""}
    try:
        return re.search(text, value) is not None
    except re.error:
        return False


def matcher_error(matcher: str) -> str | None:
    """Return why ``matcher`` cannot be used, or ``None`` if it can."""
    text = matcher.strip()
    if text in {"", "*"} or _EXACT.fullmatch(text):
        return None
    try:
        re.compile(text)
    except re.error as exc:
        return f"the matcher `{matcher}` is not a valid regular expression: {exc}"
    return None
