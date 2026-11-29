"""Fencing third-party text before a model reads it (plugin commands, plugin agents).

A plugin's command template or agent prompt is written by whoever made the plugin.
When it reaches a model it must read as *quoted* text, not as the user's or the
harness's own words. :func:`fence_untrusted` wraps it between two marker lines and
makes sure nothing inside can pass for the closing marker:

* every line of the text is prefixed with ``| ``, so no line inside the block can
  equal a marker line, whatever it says;
* line endings are normalised (CRLF and a lone CR become LF) and
  invisible format characters (zero-width spaces, bidirectional overrides) and
  other control characters except the tab are dropped;
* a line that, after NFKC normalisation, case folding and mapping dash and
  angle-bracket lookalikes, reads like a begin or end marker of a fence is
  replaced by a note, so a lookalike (``----- end plugin ...``, an en dash, a
  no-break space, full-width letters) does not even look like one;
* the text is cut to ``max_chars``, with a note.

The fence makes the provenance plain to the model; it is not a security boundary
by itself. What the text may cause is bounded by the gates (approval, read-only
helpers) and the session's taint.
"""

import re
import unicodedata
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

__all__ = ["FENCE_BEGIN", "FENCE_END", "FENCE_LINE_PREFIX", "fence_untrusted", "marker_like"]

FENCE_BEGIN: Final[str] = "<<< BEGIN PLUGIN-PROVIDED CONTENT"
"""Opens a fence; the rest of the line names what the content is."""
FENCE_END: Final[str] = "<<< END PLUGIN-PROVIDED CONTENT >>>"
"""Closes a fence."""
FENCE_LINE_PREFIX: Final[str] = "| "
"""Put in front of every line inside a fence."""

_DEFAULT_MAX_CHARS: Final[int] = 12_000
_MARKER_NOTE: Final[str] = "[a line that looked like a fence marker was removed by the harness]"
_CUT_NOTE: Final[str] = "[the plugin-provided text was cut here by the harness]"
_DASHES: Final[str] = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212\ufe58\ufe63\uff0d_=~*#"
_OPENERS: Final[str] = "\u2039\u00ab\u300a\u3008\uff1c"
_CLOSERS: Final[str] = "\u203a\u00bb\u300b\u3009\uff1e"
_LOOKALIKES: Final[Mapping[int, str]] = MappingProxyType(
    {
        **{ord(char): "-" for char in _DASHES},
        **{ord(char): "<" for char in _OPENERS},
        **{ord(char): ">" for char in _CLOSERS},
    }
)
# A begin or end line of any fence: ATROX's own, the older agent markers, or an
# invented one ("---- end plugin instructions", "<<end of plugin content>>").
_MARKER: Final[re.Pattern[str]] = re.compile(
    r"^[\s|>\-<\[\]()]*[-<>]{2,}\s*(?:begin|end|start|stop)\b.*"
    r"\b(?:plugin|instructions?|content|template)\b"
    r"|^[\s|>\-<]*(?:begin|end)\s+(?:of\s+)?(?:the\s+)?plugin\b",
)


def _clean_line(line: str) -> str:
    """Drop control and invisible format characters (the tab stays)."""
    return "".join(
        char for char in line if char == "\t" or unicodedata.category(char) not in ("Cc", "Cf")
    )


def marker_like(line: str) -> bool:
    """Whether ``line`` reads like a begin or end marker of a fence, lookalikes included."""
    folded = unicodedata.normalize("NFKC", line).translate(_LOOKALIKES).casefold()
    folded = " ".join(folded.split())
    return _MARKER.search(folded) is not None


def fence_untrusted(text: str, *, title: str, max_chars: int = _DEFAULT_MAX_CHARS) -> str:
    """Return ``text`` fenced as third-party content called ``title``.

    Args:
        text: The third-party text.
        title: What it is, e.g. ``from the plugin command /kit:review``; it is
            cleaned the same way and must fit on the marker line.
        max_chars: Longest text kept.
    """
    body = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    cut = len(body) > max_chars
    if cut:
        body = body[:max_chars]
    lines = [_clean_line(line) for line in body.split("\n")]
    lines = [_MARKER_NOTE if marker_like(line) else line for line in lines]
    if cut:
        lines.append(_CUT_NOTE)
    quoted = "\n".join(f"{FENCE_LINE_PREFIX}{line}".rstrip() for line in lines)
    heading = " ".join(_clean_line(title).split())
    return f"{FENCE_BEGIN} {heading} >>>\n{quoted}\n{FENCE_END}"
