"""Names of MCP tools and prompts as the model and the user see them.

An MCP tool ``search`` of server ``github`` is advertised as
``mcp__github__search`` (the convention Claude Code established, so prompts and
permission rules written for it carry over). Function-calling APIs accept only
``[A-Za-z0-9_-]`` and at most 64 characters, and nothing stops two servers from
producing the same name, so:

* every other character becomes ``_`` (an empty part becomes ``_``);
* a name longer than 64 characters is cut and ends in ``_`` plus eight hex digits
  of the SHA-256 of the original ``server``/``tool`` pair;
* names that still collide (``a`` + ``b__c`` and ``a__b`` + ``c``, or two names
  that differ only in characters that were replaced) *all* get that suffix.

The result depends only on the set of (server, tool) pairs, never on the order in
which servers connected, so a tool keeps its name across restarts.
"""

import hashlib
import re
from collections.abc import Iterable
from typing import Final

__all__ = [
    "MAX_TOOL_NAME_CHARS",
    "TOOL_NAME_PREFIX",
    "qualified_names",
    "sanitize_name_part",
]

TOOL_NAME_PREFIX: Final[str] = "mcp"
MAX_TOOL_NAME_CHARS: Final[int] = 64
"""Longest function name the Chat Completions API accepts."""

_SEPARATOR: Final[str] = "__"
_DISALLOWED: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9_-]")
_DIGEST_STEPS: Final[tuple[int, ...]] = (8, 16, 32)


def sanitize_name_part(text: str) -> str:
    """Return ``text`` with every character outside ``[A-Za-z0-9_-]`` replaced by ``_``.

    An empty string becomes ``_`` so that the separators of a qualified name never
    touch each other.
    """
    return _DISALLOWED.sub("_", text) or "_"


def qualified_names(pairs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Map each ``(server, name)`` pair to its unique ``mcp__server__name`` form.

    Args:
        pairs: The (server name, tool or prompt name) pairs of one session.
            Duplicates are ignored.

    Returns:
        One entry per distinct pair. The values are unique, match
        ``[A-Za-z0-9_-]{1,64}`` and do not depend on the order of ``pairs``.
    """
    plain = {pair: _plain(pair) for pair in sorted(set(pairs))}
    names = dict(plain)
    # One pass settles every honest case. The further passes cover a name crafted to
    # equal another pair's suffixed form: each pass suffixes the names that still
    # clash, with a longer digest, until all are distinct.
    for digest_chars in _DIGEST_STEPS:
        seen: dict[str, int] = {}
        for name in names.values():
            seen[name] = seen.get(name, 0) + 1
        clashing = [
            pair
            for pair, name in names.items()
            if seen[name] > 1 or len(name) > MAX_TOOL_NAME_CHARS
        ]
        if not clashing:
            break
        for pair in clashing:
            names[pair] = _with_digest(plain[pair], pair, digest_chars)
    return names


def _plain(pair: tuple[str, str]) -> str:
    server, name = pair
    return _SEPARATOR.join((TOOL_NAME_PREFIX, sanitize_name_part(server), sanitize_name_part(name)))


def _with_digest(name: str, pair: tuple[str, str], digest_chars: int) -> str:
    digest = hashlib.sha256("\0".join(pair).encode("utf-8", "surrogatepass")).hexdigest()
    suffix = "_" + digest[:digest_chars]
    return name[: MAX_TOOL_NAME_CHARS - len(suffix)] + suffix
