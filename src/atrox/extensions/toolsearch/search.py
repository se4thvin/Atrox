"""Ranking of deferred tools against a query: keywords plus simple fuzzy matching.

Pure and deterministic. A query is split into lower-case words; each word is
looked for in a tool's name (which carries the source name: ``mcp__github__...``),
its parameter names and its description, and scores the best of:

==========================  ====  =========  ===========
match                       name  parameter  description
==========================  ====  =========  ===========
the same word               12    6          4
part of a word (3+ chars)   7     4          2
a similar word (4+ chars)   5     3          -
==========================  ====  =========  ===========

A tool's score is the sum over the query's words, plus a bonus when every word
matched and a large one when the query is the tool's exact name. Tools that match
nothing are left out; equal scores are ordered by tool name. Scores are integers,
so the order never depends on floating-point noise.
"""

import difflib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from atrox.extensions.toolsearch.model import ToolEntry

__all__ = ["Match", "parameter_names", "rank", "words"]

_WORD: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_CAMEL: Final[re.Pattern[str]] = re.compile(r"([a-z0-9])([A-Z])")
_STOP_WORDS: Final[frozenset[str]] = frozenset(
    {"a", "an", "and", "for", "from", "in", "of", "on", "or", "the", "to", "tool", "with"}
)
_SAME: Final[tuple[int, int, int]] = (12, 6, 4)
_PART: Final[tuple[int, int, int]] = (7, 4, 2)
_SIMILAR: Final[tuple[int, int, int]] = (5, 3, 0)
_ALL_WORDS_BONUS: Final[int] = 10
_EXACT_NAME_BONUS: Final[int] = 1000
_PART_MIN_CHARS: Final[int] = 3
_SIMILAR_MIN_CHARS: Final[int] = 4
_SIMILAR_RATIO: Final[float] = 0.8
_PLURAL_MIN_CHARS: Final[int] = 4
_MAX_SCHEMA_DEPTH: Final[int] = 4


@dataclass(frozen=True, slots=True)
class Match:
    """A tool that matched a query.

    Attributes:
        entry: The tool.
        score: How well it matched; higher is better.
    """

    entry: ToolEntry
    score: int


def words(text: str) -> tuple[str, ...]:
    """Split ``text`` into lower-case words, in order, without duplicates.

    ``camelCase`` and ``snake_case`` are split; a plural ``s`` is dropped, so
    ``issues`` and ``issue`` are the same word.
    """
    spaced = _CAMEL.sub(r"\1 \2", text).lower()
    found = [
        word[:-1] if len(word) >= _PLURAL_MIN_CHARS and word.endswith("s") else word
        for word in _WORD.findall(spaced)
    ]
    return tuple(dict.fromkeys(found))


def parameter_names(schema: Mapping[str, Any], depth: int = 0) -> tuple[str, ...]:
    """Return the property names of a JSON Schema, nested objects included."""
    properties = schema.get("properties")
    if not isinstance(properties, Mapping) or depth >= _MAX_SCHEMA_DEPTH:
        return ()
    names: list[str] = []
    for name, sub in properties.items():
        names.append(str(name))
        if isinstance(sub, Mapping):
            names.extend(parameter_names(sub, depth + 1))
            items = sub.get("items")
            if isinstance(items, Mapping):
                names.extend(parameter_names(items, depth + 1))
    return tuple(dict.fromkeys(names))


def _similar(word: str, candidates: Sequence[str]) -> bool:
    if len(word) < _SIMILAR_MIN_CHARS:
        return False
    return any(
        difflib.SequenceMatcher(None, word, candidate).ratio() >= _SIMILAR_RATIO
        for candidate in candidates
        if len(candidate) >= _SIMILAR_MIN_CHARS
    )


def _word_score(word: str, fields: tuple[tuple[str, ...], ...]) -> int:
    """Return the best score of one query word over (name, parameter, description)."""
    best = 0
    for index, field in enumerate(fields):
        if word in field:
            score = _SAME[index]
        elif len(word) >= _PART_MIN_CHARS and any(word in candidate for candidate in field):
            score = _PART[index]
        elif _SIMILAR[index] and _similar(word, field):
            score = _SIMILAR[index]
        else:
            score = 0
        best = max(best, score)
    return best


def rank(entries: Sequence[ToolEntry], query: str) -> list[Match]:
    """Return the tools of ``entries`` that match ``query``, best first.

    Args:
        entries: The tools to search.
        query: Free text: what the model wants to do, a tool or a source name.
    """
    asked = words(query)
    wanted = tuple(word for word in asked if word not in _STOP_WORDS) or asked
    exact = query.strip().lower()
    matches: list[Match] = []
    for entry in entries:
        spec = entry.tool.spec
        fields = (
            words(f"{spec.name} {entry.source}"),
            words(" ".join(parameter_names(spec.parameters))),
            words(spec.description),
        )
        scores = [_word_score(word, fields) for word in wanted]
        score = sum(scores)
        if scores and all(scores):
            score += _ALL_WORDS_BONUS
        if exact == spec.name.lower():
            score += _EXACT_NAME_BONUS
        if score > 0:
            matches.append(Match(entry, score))
    return sorted(matches, key=lambda match: (-match.score, match.entry.name))
