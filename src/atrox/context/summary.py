"""The handoff summary: what the model is asked for, and what is accepted.

Tier 2 (``docs/DESIGN.md`` section 6) asks the model itself to summarise the
conversation, by *appending* a request to the history as it is. The server's
cached prompt is reused and only the request and the summary are new tokens; a
separate summarisation prompt would be read from the first token.

The summary has eight fixed sections (:data:`SUMMARY_SECTIONS`). If the history
already starts with a summary from an earlier compaction, the model is asked to
**update** it, not to write a new one: facts that survived one compaction are
not paraphrased again and again until they are wrong.

:func:`parse_summary` checks an answer (every section present, something in
them, not longer than the cap) and returns it in one fixed layout, whatever
heading style the model used. A summary that does not pass is a failed
compaction; the history stays as it was.

**A cut-off end is repaired, not rejected.** A local model often writes more than
it was asked for, and the reply stops at the output limit somewhere in the last
sections. The first three sections (:data:`REQUIRED_SECTIONS`: the goal, what is
done, where things stand) are what a handoff cannot do without; the others are
useful but optional. A reply that lost only a *trailing* run of optional sections
is repaired: each missing section is taken over from the summary being updated
when there is one, otherwise marked as not written, and when the reply ended at
the output limit its last section is marked as cut off. A missing required
section, or an optional one missing in the middle (not a cut but an ignored
instruction), still fails.
"""

import re
from dataclasses import dataclass
from typing import Final

from atrox.context.estimate import TokenEstimator
from atrox.core import CompactionError

__all__ = [
    "REQUIRED_SECTIONS",
    "SUMMARY_SECTIONS",
    "Summary",
    "parse_summary",
    "summary_instruction",
]

SUMMARY_SECTIONS: Final[tuple[str, ...]] = (
    "Goal",
    "Done",
    "Current state",
    "Decisions",
    "Errors & dead ends",
    "Next steps",
    "Key references",
    "File findings",
)
"""The headings of a handoff summary, in order.

"File findings" (#109) is last: the harness lists which files were inspected and
their outline, but not what in them matters for the task, and without that a
model reads the files again after every compaction. Being last and optional, it
is carried over from the previous summary when a reply is cut off before it."""

REQUIRED_SECTIONS: Final[int] = 3
"""How many of the first :data:`SUMMARY_SECTIONS` a summary cannot do without.

Goal, Done and Current state. A reply that lost any of the others at its end is
repaired instead of rejected (see the module docstring)."""

_GUIDANCE: Final[tuple[str, ...]] = (
    "What the user wants and what counts as finished, in the user's own words where "
    "possible. Constraints and preferences the user stated.",
    "Steps completed, each with its outcome and how it was checked.",
    "What is in progress right now. The last command and its result. The state of the "
    "environment (running services, working directory, variables that matter).",
    "Choices made and why. Approaches rejected and why, so they are not tried again.",
    "Errors hit, their cause if known, and whether they are fixed. Commands that failed "
    "and must not be repeated unchanged.",
    "Ordered list. The first item is the very next action.",
    "Paths of important files and logs, line numbers, URLs, identifiers.",
    "One line for each file you read that matters for the goal: `path: what the file is "
    "for; what in it matters for the goal (names, values, rules, with line numbers)`. "
    "Keep the line of a file you are done with, and say so. These lines are how you "
    "carry on without reading the files again.",
)
# Other headings a model writes for the same sections.
_ALIASES: Final[tuple[tuple[str, ...], ...]] = (
    ("goal", "goals", "objective"),
    ("done", "progress", "progress (done)", "completed", "done so far"),
    ("current state", "state", "current status"),
    ("decisions", "decisions & rationale", "decisions and rationale", "key decisions"),
    (
        "errors & dead ends",
        "errors and dead ends",
        "errors & dead-ends",
        "errors and dead-ends",
        "errors",
        "dead ends",
    ),
    ("next steps", "pending / next steps", "pending", "next", "next step", "todo"),
    ("key references", "references", "key refs"),
    (
        "file findings",
        "findings",
        "findings per file",
        "per-file findings",
        "file notes",
        "files & findings",
        "files and findings",
    ),
)
_BY_ALIAS: Final[dict[str, int]] = {
    alias: index for index, aliases in enumerate(_ALIASES) for alias in aliases
}
# A heading line: optional `#`s, numbering and bold, then the title, then an
# optional colon and text on the same line. Without any of the markers a line is
# only a heading if the title stands alone ("Errors: 3 found" is body text).
_HEADING: Final[re.Pattern[str]] = re.compile(
    r"^[ \t]{0,3}(?P<marker>(?:#{1,6}[ \t]*)?(?:\d+[.)][ \t]*)?(?:\*\*|__)?)[ \t]*"
    r"(?P<title>[A-Za-z][A-Za-z &/()\-]*?)[ \t]*(?:\*\*|__)?[ \t]*"
    r"(?::(?:\*\*|__)?[ \t]*(?P<rest>.*))?$"
)
_EMPTY_BODY: Final[str] = "(nothing)"
_WORDS_PER_TOKEN: Final[tuple[int, int]] = (3, 5)
# An estimate can be well above the real count; the output limit of the request
# is the real bound, this one only catches a server that ignored it.
_SIZE_TOLERANCE: Final[int] = 2
_MIN_CHARS: Final[int] = 40
_CUT_OFF: Final[str] = "(cut off here by the output limit)"
_NOT_WRITTEN: Final[str] = "(not written: the reply was cut off before this section)"
_CARRIED: Final[str] = (
    "(carried over from the previous summary: the reply was cut off before this section)"
)


@dataclass(frozen=True, slots=True)
class Summary:
    """A handoff summary that passed validation.

    Attributes:
        bodies: The text of each section, in the order of
            :data:`SUMMARY_SECTIONS`.
        repaired: Titles of the sections the reply did not have and that were
            filled in (taken over from the previous summary or marked as not
            written), in order; empty for a complete reply.
        cut_off: Whether the reply ended at the output limit (its last section
            is then marked as cut off).
    """

    bodies: tuple[str, ...]
    repaired: tuple[str, ...] = ()
    cut_off: bool = False

    @property
    def text(self) -> str:
        """The summary in its fixed layout: ``## Title`` and the section text."""
        return "\n\n".join(
            f"## {title}\n{body or _EMPTY_BODY}"
            for title, body in zip(SUMMARY_SECTIONS, self.bodies, strict=True)
        )


def summary_instruction(*, update: bool, max_tokens: int, note_prefix: str = "") -> str:
    """Build the request that is appended to the history to get the summary.

    Args:
        update: Whether the history starts with an earlier summary, which is then
            to be brought up to date instead of written again.
        max_tokens: The size cap; given to the model as a word count.
        note_prefix: Marker the harness puts in front of its own notes to the
            model (the engine's ``[system note] ``).

    Returns:
        The text of the request. The same arguments always give the same text.
    """
    numerator, denominator = _WORDS_PER_TOKEN
    words = max(100, max_tokens * numerator // denominator // 50 * 50)
    if update:
        task = (
            "The first message holds a summary of the earlier work, between <summary> and "
            "</summary>. Update that summary with what has happened since: keep what is "
            "still true, move finished items to Done, add new facts, and remove what no "
            "longer matters. Write the complete updated summary, not only the changes."
        )
    else:
        task = (
            "Write a handoff summary of this conversation, so that you can carry on with "
            "the task from the summary alone."
        )
    sections = "\n".join(
        f"## {title}\n{guidance}"
        for title, guidance in zip(SUMMARY_SECTIONS, _GUIDANCE, strict=True)
    )
    return (
        f"{note_prefix}The context window is almost full, so the older messages are about "
        "to be removed. Stop working on the task for this one reply and do not call any "
        f"tool. {task}\n\n"
        f"Use exactly these {len(SUMMARY_SECTIONS)} headings, in this order, each on its own "
        "line, with the content described under it:\n\n"
        f"{sections}\n\n"
        "Rules:\n"
        "- Be specific: exact file paths, commands, error messages, versions and names. "
        "No narrative, no pleasantries.\n"
        "- Do not copy the lists the harness adds itself (the files changed, the installed "
        "packages, the todo list). File findings is not such a list: it says what is in "
        "the files, which only you know.\n"
        f"- At most about {words} words in total. Write `{_EMPTY_BODY}` under a heading "
        "that has no content.\n"
        "- Reply with the summary only."
    )


def _heading_index(line: str) -> tuple[int, str] | None:
    """Return the section a heading line opens and the text after its colon."""
    heading = _HEADING.match(line)
    if heading is None:
        return None
    index = _BY_ALIAS.get(" ".join(heading.group("title").lower().split()))
    rest = (heading.group("rest") or "").strip()
    if index is None or (rest and not heading.group("marker")):
        return None
    return index, rest


def _clean(lines: list[str]) -> str:
    return "\n".join(lines).strip()


def _sections(text: str) -> dict[int, list[str]]:
    """Return the lines of every section ``text`` has, by section index."""
    found: dict[int, list[str]] = {}
    current: list[str] | None = None
    for line in text.replace("\r\n", "\n").split("\n"):
        opened = _heading_index(line)
        if opened is not None:
            current = found.setdefault(opened[0], [])
            if opened[1]:
                current.append(opened[1])
        elif current is not None:
            current.append(line.rstrip())
    return found


def _missing_error(missing: list[str]) -> CompactionError:
    return CompactionError(
        "the summary is missing the section"
        + ("s " if len(missing) > 1 else " ")
        + ", ".join(missing)
    )


def parse_summary(
    text: str,
    *,
    max_tokens: int,
    estimate_tokens: TokenEstimator,
    previous: str | None = None,
    cut_off: bool = False,
) -> Summary:
    """Validate a summary the model wrote and return it in the fixed layout.

    Headings are recognised in the usual styles (``## Goal``, ``**Goal**``,
    ``Goal:``, ``1. Goal``) and under a few other names (``Progress`` for
    ``Done``). Text before the first heading is dropped. If a section appears
    twice, the texts are joined.

    A reply that lacks only a trailing run of optional sections (those after
    the first :data:`REQUIRED_SECTIONS`) is repaired: a missing section is
    taken over from ``previous`` where that has text for it, otherwise marked
    as not written. With ``cut_off`` the last section the reply has is marked
    as cut off by the output limit.

    Args:
        text: The model's answer.
        max_tokens: The size cap that was asked for.
        estimate_tokens: Estimates the tokens of a text.
        previous: The summary being updated (in the fixed layout), if any.
        cut_off: Whether the reply ended at the output limit.

    Returns:
        The summary; :attr:`Summary.repaired` names what was filled in.

    Raises:
        CompactionError: A required section is missing, an optional one is
            missing in the middle, the sections are all empty, or the summary
            is far over the cap.
    """
    found = _sections(text)
    count = len(SUMMARY_SECTIONS)
    missing = [index for index in range(count) if index not in found]
    if missing and (missing[0] < REQUIRED_SECTIONS or missing != list(range(missing[0], count))):
        raise _missing_error([SUMMARY_SECTIONS[index] for index in missing])
    cleaned = [_clean(found[index]) if index in found else "" for index in range(count)]
    real = [body for body in cleaned if body and body.lower() != _EMPTY_BODY]
    if sum(len(body) for body in real) < _MIN_CHARS:
        raise CompactionError("the summary has no content")
    bodies = ["" if body.lower() == _EMPTY_BODY else body for body in cleaned]
    if cut_off:
        last = max(found)
        bodies[last] = f"{bodies[last]}\n{_CUT_OFF}" if bodies[last] else _CUT_OFF
    earlier = _sections(previous) if previous else {}
    for index in missing:
        carried = _clean(earlier.get(index, []))
        if carried and carried.lower() != _EMPTY_BODY:
            bodies[index] = f"{carried}\n{_CARRIED}"
        else:
            bodies[index] = _NOT_WRITTEN
    summary = Summary(
        tuple(bodies),
        repaired=tuple(SUMMARY_SECTIONS[index] for index in missing),
        cut_off=cut_off,
    )
    size = estimate_tokens(summary.text)
    if size > max_tokens * _SIZE_TOLERANCE:
        raise CompactionError(
            f"the summary is too long: about {size} tokens, the limit is {max_tokens}"
        )
    return summary
