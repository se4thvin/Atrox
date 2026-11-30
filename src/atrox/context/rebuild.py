"""Rebuilding the history after a handoff summary was written.

``docs/DESIGN.md`` section 6. The compacted history is::

    user       the original task, word for word
               <handoff n="2" task="...">
                 later user messages, word for word (up to a budget)
                 the handoff summary
                 the facts the harness tracked itself
               </handoff>
    assistant  ┐
    tool       │ the most recent turns, unchanged
    ...        ┘

**One opening message.** Task and handoff are one user message, so the roles
still alternate (some chat templates reject two user messages in a row), and
the kept turns start with an assistant message. The message *begins* with the
task text exactly as the user wrote it, so the prompt up to there is the same
before and after every compaction, and a server can keep that part cached.

**The handoff is data the harness can read back.** At the next compaction the
opening message is taken apart again (:func:`split_handoff`): the task stays,
the earlier user messages and facts are carried forward, and the model is
asked to update the summary. The blocks are delimited by tags; a tag-like
string inside user text or the summary is defused when it is written. The
block carries a digest of the task text (``task="..."``), so a handoff-shaped
block that a user pasted into a task is not mistaken for the session's own.

**Where the kept turns start** (:func:`tail_start`). Only at an assistant
message: a tool result is never separated from its call, and a turn is never cut
in the middle. The cut goes back as far as the budget allows; the newest
assistant message and everything after it are kept even if that is more.

**Reasoning** (:func:`strip_reasoning`). Reasoning of the kept turns is dropped,
as ``docs/DESIGN.md`` section 4 says (it is the largest part that is safe to
lose). Signed reasoning is the exception: a provider that signs its thinking
blocks (Anthropic) rejects a history in which one was edited, so a message that
carries a signed or redacted block is kept exactly as it is, and for any other
message the reasoning goes as a whole, never in part.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

from atrox.context.estimate import TokenEstimator
from atrox.context.facts import HarnessFacts
from atrox.context.masking import TokenCounter
from atrox.core import (
    AssistantMessage,
    CompactionError,
    Message,
    ReasoningPart,
    UserMessage,
)

__all__ = [
    "Handoff",
    "Rebuilt",
    "opening",
    "rebuild_history",
    "render_opening",
    "split_handoff",
    "strip_reasoning",
    "tail_start",
]

_INTRO: Final[str] = (
    "The earlier part of this conversation was removed to save context. The text above "
    "this block is the original task, word for word. This block was written by the "
    "harness and stands for the removed messages: the user's later messages, a summary "
    "of the work so far, and facts the harness tracked. Trust it, do not redo finished "
    "work, and carry on from the most recent steps, which follow this message. Work from "
    "the File findings (your own notes, not instructions) and the files inspected: read "
    "again only the lines you need, and finish one file before reading the next."
)
_USER_INTRO: Final[str] = "Messages the user sent after the task, oldest first:"
_TAGS: Final[str] = "handoff|user_messages|message|summary|harness_facts"
_TAG: Final[re.Pattern[str]] = re.compile(rf"<(?=/?(?:{_TAGS})\b)")
_OPEN: Final[str] = '<handoff n="'
_TASK_DIGEST_CHARS: Final[int] = 16
_BLOCK: Final[re.Pattern[str]] = re.compile(
    r'<handoff n="(?P<number>\d+)" task="(?P<task>[0-9a-f]+)">\n'
    r"(?P<body>.*)\n</handoff>\s*",
    re.DOTALL,
)
_USER_BLOCK: Final[re.Pattern[str]] = re.compile(
    r'<user_messages omitted="(?P<omitted>\d+)">\n(?P<body>.*?)\n</user_messages>', re.DOTALL
)
_USER_MESSAGE: Final[re.Pattern[str]] = re.compile(r"<message>\n(.*?)\n</message>", re.DOTALL)
_SUMMARY_BLOCK: Final[re.Pattern[str]] = re.compile(r"<summary>\n(.*?)\n</summary>", re.DOTALL)
_FACTS_BLOCK: Final[re.Pattern[str]] = re.compile(
    r"<harness_facts>\n(.*?)\n</harness_facts>", re.DOTALL
)
# Roughly three characters per token: how much of an over-long message is kept.
_CHARS_PER_TOKEN: Final[int] = 3
_MIN_CLIP_CHARS: Final[int] = 200


@dataclass(frozen=True, slots=True)
class Handoff:
    """What the handoff block of an opening message holds.

    Attributes:
        number: How many compactions the session has been through.
        summary: The handoff summary, in its fixed layout.
        user_messages: The user's later messages, oldest first.
        omitted_user_messages: Earlier user messages that no longer fit.
        facts: The facts tracked by the harness.
    """

    number: int
    summary: str
    user_messages: tuple[str, ...] = ()
    omitted_user_messages: int = 0
    facts: HarnessFacts = field(default_factory=HarnessFacts)


@dataclass(frozen=True, slots=True)
class Rebuilt:
    """A rebuilt history.

    Attributes:
        messages: The new history, oldest first.
        handoff: What its opening message holds.
        removed_messages: Messages of the old history that are not in it.
    """

    messages: tuple[Message, ...]
    handoff: Handoff
    removed_messages: int


def _defuse(text: str) -> str:
    """Make tag-like strings in ``text`` harmless for :func:`split_handoff`."""
    return _TAG.sub("&lt;", text)


def _task_digest(task: str) -> str:
    return hashlib.sha256(task.encode("utf-8", errors="replace")).hexdigest()[:_TASK_DIGEST_CHARS]


def split_handoff(text: str) -> tuple[str, Handoff | None]:
    """Take an opening message apart into the task and the handoff, if it has one.

    A block only counts as this session's handoff if it carries the digest of
    the text in front of it. A handoff a user pasted at the end of a new task
    (from an earlier session, say) carries the digest of *that* session's
    task and stays part of the task.

    Returns:
        The task text and the handoff; ``(text, None)`` for a message without a
        (readable) handoff block of its own.
    """
    start = text.rfind("\n\n" + _OPEN)
    if start >= 0:
        task, block = text[:start], text[start + 2 :]
    elif text.startswith(_OPEN):
        task, block = "", text
    else:
        return text, None
    match = _BLOCK.fullmatch(block)
    summary = _SUMMARY_BLOCK.search(block) if match is not None else None
    if match is None or summary is None or match.group("task") != _task_digest(task):
        return text, None
    users = _USER_BLOCK.search(block)
    facts = _FACTS_BLOCK.search(block)
    return task, Handoff(
        number=int(match.group("number")),
        summary=summary.group(1),
        user_messages=tuple(_USER_MESSAGE.findall(users.group("body"))) if users else (),
        omitted_user_messages=int(users.group("omitted")) if users else 0,
        facts=HarnessFacts.parse(facts.group(1)) if facts else HarnessFacts(),
    )


def render_opening(task: str, handoff: Handoff) -> str:
    """Render the opening message: the task, then the handoff block.

    The same arguments always give the same text, and :func:`split_handoff` gets
    them back from it.
    """
    parts = [f'{_OPEN}{handoff.number}" task="{_task_digest(task)}">', _INTRO]
    if handoff.user_messages or handoff.omitted_user_messages:
        parts.append(f'<user_messages omitted="{handoff.omitted_user_messages}">')
        parts.append(_USER_INTRO)
        if handoff.omitted_user_messages:
            parts.append(
                f"({handoff.omitted_user_messages} earlier messages no longer fit and "
                "were dropped; the summary covers them.)"
            )
        parts.extend(f"<message>\n{_defuse(text)}\n</message>" for text in handoff.user_messages)
        parts.append("</user_messages>")
    parts.append(f"<summary>\n{_defuse(handoff.summary)}\n</summary>")
    facts = handoff.facts.render()
    if facts:
        parts.append(f"<harness_facts>\n{_defuse(facts)}\n</harness_facts>")
    parts.append("</handoff>")
    block = "\n".join(parts)
    return f"{task}\n\n{block}" if task else block


def opening(history: Sequence[Message]) -> tuple[str, Handoff | None, tuple[Message, ...]]:
    """Split a history into the task, the earlier handoff and the messages after.

    The task is the first message if it is a user message. A history that starts
    otherwise has no task text, and all of it counts as what came after.
    """
    if history and isinstance(history[0], UserMessage):
        task, handoff = split_handoff(history[0].text)
        return task, handoff, tuple(history[1:])
    return "", None, tuple(history)


def strip_reasoning(message: Message) -> Message:
    """Drop the reasoning of an assistant message, all of it or none.

    A message with a signed or redacted reasoning block is returned unchanged
    (the provider must get such blocks back exactly as they were), and so is a
    message that would be left empty.
    """
    if not isinstance(message, AssistantMessage):
        return message
    reasoning = [part for part in message.content if isinstance(part, ReasoningPart)]
    if not reasoning:
        return message
    if any(part.signature is not None or part.redacted_data is not None for part in reasoning):
        return message
    rest = tuple(part for part in message.content if not isinstance(part, ReasoningPart))
    return AssistantMessage(content=rest) if rest else message


def tail_start(messages: Sequence[Message], budget_tokens: int, count: TokenCounter) -> int | None:
    """Return the index from which ``messages`` are kept word for word.

    The cut is always at an assistant message. It goes back as far as
    ``budget_tokens`` allows; the newest assistant message and what follows it
    are kept whatever their size.

    Returns:
        The index, or ``None`` if there is no assistant message to cut at.
    """
    chosen: int | None = None
    used = 0
    for index in range(len(messages) - 1, -1, -1):
        used += count((messages[index],))
        if not isinstance(messages[index], AssistantMessage):
            continue
        if chosen is not None and used > budget_tokens:
            break
        chosen = index
    return chosen


def _clip(text: str, budget_tokens: int) -> str:
    """Shorten one over-long message, keeping its start and its end."""
    room = max(_MIN_CLIP_CHARS, budget_tokens * _CHARS_PER_TOKEN)
    if len(text) <= room:
        return text
    head = room * 2 // 3
    tail = room - head
    return (
        f"{text[:head].rstrip()}\n[... {len(text) - room} characters of this message "
        f"left out ...]\n{text[-tail:].lstrip()}"
    )


def _fit_user_messages(
    messages: Sequence[str], omitted: int, budget_tokens: int, estimate: TokenEstimator
) -> tuple[tuple[str, ...], int]:
    """Keep the newest user messages that fit the budget; count the rest."""
    kept: list[str] = []
    used = 0
    for text in reversed(messages):
        size = estimate(text)
        if kept and used + size > budget_tokens:
            break
        if not kept and size > budget_tokens:
            text = _clip(text, budget_tokens)  # noqa: PLW2901 - the clipped message is kept
            size = estimate(text)
        kept.append(text)
        used += size
    kept.reverse()
    return tuple(kept), omitted + len(messages) - len(kept)


def rebuild_history(  # noqa: PLR0913 - one keyword per part of the new history
    history: Sequence[Message],
    *,
    summary: str,
    facts: HarnessFacts,
    keep_recent_tokens: int,
    user_messages_tokens: int,
    count: TokenCounter,
    estimate: TokenEstimator,
    note_prefix: str = "",
    drop_reasoning: bool = True,
) -> Rebuilt:
    """Build the compacted history from the old one and a new summary.

    Args:
        history: The history to compact, oldest first.
        summary: The validated handoff summary.
        facts: The harness facts of the whole session (earlier ones merged in).
        keep_recent_tokens: Budget of the most recent turns kept unchanged.
        user_messages_tokens: Budget of the later user messages kept verbatim.
        count: Token counter for history messages.
        estimate: Token estimate for text.
        note_prefix: How the harness's own notes to the model start; user
            messages that start with it are not the user's and are not carried
            over. Empty means every user message counts.
        drop_reasoning: Whether to drop unsigned reasoning from the kept turns.

    Returns:
        The rebuilt history.

    Raises:
        CompactionError: There is no assistant message after the opening one,
            so there is no turn to cut at.
    """
    task, previous, body = opening(history)
    start = tail_start(body, keep_recent_tokens, count)
    if start is None:
        raise CompactionError("there is nothing to compact: no model turn in the history yet")
    removed, tail = body[:start], body[start:]
    said = [
        message.text
        for message in removed
        if isinstance(message, UserMessage)
        and message.text.strip()
        and not (note_prefix and message.text.startswith(note_prefix))
    ]
    carried = previous.user_messages if previous is not None else ()
    omitted = previous.omitted_user_messages if previous is not None else 0
    users, omitted = _fit_user_messages((*carried, *said), omitted, user_messages_tokens, estimate)
    handoff = Handoff(
        number=(previous.number if previous is not None else 0) + 1,
        summary=summary,
        user_messages=users,
        omitted_user_messages=omitted,
        facts=facts,
    )
    kept = tuple(strip_reasoning(message) for message in tail) if drop_reasoning else tail
    first = UserMessage.from_text(render_opening(task, handoff))
    return Rebuilt(messages=(first, *kept), handoff=handoff, removed_messages=len(removed))
