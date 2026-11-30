"""Loop guards: repeated calls, repeated errors, repeated text, unverified edits.

Small models get stuck in ways large ones rarely do (``docs/DESIGN.md`` section 4):
they repeat a call that cannot succeed, or start emitting the same sentence
forever. The classes here notice; what to do about it (append a note, stop the
turn) is the loop's business.

* :class:`LoopGuard` counts identical tool calls and identical errors.
* :class:`RepetitionDetector` watches streamed text for a degenerate loop.
* :class:`VerifyTracker` knows whether files were edited since the last command.

Notes for the model are written by the ``*_note`` functions at the end, so that
their wording lives in one place. They are appended to the history as user
messages that start with :data:`NOTE_PREFIX`.
"""

import hashlib
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Final

from atrox.core import (
    SYSTEM_NOTE_PREFIX,
    SerializationError,
    ToolCallPart,
    ToolResult,
    canonical_json,
)

__all__ = [
    "DEFAULT_CHECK_TOOLS",
    "DEFAULT_EDIT_TOOLS",
    "DEFAULT_INSPECT_TOOLS",
    "NOTE_PREFIX",
    "GuardAction",
    "GuardFinding",
    "LoopGuard",
    "RepetitionDetector",
    "VerifyTracker",
    "call_signature",
    "constrained_response_note",
    "empty_response_note",
    "interrupted_note",
    "loop_guard_note",
    "reasoning_budget_note",
    "repetition_note",
    "resume_note",
    "truncated_response_note",
    "verify_note",
]

NOTE_PREFIX: Final[str] = SYSTEM_NOTE_PREFIX
"""Starts every message the harness writes into the conversation on its own
(``atrox.core.SYSTEM_NOTE_PREFIX``)."""

DEFAULT_EDIT_TOOLS: Final[frozenset[str]] = frozenset({"edit", "write"})
"""Tools that change project files."""

DEFAULT_CHECK_TOOLS: Final[frozenset[str]] = frozenset({"bash"})
"""Tools that can verify a change (run the tests, run the code)."""

DEFAULT_INSPECT_TOOLS: Final[frozenset[str]] = frozenset({"read"})
"""Tools that show one file; looking at a file after editing it checks that file."""

_WINDOW_FACTOR: Final[int] = 3
_CHECK_STRIDE: Final[int] = 64


class GuardAction(Enum):
    """What the loop should do about a repetition."""

    NUDGE = "nudge"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class GuardFinding:
    """A repetition the guard saw.

    Attributes:
        kind: ``"identical_call"`` or ``"identical_error"``.
        count: How many times it has been seen in the recent calls.
        action: Nudge the model or stop the turn.
        tool: Name of the tool concerned.
    """

    kind: str
    count: int
    action: GuardAction
    tool: str


def call_signature(call: ToolCallPart) -> str:
    """Return a string that is equal for two calls of the same tool with equal arguments.

    Parsed arguments are compared as canonical JSON, so key order and whitespace
    do not matter; a call that could not be parsed is compared by its raw text.
    """
    if call.parsed is not None:
        try:
            return f"{call.name}\x00{canonical_json(call.parsed)}"
        except SerializationError:
            pass
    return f"{call.name}\x00{call.arguments}"


class LoopGuard:
    """Counts identical tool calls and identical errors among the recent calls.

    Two calls are *identical* when tool, arguments **and result** are equal: running
    the same test command again after an edit is normal, getting the very same
    output again is not progress. Two errors are identical when the same tool
    failed with the same text, whatever the arguments.

    Counting is over a sliding window of the last ``3 * stop_after`` calls, so a
    command that legitimately recurs now and then in a long turn never trips the
    guard, while alternating between two dead ends still does.

    Args:
        nudge_after: Count at which the model is told to try something else.
        stop_after: Count at which the turn is stopped.
    """

    def __init__(self, nudge_after: int = 3, stop_after: int = 5) -> None:
        """Create a guard with nothing seen."""
        if not 1 < nudge_after < stop_after:
            raise ValueError("need 1 < nudge_after < stop_after")
        self._nudge_after: Final[int] = nudge_after
        self._stop_after: Final[int] = stop_after
        window = _WINDOW_FACTOR * stop_after
        self._calls: Final[deque[str]] = deque(maxlen=window)
        self._errors: Final[deque[str | None]] = deque(maxlen=window)

    def reset(self) -> None:
        """Forget everything (a new turn starts)."""
        self._calls.clear()
        self._errors.clear()

    def record(self, call: ToolCallPart, result: ToolResult) -> GuardFinding | None:
        """Count one finished call and say whether it is a repetition worth acting on.

        Returns:
            ``None`` in the normal case. A ``NUDGE`` finding exactly when a count
            reaches ``nudge_after``, a ``STOP`` finding when one reaches
            ``stop_after``. If both the call and the error repeat, the more
            severe finding wins (the call one on a tie).
        """
        digest = hashlib.sha256(result.content.encode("utf-8", errors="replace")).hexdigest()
        call_key = f"{call_signature(call)}\x00{digest}"
        error_key = f"{call.name}\x00{digest}" if result.is_error else None
        self._calls.append(call_key)
        self._errors.append(error_key)
        findings = [self._finding("identical_call", self._calls.count(call_key), call.name)]
        if error_key is not None:
            findings.append(
                self._finding("identical_error", self._errors.count(error_key), call.name)
            )
        for action in (GuardAction.STOP, GuardAction.NUDGE):
            for finding in findings:
                if finding is not None and finding.action is action:
                    return finding
        return None

    def _finding(self, kind: str, count: int, tool: str) -> GuardFinding | None:
        if count >= self._stop_after:
            return GuardFinding(kind, count, GuardAction.STOP, tool)
        if count == self._nudge_after:
            return GuardFinding(kind, count, GuardAction.NUDGE, tool)
        return None


class RepetitionDetector:
    """Detects a streamed text that has degenerated into repeating itself.

    Feed it the deltas of one channel of one response. It reports a loop when the
    end of the text is one unit of at most ``max_period`` characters repeated at
    least ``min_repeats`` times and covering at least ``min_chars`` characters.
    Both conditions must hold, so neither a long rule of dashes nor a short list
    of similar lines triggers it.

    Args:
        min_chars: Shortest repeated stretch that counts.
        min_repeats: Fewest repetitions of the unit that count.
        max_period: Longest unit looked for.
    """

    def __init__(
        self, *, min_chars: int = 800, min_repeats: int = 6, max_period: int = 400
    ) -> None:
        """Create a detector with no text seen."""
        if min_chars < 1 or min_repeats < 2 or max_period < 1:  # noqa: PLR2004
            raise ValueError("min_chars and max_period must be >= 1, min_repeats >= 2")
        self._min_chars: Final[int] = min_chars
        self._min_repeats: Final[int] = min_repeats
        self._max_period: Final[int] = max_period
        self._keep: Final[int] = max(min_chars, max_period * min_repeats) + max_period
        self._tail = ""
        self._unchecked = 0

    def feed(self, text: str) -> bool:
        """Add ``text`` and return whether the stream now ends in a repetition loop."""
        self._tail = (self._tail + text)[-self._keep :]
        self._unchecked += len(text)
        if self._unchecked < _CHECK_STRIDE:
            return False
        self._unchecked = 0
        return self._periodic()

    def _periodic(self) -> bool:
        tail = self._tail
        size = len(tail)
        for period in range(1, self._max_period + 1):
            # A stretch of `span + period` characters with period `period` equals
            # itself shifted by one period.
            span = max(self._min_chars - period, period * (self._min_repeats - 1))
            if span + period > size:
                continue
            if tail[size - span :] == tail[size - span - period : size - period]:
                return True
        return False


class VerifyTracker:
    """Remembers whether files were edited after the last command that could check them.

    An edit counts as checked once a check tool ran after it (whatever it ran:
    the tracker cannot judge commands), or once the edited file itself was read
    back with an inspect tool. The second rule keeps the reminder away from the
    common "write a text file, read it back, done".

    Args:
        edit_tools: Names of the tools that change project files.
        check_tools: Names of the tools that can verify a change.
        inspect_tools: Names of the tools that show a single file.
    """

    def __init__(
        self,
        edit_tools: frozenset[str] = DEFAULT_EDIT_TOOLS,
        check_tools: frozenset[str] = DEFAULT_CHECK_TOOLS,
        inspect_tools: frozenset[str] = DEFAULT_INSPECT_TOOLS,
    ) -> None:
        """Create a tracker with nothing edited."""
        self._edit_tools: Final[frozenset[str]] = edit_tools
        self._check_tools: Final[frozenset[str]] = check_tools
        self._inspect_tools: Final[frozenset[str]] = inspect_tools
        self._unverified: list[str] = []
        self._reminders_left = 1

    def reset(self) -> None:
        """Start a new turn: nothing edited, one reminder available."""
        self._unverified = []
        self._reminders_left = 1

    def record(self, tool: str, result: ToolResult) -> None:
        """Note one finished tool call."""
        path = result.metadata.get("path")
        if tool in self._check_tools:
            self._unverified = []
        elif result.is_error:
            return
        elif tool in self._edit_tools:
            label = path if isinstance(path, str) and path else tool
            if label not in self._unverified:
                self._unverified.append(label)
        elif tool in self._inspect_tools and path in self._unverified:
            self._unverified.remove(path)

    @property
    def unverified(self) -> tuple[str, ...]:
        """The files edited since the last check (tool names where no path is known)."""
        return tuple(self._unverified)

    def take_reminder(self) -> tuple[str, ...]:
        """Return the unverified edits if a reminder is due, and use the reminder up.

        Returns:
            The unverified edits, or an empty tuple when there are none or the
            turn's one reminder was already given.
        """
        if not self._unverified or self._reminders_left < 1:
            return ()
        self._reminders_left -= 1
        return tuple(self._unverified)


# --- notes for the model --------------------------------------------------------------

_MAX_LISTED: Final[int] = 5


def loop_guard_note(finding: GuardFinding) -> str:
    """Tell the model that it is repeating itself and must change course."""
    if finding.kind == "identical_error":
        what = f"`{finding.tool}` has now failed {finding.count} times with the same error"
    else:
        what = (
            f"You have now made the same `{finding.tool}` call {finding.count} times "
            "and got the same result"
        )
    return (
        f"{NOTE_PREFIX}{what}. Repeating it will not change anything. Try a different "
        "approach: read the error again, check your assumptions (does the file or "
        "command exist? is the text you are matching really there?), or use another "
        "tool. If the task cannot be done, say so and explain why."
    )


def repetition_note() -> str:
    """Tell the model that its last response was a repetition loop and was dropped."""
    return (
        f"{NOTE_PREFIX}Your last response repeated the same text over and over and was "
        "stopped and discarded. Do not repeat yourself. Continue with the next concrete "
        "step: call one tool, or give your final answer."
    )


def truncated_response_note(*, reasoning_only: bool) -> str:
    """Tell the model that its last response hit the output limit before it acted."""
    if reasoning_only:
        return (
            f"{NOTE_PREFIX}Your last response used the whole output limit on thinking "
            "and was cut off before any tool call or answer. Do not think at length. "
            "Act now: call one tool, or give your final answer."
        )
    return (
        f"{NOTE_PREFIX}Your last response was cut off by the output limit. Continue from "
        "where it stopped, and keep it short: call a tool for the next step, or finish "
        "your answer in a few sentences."
    )


def reasoning_budget_note() -> str:
    """Tell the model that its last response thought for too long and was dropped."""
    return (
        f"{NOTE_PREFIX}Your last response spent too long thinking and was stopped before "
        "any tool call or answer. Do not think at length. Act now: call one tool, or give "
        "your final answer."
    )


def empty_response_note() -> str:
    """Tell the model that its last response had neither an answer nor a tool call."""
    return (
        f"{NOTE_PREFIX}Your last response contained no answer and no tool call. Call a "
        "tool to continue the task, or reply with your final answer."
    )


def constrained_response_note() -> str:
    """Tell the model that an answer that had to be a tool call was not one."""
    return (
        f"{NOTE_PREFIX}Your last response had to be a single tool call and was not. "
        "Call the tool now, with arguments that match its schema."
    )


def resume_note() -> str:
    """Tell the model that its last response was cut short and it should carry on."""
    return (
        f"{NOTE_PREFIX}Your last response was interrupted before it was finished. "
        "Continue the task from where you stopped; do not repeat what you already said."
    )


def interrupted_note() -> str:
    """Tell the model that the user stopped its last turn and the next message is what counts.

    Appended before the user's next message after an interrupted turn. Without it
    an unanswered request (interrupted while the model was still thinking, so no
    answer was kept) looks like work still to do, and the model does it before,
    or instead of, what the user asks now (issue #128).
    """
    return (
        f"{NOTE_PREFIX}The user interrupted your previous turn before it was finished. "
        "That request is cancelled: do not continue or redo it unless the user asks for "
        "it again. Respond to the user's next message."
    )


def verify_note(unverified: tuple[str, ...]) -> str:
    """Remind the model to check edits it has not run anything against."""
    listed = ", ".join(unverified[:_MAX_LISTED])
    if len(unverified) > _MAX_LISTED:
        listed += f" and {len(unverified) - _MAX_LISTED} more"
    return (
        f"{NOTE_PREFIX}You changed files ({listed}) and have not run anything since. "
        "Verify the change now: run the tests or the code and read the result. If "
        "there is really nothing to run, reply again and say why no check is needed."
    )
