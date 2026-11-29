"""The reasoning budget: bounds how long one model response may think.

A local reasoning model sometimes thinks for many minutes in one response and
never answers or calls a tool (a Terminal-Bench run saw 14 minutes and 12.5k
reasoning tokens). The output limit does not help: it is shared with the answer
and has to stay generous. So the agent loop watches the reasoning while it
streams and stops the response when

* it has more than ``max_tokens`` (estimated) tokens of reasoning;
* the model has reasoned for more than ``max_seconds`` without starting its
  answer or a tool call (measured on the loop's ``Clock`` from the first
  reasoning delta, so a stalled stream is stopped as well);
* the reasoning repeats itself: one unit over and over
  (:class:`~atrox.engine.guard.RepetitionDetector`), or the same few sentences
  coming back again and again (:class:`DegenerationDetector`).

The stopped response is dropped, not appended, and the same request is sent
again with a lower thinking effort (:func:`retry_effort`), so the history the
server has cached stays exactly as it was. How the loop does that is described
in ``atrox.engine.loop``; this module holds the parts that need no loop.
"""

import re
from collections import Counter, deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from atrox.core import EngineConfig
from atrox.engine.guard import RepetitionDetector
from atrox.providers import ModelProfile, ThinkingEffort, estimate_text_tokens

__all__ = [
    "DegenerationDetector",
    "OverrunKind",
    "ReasoningBudget",
    "ReasoningOverrun",
    "ReasoningWatch",
    "resolve_budget",
    "retry_effort",
]

OverrunKind = Literal["tokens", "seconds", "repetition", "degenerate"]
"""Why a response's reasoning was stopped."""

# Re-estimate the token count after this many new characters (the estimate is a
# pass over the whole reasoning, so not on every delta).
_TOKEN_STRIDE: Final[int] = 256
# Sentence boundaries: after . ! ? or : followed by space, or a line break.
_SENTENCE_END: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?:])\s+")
_WORD: Final[re.Pattern[str]] = re.compile(r"[a-z]{2,}")
_ALNUM: Final[re.Pattern[str]] = re.compile(r"[a-z0-9]+")
_FENCES: Final[tuple[str, ...]] = ("```", "~~~")
_STRUCTURE: Final[tuple[str, ...]] = ("`", "~", "|")
# Letters must be at least this share of a sentence's visible characters.
_MIN_LETTER_SHARE: Final[float] = 0.6
# Degeneration counts only once the reasoning is this long (estimated tokens):
# a real loop goes on for thousands of tokens, and short reasoning that repeats
# itself is cheap and harmless.
_DEGENERATE_MIN_TOKENS: Final[int] = 1_024
_EFFORT_RANK: Final[MappingProxyType[ThinkingEffort, int]] = MappingProxyType(
    {
        ThinkingEffort.OFF: 0,
        ThinkingEffort.LOW: 1,
        ThinkingEffort.MEDIUM: 2,
        ThinkingEffort.HIGH: 3,
    }
)


@dataclass(frozen=True, slots=True)
class ReasoningBudget:
    """The limits on one response's reasoning, resolved from config and profile.

    Attributes:
        max_tokens: Most estimated reasoning tokens; ``None`` for no limit.
        max_seconds: Longest reasoning before the answer starts; ``None`` for no
            limit.
        retry_efforts: Efforts to ask again with, in order (see
            :func:`retry_effort`).
        max_retries: Most retries in a row for one request.
        default_effort: The effort the model uses when a request names none.
        wire: For each effort, the effort its request really carries
            (``ModelProfile.wire_thinking``); efforts missing from it are taken
            as they are. A retry whose request would be the same is skipped.
    """

    max_tokens: int | None = None
    max_seconds: float | None = None
    retry_efforts: tuple[ThinkingEffort, ...] = (ThinkingEffort.LOW, ThinkingEffort.OFF)
    max_retries: int = 2
    default_effort: ThinkingEffort | None = None
    wire: tuple[tuple[ThinkingEffort | None, ThinkingEffort | None], ...] = ()

    def on_wire(self, effort: ThinkingEffort | None) -> ThinkingEffort | None:
        """The effort a request for ``effort`` really carries."""
        for asked, sent in self.wire:
            if asked is effort:
                return sent
        return effort if effort is not None else self.default_effort


def resolve_budget(config: EngineConfig, profile: ModelProfile | None) -> ReasoningBudget:
    """Combine the engine configuration and the model profile into one budget.

    A value set in the configuration wins (0 meaning "no limit"); ``None`` there
    takes the profile's. Without a profile there is no token or time limit, but
    degenerate reasoning is still retried with less thinking.
    """

    def pick(configured: float | None, default: float | None) -> float | None:
        value = default if configured is None else configured
        return None if value is None or value <= 0 else value

    tokens = pick(
        config.reasoning_budget_tokens,
        None if profile is None else profile.reasoning_budget_tokens,
    )
    seconds = pick(
        config.reasoning_budget_seconds,
        None if profile is None else profile.reasoning_budget_seconds,
    )
    if profile is None:
        return ReasoningBudget(
            max_tokens=None if tokens is None else int(tokens),
            max_seconds=seconds,
            max_retries=config.reasoning_budget_retries,
        )
    return ReasoningBudget(
        max_tokens=None if tokens is None else int(tokens),
        max_seconds=seconds,
        retry_efforts=profile.reasoning_retry_efforts,
        max_retries=config.reasoning_budget_retries,
        default_effort=profile.default_thinking,
        wire=tuple((effort, profile.wire_thinking(effort)) for effort in (None, *ThinkingEffort)),
    )


def retry_effort(
    budget: ReasoningBudget, effort: ThinkingEffort | None, retries: int
) -> ThinkingEffort | None:
    """The effort to ask again with after an overrun at ``effort``, if any.

    Args:
        budget: The budget in force.
        effort: The effort the overrunning request was sent with; ``None`` means
            the model's default (``budget.default_effort``; unknown counts as
            the highest).
        retries: Retries already made for this request.

    Returns:
        The first of ``budget.retry_efforts`` that is lower than ``effort`` and
        does not send the same request again (``budget.on_wire``), or ``None``
        when there is none or the retries are used up.
    """
    if retries >= budget.max_retries:
        return None
    current = effort if effort is not None else budget.default_effort
    rank = _EFFORT_RANK[ThinkingEffort.HIGH] + 1 if current is None else _EFFORT_RANK[current]
    sent = budget.on_wire(effort)
    for candidate in budget.retry_efforts:
        if _EFFORT_RANK[candidate] < rank and budget.on_wire(candidate) != sent:
            return candidate
    return None


class DegenerationDetector:
    """Notices reasoning that keeps coming back to the same few sentences.

    :class:`~atrox.engine.guard.RepetitionDetector` catches text that is exactly
    periodic. A thinking model that is stuck is usually less regular: "Wait, let
    me check the test again." returns every few sentences, with other sentences
    in between that vary. This detector looks at the last ``window`` *prose*
    sentences and calls the reasoning degenerate when one of them occurs
    ``min_repeats`` times or more *and* at most ``max_distinct`` of the window's
    sentences are different.

    Only prose counts, because legitimate reasoning repeats structured content
    all the time (writing the same grid, table, log or code out again to compare
    it): lines inside a code fence (```), table rows (starting with ``|``) and
    sentences with fewer than ``min_words`` words of letters, or with letters
    making up less than 60% of their characters, are skipped. The loop also uses
    the detector only once the reasoning is long (see :class:`ReasoningWatch`).

    The defaults never fired on any of the 1,254 reasoning texts of the eval
    traces (the longest 77,000 characters of real planning).

    Args:
        window: Prose sentences looked at.
        min_words: Fewest words of two or more letters a sentence needs to count.
        min_repeats: Occurrences of one sentence that count as a loop.
        max_distinct: Fraction of different sentences in a full window at or
            below which it counts as degenerate.
    """

    def __init__(
        self,
        *,
        window: int = 48,
        min_words: int = 4,
        min_repeats: int = 8,
        max_distinct: float = 0.4,
    ) -> None:
        """Create a detector with no text seen."""
        if window < min_repeats or min_repeats < 2 or not 0 < max_distinct <= 1:  # noqa: PLR2004
            raise ValueError("need window >= min_repeats >= 2 and 0 < max_distinct <= 1")
        self._window: Final[int] = window
        self._min_words: Final[int] = min_words
        self._min_repeats: Final[int] = min_repeats
        self._max_distinct: Final[int] = int(window * max_distinct)
        self._recent: deque[str] = deque()
        self._counts: Counter[str] = Counter()
        self._pending = ""
        # The opening fence of the code block being read, if inside one.
        self._fence: str | None = None

    @property
    def looping(self) -> bool:
        """Whether the last ``window`` prose sentences look like a loop."""
        if len(self._recent) < self._window:
            return False
        ((_, top),) = self._counts.most_common(1)
        return top >= self._min_repeats and len(self._counts) <= self._max_distinct

    def feed(self, text: str) -> bool:
        """Add ``text`` and return whether the reasoning now looks like a loop."""
        self._pending += text
        while "\n" in self._pending:
            line, self._pending = self._pending.split("\n", 1)
            self._line(line)
        # The unfinished line: take its finished sentences, unless it may turn out
        # to be structure (a fence or a table row) once more of it has arrived.
        if self._fence is None and not self._pending.lstrip().startswith(_STRUCTURE):
            *done, self._pending = _SENTENCE_END.split(self._pending)
            for sentence in done:
                self._add(sentence)
        return self.looping

    def _line(self, line: str) -> None:
        stripped = line.strip()
        if stripped.startswith(_FENCES):
            opener = stripped[:3]
            if self._fence is None:
                self._fence = opener
            elif opener == self._fence:
                self._fence = None
            return
        if self._fence is not None or stripped.startswith("|"):
            return
        for sentence in _SENTENCE_END.split(line):
            self._add(sentence)

    def _add(self, sentence: str) -> None:
        lowered = sentence.lower()
        words = _WORD.findall(lowered)
        if len(words) < self._min_words:
            return
        visible = sum(not char.isspace() for char in lowered)
        if sum(len(word) for word in words) < _MIN_LETTER_SHARE * visible:
            return
        normal = " ".join(_ALNUM.findall(lowered))
        self._recent.append(normal)
        self._counts[normal] += 1
        if len(self._recent) > self._window:
            old = self._recent.popleft()
            self._counts[old] -= 1
            if not self._counts[old]:
                del self._counts[old]


@dataclass(frozen=True, slots=True)
class ReasoningOverrun:
    """Why and where a response's reasoning was stopped.

    Attributes:
        kind: Which limit was hit.
        tokens: Estimated reasoning tokens when it was stopped.
        seconds: Seconds since the first reasoning delta.
    """

    kind: OverrunKind
    tokens: int
    seconds: float


class ReasoningWatch:
    """Watches the reasoning of one response against a :class:`ReasoningBudget`.

    Feed it every reasoning delta with the current monotonic time; it answers
    with a :class:`ReasoningOverrun` once a limit is crossed. The time limit is
    measured from the first reasoning delta; :meth:`deadline` says until when,
    so the loop can also stop a stream that went quiet.

    Args:
        budget: The limits.
        repetition: Detector of exactly repeating text.
        degeneration: Detector of reasoning stuck on a few sentences.
    """

    def __init__(
        self,
        budget: ReasoningBudget,
        repetition: RepetitionDetector,
        degeneration: DegenerationDetector,
    ) -> None:
        """Create a watch for a response that has not reasoned yet."""
        self._budget: Final[ReasoningBudget] = budget
        self._repetition: Final[RepetitionDetector] = repetition
        self._degeneration: Final[DegenerationDetector] = degeneration
        self._text: list[str] = []
        self._chars = 0
        self._checked_chars = 0
        self._tokens = 0
        self._started: float | None = None

    @property
    def tokens(self) -> int:
        """Estimated reasoning tokens so far (as of the last check)."""
        return self._tokens

    def deadline(self) -> float | None:
        """Monotonic time at which the time limit runs out; ``None`` if not running."""
        if self._started is None or self._budget.max_seconds is None:
            return None
        return self._started + self._budget.max_seconds

    def answer_started(self) -> None:
        """The answer or a tool call began: the time limit stops (until reasoning resumes)."""
        self._started = None

    def elapsed(self, now: float) -> float:
        """Seconds since the first reasoning delta (0 before it)."""
        return 0.0 if self._started is None else max(now - self._started, 0.0)

    def feed(self, text: str, now: float) -> ReasoningOverrun | None:
        """Add one reasoning delta seen at ``now``; return the overrun, if any."""
        if self._started is None:
            self._started = now
        self._text.append(text)
        self._chars += len(text)
        kind: OverrunKind | None = None
        repeating = self._repetition.feed(text)
        looping = self._degeneration.feed(text)
        if self._chars - self._checked_chars >= _TOKEN_STRIDE:
            self._checked_chars = self._chars
            joined = "".join(self._text)
            self._text = [joined]
            self._tokens = estimate_text_tokens(joined)
        limit = self._budget.max_tokens
        if repeating:
            kind = "repetition"
        elif looping and self._tokens >= _DEGENERATE_MIN_TOKENS:
            kind = "degenerate"
        elif limit is not None and self._tokens > limit:
            kind = "tokens"
        deadline = self.deadline()
        if kind is None and deadline is not None and now >= deadline:
            kind = "seconds"
        if kind is None:
            return None
        return self.overrun(kind, now)

    def overrun(self, kind: OverrunKind, now: float) -> ReasoningOverrun:
        """Describe an overrun of ``kind`` at ``now`` (for one found elsewhere)."""
        if self._text:
            self._tokens = estimate_text_tokens("".join(self._text))
        return ReasoningOverrun(kind=kind, tokens=self._tokens, seconds=self.elapsed(now))
