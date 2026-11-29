"""The context budget: how the window is split, and how full the history is.

``docs/DESIGN.md`` section 6 splits the model's window into four parts::

    window = frozen prefix + output reserve + slack + history

The prefix (system prompt, tool definitions, AGENTS.md, memory index) is measured
once per session; the output reserve and the slack come from ``ContextConfig``; the
history gets what is left. :class:`ContextBudget` holds the split and the numbers
derived from it: the token counts at which tier 1 (masking) and tier 2
(compaction) start, and the sizes of what a compaction keeps.

The sizes in ``ContextConfig`` (``mask_min_freed_tokens``,
``compact_keep_recent_tokens``, ``user_messages_max_tokens``) are meant for the
reference budget of a 49K window, :data:`REFERENCE_HISTORY_TOKENS` of history. A
smaller window gets proportionally smaller sizes, otherwise a compacted history
would already be close to the next threshold and the session would compact every
few steps, each time at the price of a full prompt re-read. The summary size is
not scaled: a handoff needs the same room whatever the window.

Token counts
------------

The harness has no tokenizer. History sizes are estimates
(``Provider.count_tokens``), which can be far off for tool output: a local Qwen
tokenizer gives every digit its own token, and a log can cost 2.7 times the
estimate (``atrox.context.estimate``). The server, however, reports the real
prompt size of every request. :class:`UsageCalibration` compares the two for the
latest request and scales later estimates by that ratio, so thresholds are
checked against numbers that follow what the server really counts. Until a
server has reported usage, estimates are used as they are and the slack is the
only margin.
"""

from dataclasses import dataclass
from typing import Final

from atrox.core import ContextConfig

__all__ = ["REFERENCE_HISTORY_TOKENS", "ContextBudget", "UsageCalibration"]

REFERENCE_HISTORY_TOKENS: Final[int] = 33_000
"""History budget the sizes in ``ContextConfig`` are written for (a 49K window)."""

# Thresholds are fractions in the configuration; token counts are integers. One
# fixed rounding (the fraction to 1/10 000, the product down) keeps them the same on every run.
_FRACTION_UNITS: Final[int] = 10_000
# A reported/estimated ratio outside this range says the two numbers do not
# describe the same request; it is clamped rather than believed.
_MIN_RATIO: Final[tuple[int, int]] = (1, 2)
_MAX_RATIO: Final[tuple[int, int]] = (4, 1)


def _fraction(tokens: int, fraction: float) -> int:
    return tokens * round(fraction * _FRACTION_UNITS) // _FRACTION_UNITS


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """The split of one session's context window, in tokens.

    Attributes:
        window_tokens: Size of the model's context window.
        prefix_tokens: The frozen prompt prefix.
        output_reserve: Kept free for the model's answer.
        slack_tokens: Kept free for estimation error.
        history_tokens: What the conversation history may use.
        mask_at: History size at which old tool results are masked (tier 1).
        compact_at: History size at which the history is compacted (tier 2).
        compact_target: Largest history a compaction may leave behind.
        mask_min_freed: Fewest tokens a masking batch must free to be worth it:
            the larger of the scaled ``mask_min_freed_tokens`` and
            ``mask_min_freed_fraction`` of the history budget.
        keep_recent_tokens: Size of the last turns a compaction keeps verbatim.
        user_messages_tokens: Most tokens of later user messages a compaction
            keeps verbatim.
        summary_tokens: Largest handoff summary.
    """

    window_tokens: int
    prefix_tokens: int
    output_reserve: int
    slack_tokens: int
    history_tokens: int
    mask_at: int
    compact_at: int
    compact_target: int
    mask_min_freed: int
    keep_recent_tokens: int
    user_messages_tokens: int
    summary_tokens: int

    @classmethod
    def from_config(cls, config: ContextConfig, *, prefix_tokens: int) -> "ContextBudget":
        """Split the window of ``config`` for a session whose prefix is ``prefix_tokens``.

        Args:
            config: The context configuration (window, reserve, slack, thresholds).
            prefix_tokens: Size of the frozen prompt prefix.

        Returns:
            The budget. The history budget is 0 if the prefix leaves no room.
        """
        history = max(
            0, config.window_tokens - prefix_tokens - config.output_reserve - config.slack_tokens
        )
        return cls._build(config, prefix_tokens, history)

    @classmethod
    def for_history(cls, config: ContextConfig, history_budget_tokens: int) -> "ContextBudget":
        """Build the budget from a history budget that was already worked out.

        The engine hands its hooks the history budget, not the prefix size; the
        prefix is what the window has left after it.
        """
        history = max(0, history_budget_tokens)
        prefix = max(
            0, config.window_tokens - config.output_reserve - config.slack_tokens - history
        )
        return cls._build(config, prefix, history)

    @classmethod
    def _build(cls, config: ContextConfig, prefix: int, history: int) -> "ContextBudget":
        scale = min(history, REFERENCE_HISTORY_TOKENS)

        def scaled(tokens: int) -> int:
            return tokens * scale // REFERENCE_HISTORY_TOKENS

        return cls(
            window_tokens=config.window_tokens,
            prefix_tokens=prefix,
            output_reserve=config.output_reserve,
            slack_tokens=config.slack_tokens,
            history_tokens=history,
            mask_at=_fraction(history, config.mask_threshold),
            compact_at=_fraction(history, config.compact_threshold),
            compact_target=_fraction(history, config.compact_target),
            mask_min_freed=max(
                scaled(config.mask_min_freed_tokens),
                _fraction(history, config.mask_min_freed_fraction),
            ),
            keep_recent_tokens=scaled(config.compact_keep_recent_tokens),
            user_messages_tokens=scaled(config.user_messages_max_tokens),
            summary_tokens=config.summary_max_tokens,
        )

    @property
    def request_limit(self) -> int:
        """Largest history that may be sent at all: the budget plus the slack.

        That is the window minus the output reserve and the prefix (0 if the
        prefix leaves no room). Beyond it a request would eat into the output
        reserve, and a server that truncates silently (LM Studio's overflow
        policies) would start dropping the oldest tokens.
        """
        return max(0, self.window_tokens - self.output_reserve - self.prefix_tokens)

    @property
    def prompt_limit(self) -> int:
        """Largest whole prompt (prefix and history) that may be sent."""
        return self.window_tokens - self.output_reserve

    def mask_due(self, history_tokens: int) -> bool:
        """Whether a history of this size has reached the masking threshold."""
        return self.history_tokens > 0 and history_tokens >= self.mask_at

    def compaction_due(self, history_tokens: int) -> bool:
        """Whether a history of this size has reached the compaction threshold."""
        return self.history_tokens > 0 and history_tokens >= self.compact_at


class UsageCalibration:
    """Scales token estimates by what the server last reported.

    Holds one pair of numbers, the estimated and the reported prompt size of the
    latest request that had both. :meth:`adjust` multiplies an estimate by their
    ratio (integer arithmetic, rounded up), clamped to between a half and four
    times. With no report yet, estimates pass through unchanged.
    """

    def __init__(self) -> None:
        """Create a calibration with nothing observed."""
        self._estimated = 0
        self._reported = 0

    @property
    def calibrated(self) -> bool:
        """Whether a server has reported the size of a request yet."""
        return self._estimated > 0

    @property
    def ratio(self) -> tuple[int, int]:
        """The scale as ``(reported, estimated)``; ``(1, 1)`` before any report."""
        if not self.calibrated:
            return (1, 1)
        reported, estimated = self._reported, self._estimated
        low_n, low_d = _MIN_RATIO
        high_n, high_d = _MAX_RATIO
        if reported * low_d < estimated * low_n:
            return _MIN_RATIO
        if reported * high_d > estimated * high_n:
            return _MAX_RATIO
        return (reported, estimated)

    def observe(self, estimated_prompt_tokens: int, reported_prompt_tokens: int | None) -> None:
        """Record one request: what the harness estimated and what the server counted.

        Args:
            estimated_prompt_tokens: The harness's estimate of the whole prompt
                (prefix and history).
            reported_prompt_tokens: The server's ``usage`` prompt tokens, or
                ``None`` if it reported none (the observation is then ignored).
        """
        if reported_prompt_tokens is None or reported_prompt_tokens <= 0:
            return
        if estimated_prompt_tokens <= 0:
            return
        self._estimated = estimated_prompt_tokens
        self._reported = reported_prompt_tokens

    def adjust(self, tokens: int) -> int:
        """Scale an estimate by the latest reported/estimated ratio, rounding up."""
        reported, estimated = self.ratio
        return -(-tokens * reported // estimated)
