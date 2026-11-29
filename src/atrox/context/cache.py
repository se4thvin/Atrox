"""Prompt-cache metrics: how much of each prompt the server did not have to read.

A local server keeps the processed prompt of the last request and only reads what
is new (``docs/ARCHITECTURE.md`` section 6). With an append-only history, every
request should therefore find the whole previous prompt cached. When it does not,
something changed the earlier tokens (a prefix that is not frozen, a message
serialised differently, a chat template that renders old turns differently once a
new user message arrives) or the server lost its state, and the price is a full
re-read: 35 to 45 seconds for 40K tokens on the reference hardware.

:class:`CacheMonitor` compares, request by request, the cached tokens the server
reports with the size of the previous prompt:

* cached tokens below ``min_reuse_percent`` of the previous prompt, and no
  masking or compaction in between: an **unexpected cache break**
  (:data:`CACHE_BREAK`);
* a prompt more than ``max_shrink_percent`` smaller than the previous one, again
  with no masking or compaction in between: the history only grows, so the
  server must have dropped tokens (:data:`PROMPT_SHRANK`). This is how a silent
  truncation (LM Studio's overflow policies) shows up.

A break right after masking or compaction is expected and not reported.

Which servers report cached tokens
----------------------------------

* **llama-server** (llama.cpp) reports them (``timings.cache_n``, mapped to
  ``Usage.cached_input_tokens`` by the provider). Use it to measure cache reuse.
* **LM Studio** does not report cached tokens. Nothing can be checked there
  except the shrinking prompt; :attr:`CacheStats.unreported_requests` counts
  such requests so that "no breaks" is not read as "all cached".
* Hosted providers report them (``cached_tokens`` / ``cache_read_input_tokens``).

The monitor only decides; whoever owns it publishes the :class:`CacheFinding`
it returns (the context manager turns it into a ``warning`` event).
"""

from dataclasses import dataclass
from typing import Final

__all__ = [
    "CACHE_BREAK",
    "PROMPT_SHRANK",
    "CacheFinding",
    "CacheMonitor",
    "CacheSample",
    "CacheStats",
]

CACHE_BREAK: Final[str] = "context.cache_break"
"""Warning code: the server re-read tokens it should have had cached."""

PROMPT_SHRANK: Final[str] = "context.prompt_shrank"
"""Warning code: the server counted a smaller prompt although nothing was removed."""

_PERCENT: Final[int] = 100


@dataclass(frozen=True, slots=True)
class CacheSample:
    """Cache figures of one model request.

    Attributes:
        prompt_tokens: Prompt tokens the server counted; ``None`` if not reported.
        cached_tokens: Prompt tokens served from the cache; ``None`` if not
            reported.
        previous_prompt_tokens: Prompt tokens of the request before; ``None`` for
            the first one.
        break_expected: Whether the history was masked or compacted in between.
    """

    prompt_tokens: int | None
    cached_tokens: int | None
    previous_prompt_tokens: int | None
    break_expected: bool

    @property
    def processed_tokens(self) -> int | None:
        """Prompt tokens the server had to read; ``None`` if not reported."""
        if self.prompt_tokens is None or self.cached_tokens is None:
            return None
        return max(0, self.prompt_tokens - self.cached_tokens)


@dataclass(frozen=True, slots=True)
class CacheFinding:
    """Something the monitor found worth a warning.

    Attributes:
        code: :data:`CACHE_BREAK` or :data:`PROMPT_SHRANK`.
        message: Human-readable description.
        sample: The figures it is based on.
    """

    code: str
    message: str
    sample: CacheSample

    def details(self) -> dict[str, int | bool | None]:
        """Return the figures as JSON data for the warning event."""
        return {
            "prompt_tokens": self.sample.prompt_tokens,
            "cached_tokens": self.sample.cached_tokens,
            "processed_tokens": self.sample.processed_tokens,
            "previous_prompt_tokens": self.sample.previous_prompt_tokens,
        }


@dataclass(frozen=True, slots=True)
class CacheStats:
    """Totals over the requests seen so far.

    Attributes:
        requests: Requests observed.
        unreported_requests: Requests for which the server reported no cached
            tokens (always the case with LM Studio).
        prompt_tokens: Prompt tokens of the requests that reported both figures.
        cached_tokens: Tokens of those prompts that were served from the cache.
        unexpected_breaks: Cache breaks with no masking or compaction before.
        expected_breaks: Requests that followed a masking or a compaction.
    """

    requests: int = 0
    unreported_requests: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    unexpected_breaks: int = 0
    expected_breaks: int = 0

    @property
    def processed_tokens(self) -> int:
        """Prompt tokens the server had to read (reported requests only)."""
        return max(0, self.prompt_tokens - self.cached_tokens)


class CacheMonitor:
    """Follows the requests of one session and reports unexpected cache breaks."""

    def __init__(self, *, min_reuse_percent: int = 90, max_shrink_percent: int = 20) -> None:
        """Create the monitor.

        Args:
            min_reuse_percent: Share of the previous prompt that must come from
                the cache for a request to count as a cache hit.
            max_shrink_percent: How much smaller than the previous one a prompt
                may be before it counts as truncated. Not zero: a chat template
                may drop earlier reasoning when a new user message arrives.
        """
        if not 0 <= min_reuse_percent <= _PERCENT or not 0 <= max_shrink_percent <= _PERCENT:
            raise ValueError("percentages must be between 0 and 100")
        self._min_reuse: Final[int] = min_reuse_percent
        self._max_shrink: Final[int] = max_shrink_percent
        self._previous: int | None = None
        self._break_expected = False
        self._stats = CacheStats()
        self._last: CacheSample | None = None

    @property
    def stats(self) -> CacheStats:
        """Totals so far."""
        return self._stats

    @property
    def last(self) -> CacheSample | None:
        """The figures of the latest request, if there was one."""
        return self._last

    def history_rewritten(self) -> None:
        """Note that the history was masked or compacted: the next break is expected."""
        self._break_expected = True

    def observe(self, prompt_tokens: int | None, cached_tokens: int | None) -> CacheFinding | None:
        """Record one finished model request.

        Args:
            prompt_tokens: ``Usage.input_tokens`` of the request.
            cached_tokens: ``Usage.cached_input_tokens`` of the request.

        Returns:
            A finding if the request shows an unexpected cache break or a
            shrunken prompt, else ``None``.
        """
        sample = CacheSample(prompt_tokens, cached_tokens, self._previous, self._break_expected)
        stats = self._stats
        reported = prompt_tokens is not None and cached_tokens is not None
        finding = None if sample.break_expected else self._judge(sample)
        self._stats = CacheStats(
            requests=stats.requests + 1,
            unreported_requests=stats.unreported_requests + (0 if reported else 1),
            prompt_tokens=stats.prompt_tokens + ((prompt_tokens or 0) if reported else 0),
            cached_tokens=stats.cached_tokens + ((cached_tokens or 0) if reported else 0),
            unexpected_breaks=stats.unexpected_breaks
            + (1 if finding is not None and finding.code == CACHE_BREAK else 0),
            expected_breaks=stats.expected_breaks + (1 if sample.break_expected else 0),
        )
        self._last = sample
        if prompt_tokens is not None:
            self._previous = prompt_tokens
            self._break_expected = False
        return finding

    def _judge(self, sample: CacheSample) -> CacheFinding | None:
        previous, prompt, cached = (
            sample.previous_prompt_tokens,
            sample.prompt_tokens,
            sample.cached_tokens,
        )
        if previous is None or previous <= 0:
            return None
        if prompt is not None and prompt * _PERCENT < previous * (_PERCENT - self._max_shrink):
            return CacheFinding(
                PROMPT_SHRANK,
                f"the server counted {prompt} prompt tokens after {previous} for the request "
                "before, although nothing was removed from the history: it may be "
                "truncating the prompt",
                sample,
            )
        if cached is not None and cached * _PERCENT < previous * self._min_reuse:
            return CacheFinding(
                CACHE_BREAK,
                f"only {cached} of the {previous} prompt tokens of the previous request "
                "came from the server's cache: something changed the earlier prompt, "
                "or the server lost its state",
                sample,
            )
        return None
