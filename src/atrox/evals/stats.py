"""The statistics of the reports: Wilson interval, median, Fisher's exact and sign test.

Pass rates of a handful of repeats are small-sample proportions; the Wilson score
interval behaves well there (it never leaves ``[0, 1]`` and is not degenerate at
0 or 1 passes), which the normal approximation does not.
"""

import math
import statistics
from collections.abc import Iterable
from typing import Final

__all__ = [
    "ALPHA",
    "Z_95",
    "fisher_exact",
    "fisher_min_p",
    "median",
    "sign_test",
    "wilson_interval",
]

Z_95: Final[float] = 1.959963984540054
"""The two-sided 95% quantile of the standard normal distribution."""

ALPHA: Final[float] = 0.05
"""The significance level of the comparison verdicts."""


def wilson_interval(passes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return the Wilson score interval of ``passes`` successes in ``total`` trials.

    Args:
        passes: Number of successes.
        total: Number of trials.
        z: Normal quantile of the confidence level (default: 95%).

    Returns:
        ``(low, high)``, both within ``[0, 1]``. ``(0.0, 1.0)`` for no trials.

    Raises:
        ValueError: If ``passes`` is not within ``0..total``.
    """
    if total < 0 or not 0 <= passes <= max(total, 0):
        raise ValueError(f"passes must be within 0..total, got {passes} of {total}")
    if total == 0:
        return 0.0, 1.0
    rate = passes / total
    z2 = z * z
    denominator = 1 + z2 / total
    centre = (rate + z2 / (2 * total)) / denominator
    margin = z * math.sqrt(rate * (1 - rate) / total + z2 / (4 * total * total)) / denominator
    # At 0 and at all passes the bound is exact; do not let rounding move it.
    low = 0.0 if passes == 0 else max(0.0, centre - margin)
    high = 1.0 if passes == total else min(1.0, centre + margin)
    return low, high


def median(values: Iterable[float | None]) -> float | None:
    """Return the median of the values that are not ``None``; ``None`` if there are none."""
    present = [value for value in values if value is not None]
    return float(statistics.median(present)) if present else None


def fisher_exact(passes_a: int, total_a: int, passes_b: int, total_b: int) -> float:
    """Return the two-sided p-value of Fisher's exact test for two pass counts.

    The null hypothesis is that both groups have the same pass probability. The
    p-value is the probability, with the margins fixed, of every table that is at
    most as likely as the observed one.

    Raises:
        ValueError: If a pass count is not within ``0..total``.
    """
    for passes, total in ((passes_a, total_a), (passes_b, total_b)):
        if total < 0 or not 0 <= passes <= total:
            raise ValueError(f"passes must be within 0..total, got {passes} of {total}")
    passed = passes_a + passes_b
    everything = total_a + total_b
    if everything == 0:
        return 1.0
    denominator = math.comb(everything, passed)

    def probability(k: int) -> float:
        return math.comb(total_a, k) * math.comb(total_b, passed - k) / denominator

    observed = probability(passes_a)
    low, high = max(0, passed - total_b), min(total_a, passed)
    # The tolerance keeps tables that are exactly as likely as the observed one.
    return min(
        1.0,
        sum(p for k in range(low, high + 1) if (p := probability(k)) <= observed * (1 + 1e-9)),
    )


def fisher_min_p(total_a: int, total_b: int) -> float:
    """Return the smallest p-value :func:`fisher_exact` can give for these group sizes.

    It is reached when one group passes every run and the other none. If even
    that is not below the significance level, the groups are too small to show
    any difference.
    """
    return fisher_exact(total_a, total_a, 0, total_b)


def sign_test(wins: int, losses: int) -> float:
    """Return the two-sided p-value of the exact sign test for paired differences.

    ``wins`` and ``losses`` count the pairs that moved up and down; ties are left
    out. The null hypothesis is that a pair is as likely to move up as down.

    Raises:
        ValueError: If a count is negative.
    """
    if wins < 0 or losses < 0:
        raise ValueError("wins and losses must not be negative")
    pairs = wins + losses
    if pairs == 0:
        return 1.0
    tail = sum(math.comb(pairs, k) for k in range(min(wins, losses) + 1)) / float(2**pairs)
    return min(1.0, 2.0 * tail)
