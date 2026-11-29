"""The statistics of the summary table: Wilson score interval and median.

Pass rates of a handful of repeats are small-sample proportions; the Wilson score
interval behaves well there (it never leaves ``[0, 1]`` and is not degenerate at
0 or 1 passes), which the normal approximation does not.
"""

import math
import statistics
from collections.abc import Iterable
from typing import Final

__all__ = ["Z_95", "median", "wilson_interval"]

Z_95: Final[float] = 1.959963984540054
"""The two-sided 95% quantile of the standard normal distribution."""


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
