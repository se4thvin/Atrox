"""Closed integer intervals, given as ``(start, end)`` pairs with ``start <= end``."""


def merge_intervals(intervals):
    """Merge overlapping and touching intervals.

    ``intervals`` is an iterable of ``(start, end)`` pairs in any order. Two
    intervals are merged when they overlap or touch: ``(1, 3)`` and ``(3, 5)``
    become ``(1, 5)``, and so do ``(1, 3)`` and ``(2, 8)``; ``(1, 3)`` and
    ``(4, 5)`` stay apart.

    Returns a new list of tuples sorted by start. The argument is not modified.
    An empty input gives ``[]``.

    Raises ``ValueError`` if any interval has ``start > end``.

    >>> merge_intervals([(8, 10), (1, 3), (2, 6), (15, 18)])
    [(1, 6), (8, 10), (15, 18)]
    >>> merge_intervals([(1, 4), (4, 5)])
    [(1, 5)]
    """
    raise NotImplementedError


def total_covered(intervals):
    """Return the total length covered by ``intervals``, counting overlaps once.

    The length of ``(start, end)`` is ``end - start``.

    >>> total_covered([(1, 3), (2, 6), (10, 11)])
    6
    """
    raise NotImplementedError


def gaps(intervals):
    """Return the gaps between the merged intervals, as a list of ``(start, end)``.

    A gap runs from the end of one merged interval to the start of the next.
    Fewer than two merged intervals give ``[]``.

    >>> gaps([(1, 3), (2, 6), (8, 10), (15, 18)])
    [(6, 8), (10, 15)]
    """
    raise NotImplementedError
