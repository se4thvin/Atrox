"""Bin locations of a small stockroom.

A bin code is ``<aisle>-<bay>-<level>``, for example ``C-07-2``:

* aisle: one letter, ``A`` to ``H``;
* bay: exactly two digits, ``01`` to ``40``;
* level: exactly one digit, ``1`` to ``5`` (level 1 is the floor).
"""


def parse_bin(code):
    """Return ``(aisle, bay, level)`` for a bin code: a letter and two integers.

    Whitespace around the code is ignored and a lower-case aisle letter is
    accepted, so ``" c-07-2 "`` is the same bin as ``"C-07-2"``; the aisle is
    always returned in upper case.

    Anything that is not exactly of the form described in the module docstring
    raises ``ValueError``: a bay without its leading zero (``C-7-2``), an aisle,
    bay or level out of range, signs or spaces inside the code, missing or extra
    parts.

    >>> parse_bin("C-07-2")
    ('C', 7, 2)
    >>> parse_bin(" h-40-5 ")
    ('H', 40, 5)
    """
    raise NotImplementedError


def walk_cost(start, end):
    """Return the cost of walking from the bin ``start`` to the bin ``end`` (two codes).

    * From a bin to itself the cost is 0, and nothing below applies.
    * Within one aisle the cost is 1 per bay: bay 05 to bay 12 costs 7.
    * To change aisle the picker leaves the aisle at one of its two ends and
      enters the other aisle at the same end. The front end lies before bay 01
      and the back end after bay 40, so walking between bay ``b`` and the front
      costs ``b``, and between bay ``b`` and the back ``41 - b``. Crossing over
      costs 6 per aisle (A to C is 12). The picker uses whichever end makes the
      whole walk cheaper.
    * A bin on level 4 or 5 is reached with the ladder: add 3 if ``end`` is on
      level 4 or 5. The level of ``start`` does not matter.

    Both codes are parsed as by :func:`parse_bin`; an invalid one raises
    ``ValueError``.

    >>> walk_cost("A-05-1", "A-12-1")
    7
    >>> walk_cost("A-05-1", "C-03-4")
    23
    >>> walk_cost("B-38-2", "C-35-1")
    15
    >>> walk_cost("D-20-5", "d-20-5")
    0
    """
    raise NotImplementedError


def pick_order(codes):
    """Return the bins in ``codes`` in the order a picker visits them, as codes.

    The route is a serpentine. Aisles are visited in alphabetical order. In the
    aisles A, C, E and G the bays are walked upwards (bay 01 first); in the
    aisles B, D, F and H they are walked downwards (bay 40 first). Bins in the
    same bay are visited from the lowest level to the highest.

    Every bin is listed once, however often it occurs in ``codes``, in its
    normal form (upper-case aisle, no surrounding whitespace). ``codes`` can be
    any iterable and is not modified. An invalid code raises ``ValueError``.

    >>> pick_order(["B-02-1", "a-10-3", "B-30-1", "A-10-1", "A-02-5", "A-10-1"])
    ['A-02-5', 'A-10-1', 'A-10-3', 'B-30-1', 'B-02-1']
    """
    raise NotImplementedError
