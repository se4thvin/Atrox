"""Delivery zones: which zone a postcode belongs to.

Every zone covers a range of five-digit postcodes, both ends included. The
ranges do not overlap and leave no gaps between 10000 and 99999. A few postcode
ranges are *remote areas* (islands, mountain valleys); shipments to them pay the
remote-area surcharge (see ``surcharges.py``).
"""

import bisect

ZONES = (
    ("Z1", 10000, 19999),
    ("Z2", 20000, 39999),
    ("Z3", 40000, 54999),
    ("Z4", 55000, 69999),
    ("Z5", 70000, 84999),
    ("Z6", 85000, 99999),
)

_LOWS = [low for _, low, _ in ZONES]

REMOTE_AREAS = (
    (18500, 18999),
    (47000, 47499),
    (69000, 69999),
    (98000, 99999),
)


def parse_postcode(text):
    """Return the postcode as an int, or raise ValueError for anything but five digits."""
    text = str(text).strip()
    if len(text) != 5 or not text.isdigit():
        raise ValueError(f"not a postcode: {text!r}")
    return int(text)


def zone_for(postcode):
    """Return the zone name for ``postcode`` (an int or a string of five digits).

    >>> zone_for("39999")
    'Z2'
    >>> zone_for(40000)
    'Z3'
    """
    code = parse_postcode(postcode)
    index = bisect.bisect_right(_LOWS, code) - 1
    if index < 0 or code > ZONES[index][2]:
        raise ValueError(f"postcode {code} is in no zone")
    return ZONES[index][0]


def zone_range(name):
    """Return the ``(low, high)`` postcodes of zone ``name``."""
    for zone, low, high in ZONES:
        if zone == name:
            return low, high
    raise KeyError(name)


def is_remote(postcode):
    """Whether ``postcode`` lies in a remote area (both ends of each range included)."""
    code = parse_postcode(postcode)
    return any(low <= code < high for low, high in REMOTE_AREAS)


def describe(postcode):
    """Return a one-line description of the postcode's zone, for traces."""
    name = zone_for(postcode)
    low, high = zone_range(name)
    remote = " (remote area)" if is_remote(postcode) else ""
    return f"postcode {parse_postcode(postcode):05d} -> {name} [{low}-{high}]{remote}"
