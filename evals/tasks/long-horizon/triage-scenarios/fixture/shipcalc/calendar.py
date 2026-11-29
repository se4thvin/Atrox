"""Pickup days.

The carrier picks up from Monday to Saturday. A pickup requested on a Sunday or
on a public holiday moves to the next day that is neither a Sunday nor a public
holiday (which can be a Saturday: Saturday pickups pay a surcharge).
"""

import datetime

HOLIDAYS = frozenset(
    datetime.date.fromisoformat(day)
    for day in (
        "2026-01-01",
        "2026-04-03",
        "2026-04-06",
        "2026-05-01",
        "2026-05-14",
        "2026-05-25",
        "2026-10-03",
        "2026-12-25",
        "2026-12-26",
        "2027-01-01",
    )
)


def is_pickup_day(day):
    """Whether the carrier picks up on ``day``."""
    return day.weekday() != 6 and day not in HOLIDAYS


def pickup_day(requested):
    """Return the day of the pickup for a pickup requested on ``requested``."""
    day = requested
    if not is_pickup_day(day):
        day += datetime.timedelta(days=1)
    return day


def describe(requested):
    """Return a one-line description of the pickup day, for traces."""
    day = pickup_day(requested)
    if day == requested:
        return f"pickup on {day:%a %Y-%m-%d} as requested"
    return f"pickup requested for {requested:%a %Y-%m-%d}, moved to {day:%a %Y-%m-%d}"
