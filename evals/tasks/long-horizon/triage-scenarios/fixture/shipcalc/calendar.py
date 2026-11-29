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


# --- depot records ------------------------------------------------------------------
#
# The helpers below handle the depot records that the operations team exports
# from the carrier portal. They do not take part in pricing.

CALENDAR_RECORD_FIELDS = ('depot', 'note', 'route', 'weight_class', 'batch', 'service', 'customer')
CALENDAR_STATES = ('delivered', 'returned', 'in_transit', 'booked', 'cancelled', 'collected')


def depot_reference(number):
    """Return the reference of depot ``number``: ``CAL-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a depot number: {number!r}")
    return f"CAL-{number:06d}"


def parse_depot_reference(text):
    """Return the number in a depot reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "CAL" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a depot reference: {text!r}")
    return int(tail)


def parse_depot_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(CALENDAR_RECORD_FIELDS):
        raise ValueError(f"expected {len(CALENDAR_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(CALENDAR_RECORD_FIELDS, parts))


def render_depot_record(record):
    """Render a record as an exported line; the inverse of ``parse_depot_record``."""
    return ";".join(str(record.get(name, "")) for name in CALENDAR_RECORD_FIELDS)


def can_move_delivered_to_returned(record):
    """Whether a depot record in state ``delivered`` may move on to ``returned``.

    Records without a note cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("note"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_in_transit(record):
    """Whether a depot record in state ``returned`` may move on to ``in_transit``.

    Records without a note cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("note"):
        return False
    return "in_transit" != "held" or bool(record.get("note"))


def can_move_in_transit_to_booked(record):
    """Whether a depot record in state ``in_transit`` may move on to ``booked``.

    Records without a note cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("note"):
        return False
    return "booked" != "held" or bool(record.get("note"))


def can_move_booked_to_cancelled(record):
    """Whether a depot record in state ``booked`` may move on to ``cancelled``.

    Records without a note cannot move; held records need a note first.
    """
    if record.get("status") != "booked":
        return False
    if not record.get("note"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def can_move_cancelled_to_collected(record):
    """Whether a depot record in state ``cancelled`` may move on to ``collected``.

    Records without a note cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("note"):
        return False
    return "collected" != "held" or bool(record.get("note"))


def group_depot_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_depot_states(records):
    """Return ``{state: count}`` over ``records``, in the order of CALENDAR_STATES."""
    counts = {state: 0 for state in CALENDAR_STATES}
    for record in records:
        if record.get("status") in counts:
            counts[record["status"]] += 1
    return counts


def validate_depot_batch(records):
    """Return the problems of a batch of records: bad references, duplicates, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            parse_depot_reference(record.get("depot", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["depot"] in seen:
            problems.append(f"record {number}: duplicate {record['depot']}")
        seen.add(record["depot"])
        if record.get("status") not in CALENDAR_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_depot_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def depot_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in CALENDAR_RECORD_FIELDS)


def summarise_depot_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_depot_states(records)
    lines = [f"{len(records)} depot record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
