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


# --- parcel records ------------------------------------------------------------------
#
# The helpers below handle the parcel records that the operations team exports
# from the carrier portal. They do not take part in pricing.

ZONES_RECORD_FIELDS = ('status', 'channel', 'route', 'created', 'depot', 'weight_class', 'reference')
ZONES_STATES = ('delivered', 'draft', 'cancelled', 'in_transit', 'held', 'collected')


def parcel_reference(number):
    """Return the reference of parcel ``number``: ``ZON-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a parcel number: {number!r}")
    return f"ZON-{number:06d}"


def parse_parcel_reference(text):
    """Return the number in a parcel reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "ZON" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a parcel reference: {text!r}")
    return int(tail)


def parse_parcel_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(ZONES_RECORD_FIELDS):
        raise ValueError(f"expected {len(ZONES_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(ZONES_RECORD_FIELDS, parts))


def render_parcel_record(record):
    """Render a record as an exported line; the inverse of ``parse_parcel_record``."""
    return ";".join(str(record.get(name, "")) for name in ZONES_RECORD_FIELDS)


def can_move_delivered_to_draft(record):
    """Whether a parcel record in state ``delivered`` may move on to ``draft``.

    Records without a channel cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("channel"):
        return False
    return "draft" != "held" or bool(record.get("note"))


def can_move_draft_to_cancelled(record):
    """Whether a parcel record in state ``draft`` may move on to ``cancelled``.

    Records without a channel cannot move; held records need a note first.
    """
    if record.get("status") != "draft":
        return False
    if not record.get("channel"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def can_move_cancelled_to_in_transit(record):
    """Whether a parcel record in state ``cancelled`` may move on to ``in_transit``.

    Records without a channel cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("channel"):
        return False
    return "in_transit" != "held" or bool(record.get("note"))


def can_move_in_transit_to_held(record):
    """Whether a parcel record in state ``in_transit`` may move on to ``held``.

    Records without a channel cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("channel"):
        return False
    return "held" != "held" or bool(record.get("note"))


def can_move_held_to_collected(record):
    """Whether a parcel record in state ``held`` may move on to ``collected``.

    Records without a channel cannot move; held records need a note first.
    """
    if record.get("status") != "held":
        return False
    if not record.get("channel"):
        return False
    return "collected" != "held" or bool(record.get("note"))


def group_parcel_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_parcel_states(records):
    """Return ``{state: count}`` over ``records``, in the order of ZONES_STATES."""
    counts = {state: 0 for state in ZONES_STATES}
    for record in records:
        if record.get("status") in counts:
            counts[record["status"]] += 1
    return counts


def validate_parcel_batch(records):
    """Return the problems of a batch of records: bad references, duplicates, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            parse_parcel_reference(record.get("status", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["status"] in seen:
            problems.append(f"record {number}: duplicate {record['status']}")
        seen.add(record["status"])
        if record.get("status") not in ZONES_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_parcel_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def parcel_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in ZONES_RECORD_FIELDS)


def summarise_parcel_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_parcel_states(records)
    lines = [f"{len(records)} parcel record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
