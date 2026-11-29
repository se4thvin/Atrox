"""Base rates: the price of carrying one parcel, before surcharges.

The rate depends on the zone and on the chargeable weight band. Above the
largest band, every started 5 kg costs the zone's per-5-kg price on top of the
largest band's rate. Air transport costs the road rate times the zone's air
factor.
"""

import math
from decimal import Decimal

from shipcalc.money import round_money

# Upper end of each band in kg (inclusive) -> price per zone, in euros.
BANDS = (
    (Decimal("2"), {"Z1": "4.90", "Z2": "5.60", "Z3": "6.40", "Z4": "7.10", "Z5": "8.30", "Z6": "9.90"}),
    (Decimal("5"), {"Z1": "6.20", "Z2": "7.10", "Z3": "8.20", "Z4": "9.00", "Z5": "10.60", "Z6": "12.40"}),
    (Decimal("10"), {"Z1": "8.90", "Z2": "10.20", "Z3": "11.70", "Z4": "12.90", "Z5": "15.10", "Z6": "17.80"}),
    (Decimal("20"), {"Z1": "13.50", "Z2": "15.40", "Z3": "17.60", "Z4": "19.50", "Z5": "22.80", "Z6": "26.90"}),
    (Decimal("31.5"), {"Z1": "18.90", "Z2": "21.60", "Z3": "24.70", "Z4": "27.30", "Z5": "31.90", "Z6": "37.60"}),
)
PER_5_KG_ABOVE = {"Z1": "3.10", "Z2": "3.50", "Z3": "4.00", "Z4": "4.40", "Z5": "5.20", "Z6": "6.10"}
AIR_FACTOR = {"Z1": "1.00", "Z2": "1.35", "Z3": "1.50", "Z4": "1.60", "Z5": "1.85", "Z6": "2.10"}


def band_for(kg):
    """Return the index of the weight band for ``kg``, or ``None`` above the last band."""
    for index, (upper, _) in enumerate(BANDS):
        if kg < upper:
            return index
    return None


def road_rate(zone, kg):
    """Return the road rate for one parcel of chargeable weight ``kg`` in ``zone``."""
    index = band_for(kg)
    if index is not None:
        return Decimal(BANDS[index][1][zone])
    top, prices = BANDS[-1]
    extra = kg - top
    started = int(extra / Decimal(5))
    return Decimal(prices[zone]) + started * Decimal(PER_5_KG_ABOVE[zone])


def base_rate(zone, kg, mode):
    """Return the base rate of one parcel (a Decimal rounded to cents)."""
    rate = road_rate(zone, kg)
    if mode == "air":
        rate = rate * Decimal(AIR_FACTOR[zone])
    elif mode != "road":
        raise ValueError(f"unknown transport mode {mode!r}")
    return round_money(rate)


# --- depot records ------------------------------------------------------------------
#
# The helpers below handle the depot records that the operations team exports
# from the carrier portal. They do not take part in pricing.

RATES_RECORD_FIELDS = ('reference', 'route', 'batch', 'channel', 'note', 'weight_class', 'status')
RATES_STATES = ('in_transit', 'returned', 'draft', 'delivered', 'cancelled', 'held')


def depot_reference(number):
    """Return the reference of depot ``number``: ``RAT-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a depot number: {number!r}")
    return f"RAT-{number:06d}"


def parse_depot_reference(text):
    """Return the number in a depot reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "RAT" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a depot reference: {text!r}")
    return int(tail)


def parse_depot_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(RATES_RECORD_FIELDS):
        raise ValueError(f"expected {len(RATES_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(RATES_RECORD_FIELDS, parts))


def render_depot_record(record):
    """Render a record as an exported line; the inverse of ``parse_depot_record``."""
    return ";".join(str(record.get(name, "")) for name in RATES_RECORD_FIELDS)


def can_move_in_transit_to_returned(record):
    """Whether a depot record in state ``in_transit`` may move on to ``returned``.

    Records without a route cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("route"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_draft(record):
    """Whether a depot record in state ``returned`` may move on to ``draft``.

    Records without a route cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("route"):
        return False
    return "draft" != "held" or bool(record.get("note"))


def can_move_draft_to_delivered(record):
    """Whether a depot record in state ``draft`` may move on to ``delivered``.

    Records without a route cannot move; held records need a note first.
    """
    if record.get("status") != "draft":
        return False
    if not record.get("route"):
        return False
    return "delivered" != "held" or bool(record.get("note"))


def can_move_delivered_to_cancelled(record):
    """Whether a depot record in state ``delivered`` may move on to ``cancelled``.

    Records without a route cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("route"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def can_move_cancelled_to_held(record):
    """Whether a depot record in state ``cancelled`` may move on to ``held``.

    Records without a route cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("route"):
        return False
    return "held" != "held" or bool(record.get("note"))


def group_depot_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_depot_states(records):
    """Return ``{state: count}`` over ``records``, in the order of RATES_STATES."""
    counts = {state: 0 for state in RATES_STATES}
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
            parse_depot_reference(record.get("reference", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["reference"] in seen:
            problems.append(f"record {number}: duplicate {record['reference']}")
        seen.add(record["reference"])
        if record.get("status") not in RATES_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_depot_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def depot_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in RATES_RECORD_FIELDS)


def summarise_depot_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_depot_states(records)
    lines = [f"{len(records)} depot record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
