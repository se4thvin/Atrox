"""Surcharges on top of the base rates.

Per parcel:

* **oversize**: 8.50 EUR for a parcel whose longest side is more than 120 cm.
* **fuel**: a percentage of the parcel's base rate: 6.5 % by road, 11 % by air.

Per shipment (once, however many parcels it has):

* **remote area**: 12.00 EUR when the destination postcode lies in a remote
  area (``zones.is_remote``).
* **saturday pickup**: 15.00 EUR when the pickup day is a Saturday.
"""

from decimal import Decimal

from shipcalc.money import percent_of
from shipcalc.weights import longest_side_cm

OVERSIZE_SIDE_CM = 120
OVERSIZE_FEE = Decimal("8.50")
FUEL_PERCENT = {"road": Decimal("6.5"), "air": Decimal("11")}
REMOTE_FEE = Decimal("12.00")
SATURDAY_FEE = Decimal("15.00")


def parcel_surcharges(parcel, base, mode):
    """Return the per-parcel surcharges as a list of ``(name, amount)``."""
    found = []
    if longest_side_cm(parcel) >= OVERSIZE_SIDE_CM:
        found.append(("oversize", OVERSIZE_FEE))
    found.append(("fuel", percent_of(base, FUEL_PERCENT[mode])))
    return found


def shipment_surcharges(shipment, remote, pickup_day):
    """Return the per-shipment surcharges as a list of ``(name, amount)``.

    Args:
        shipment: The shipment (its parcels are not looked at).
        remote: Whether the destination is a remote area.
        pickup_day: The pickup date (a ``datetime.date``).
    """
    del shipment
    found = []
    if remote:
        found.append(("remote area", REMOTE_FEE))
    if pickup_day.weekday() == 5:
        found.append(("saturday pickup", SATURDAY_FEE))
    return found


# --- label records ------------------------------------------------------------------
#
# The helpers below handle the label records that the operations team exports
# from the carrier portal. They do not take part in pricing.

SURCHARGES_RECORD_FIELDS = ('channel', 'depot', 'weight_class', 'route', 'created', 'service', 'customer')
SURCHARGES_STATES = ('delivered', 'returned', 'booked', 'in_transit', 'held', 'cancelled')


def label_reference(number):
    """Return the reference of label ``number``: ``SUR-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a label number: {number!r}")
    return f"SUR-{number:06d}"


def parse_label_reference(text):
    """Return the number in a label reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "SUR" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a label reference: {text!r}")
    return int(tail)


def parse_label_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(SURCHARGES_RECORD_FIELDS):
        raise ValueError(f"expected {len(SURCHARGES_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(SURCHARGES_RECORD_FIELDS, parts))


def render_label_record(record):
    """Render a record as an exported line; the inverse of ``parse_label_record``."""
    return ";".join(str(record.get(name, "")) for name in SURCHARGES_RECORD_FIELDS)


def can_move_delivered_to_returned(record):
    """Whether a label record in state ``delivered`` may move on to ``returned``.

    Records without a depot cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("depot"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_booked(record):
    """Whether a label record in state ``returned`` may move on to ``booked``.

    Records without a depot cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("depot"):
        return False
    return "booked" != "held" or bool(record.get("note"))


def can_move_booked_to_in_transit(record):
    """Whether a label record in state ``booked`` may move on to ``in_transit``.

    Records without a depot cannot move; held records need a note first.
    """
    if record.get("status") != "booked":
        return False
    if not record.get("depot"):
        return False
    return "in_transit" != "held" or bool(record.get("note"))


def can_move_in_transit_to_held(record):
    """Whether a label record in state ``in_transit`` may move on to ``held``.

    Records without a depot cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("depot"):
        return False
    return "held" != "held" or bool(record.get("note"))


def can_move_held_to_cancelled(record):
    """Whether a label record in state ``held`` may move on to ``cancelled``.

    Records without a depot cannot move; held records need a note first.
    """
    if record.get("status") != "held":
        return False
    if not record.get("depot"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def group_label_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_label_states(records):
    """Return ``{state: count}`` over ``records``, in the order of SURCHARGES_STATES."""
    counts = {state: 0 for state in SURCHARGES_STATES}
    for record in records:
        if record.get("status") in counts:
            counts[record["status"]] += 1
    return counts


def validate_label_batch(records):
    """Return the problems of a batch of records: bad references, duplicates, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            parse_label_reference(record.get("channel", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["channel"] in seen:
            problems.append(f"record {number}: duplicate {record['channel']}")
        seen.add(record["channel"])
        if record.get("status") not in SURCHARGES_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_label_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def label_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in SURCHARGES_RECORD_FIELDS)


def summarise_label_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_label_states(records)
    lines = [f"{len(records)} label record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
