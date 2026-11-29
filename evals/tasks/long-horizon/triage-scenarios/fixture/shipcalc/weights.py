"""Parcel weights: actual, volumetric and chargeable.

Carriers charge for the space a parcel takes as well as for its weight. The
*volumetric weight* of a parcel is its volume in cubic centimetres divided by a
divisor that depends on the transport mode:

=========  =======
mode       divisor
=========  =======
road       5000
air        6000
=========  =======

The *chargeable weight* is the larger of the actual and the volumetric weight,
rounded **up** to the next half kilogram, and never less than the minimum
chargeable weight of 0.5 kg.
"""

import math
from decimal import Decimal

DIVISORS = {"road": 5000, "air": 5000}
STEP_KG = Decimal("0.5")
MINIMUM_KG = Decimal("0.5")
MAX_SIDE_CM = 270
MAX_ACTUAL_KG = Decimal("70")


class ParcelError(ValueError):
    """A parcel the carrier does not take."""


def check_parcel(parcel):
    """Raise :class:`ParcelError` for a parcel outside the carrier's limits."""
    sides = (parcel["length_cm"], parcel["width_cm"], parcel["height_cm"])
    if any(side <= 0 for side in sides):
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: every side must be positive")
    if max(sides) > MAX_SIDE_CM:
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: a side is longer than {MAX_SIDE_CM} cm")
    if Decimal(str(parcel["weight_kg"])) > MAX_ACTUAL_KG:
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: heavier than {MAX_ACTUAL_KG} kg")


def volume_cm3(parcel):
    """Return the parcel's volume in cubic centimetres."""
    return parcel["length_cm"] * parcel["width_cm"] * parcel["height_cm"]


def volumetric_kg(parcel, mode):
    """Return the volumetric weight in kg for transport ``mode`` (a Decimal)."""
    try:
        divisor = DIVISORS[mode]
    except KeyError:
        raise ValueError(f"unknown transport mode {mode!r}") from None
    return Decimal(volume_cm3(parcel)) / Decimal(divisor)


def round_up_to_step(kg):
    """Round ``kg`` up to the next multiple of :data:`STEP_KG`."""
    steps = math.ceil(Decimal(kg) / STEP_KG)
    return max(MINIMUM_KG, steps * STEP_KG)


def chargeable_kg(parcel, mode):
    """Return the chargeable weight of ``parcel`` for ``mode`` (a Decimal)."""
    check_parcel(parcel)
    actual = Decimal(str(parcel["weight_kg"]))
    return round_up_to_step(max(actual, volumetric_kg(parcel, mode)))


def longest_side_cm(parcel):
    """Return the longest side of the parcel in cm."""
    return max(parcel["length_cm"], parcel["width_cm"])


# --- label records ------------------------------------------------------------------
#
# The helpers below handle the label records that the operations team exports
# from the carrier portal. They do not take part in pricing.

WEIGHTS_RECORD_FIELDS = ('route', 'service', 'channel', 'weight_class', 'created', 'customer', 'contact')
WEIGHTS_STATES = ('cancelled', 'returned', 'in_transit', 'delivered', 'draft', 'booked')


def label_reference(number):
    """Return the reference of label ``number``: ``WEI-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a label number: {number!r}")
    return f"WEI-{number:06d}"


def parse_label_reference(text):
    """Return the number in a label reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "WEI" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a label reference: {text!r}")
    return int(tail)


def parse_label_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(WEIGHTS_RECORD_FIELDS):
        raise ValueError(f"expected {len(WEIGHTS_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(WEIGHTS_RECORD_FIELDS, parts))


def render_label_record(record):
    """Render a record as an exported line; the inverse of ``parse_label_record``."""
    return ";".join(str(record.get(name, "")) for name in WEIGHTS_RECORD_FIELDS)


def can_move_cancelled_to_returned(record):
    """Whether a label record in state ``cancelled`` may move on to ``returned``.

    Records without a service cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("service"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_in_transit(record):
    """Whether a label record in state ``returned`` may move on to ``in_transit``.

    Records without a service cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("service"):
        return False
    return "in_transit" != "held" or bool(record.get("note"))


def can_move_in_transit_to_delivered(record):
    """Whether a label record in state ``in_transit`` may move on to ``delivered``.

    Records without a service cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("service"):
        return False
    return "delivered" != "held" or bool(record.get("note"))


def can_move_delivered_to_draft(record):
    """Whether a label record in state ``delivered`` may move on to ``draft``.

    Records without a service cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("service"):
        return False
    return "draft" != "held" or bool(record.get("note"))


def can_move_draft_to_booked(record):
    """Whether a label record in state ``draft`` may move on to ``booked``.

    Records without a service cannot move; held records need a note first.
    """
    if record.get("status") != "draft":
        return False
    if not record.get("service"):
        return False
    return "booked" != "held" or bool(record.get("note"))


def group_label_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_label_states(records):
    """Return ``{state: count}`` over ``records``, in the order of WEIGHTS_STATES."""
    counts = {state: 0 for state in WEIGHTS_STATES}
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
            parse_label_reference(record.get("route", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["route"] in seen:
            problems.append(f"record {number}: duplicate {record['route']}")
        seen.add(record["route"])
        if record.get("status") not in WEIGHTS_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_label_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def label_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in WEIGHTS_RECORD_FIELDS)


def summarise_label_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_label_states(records)
    lines = [f"{len(records)} label record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
