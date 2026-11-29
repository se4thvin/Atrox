"""Quotes: the price of a shipment, with a trace of how it was found."""

import datetime
from dataclasses import dataclass, field
from decimal import Decimal

from shipcalc import calendar, rates, surcharges, weights, zones
from shipcalc.money import fmt, round_money


@dataclass
class Quote:
    """The price of one shipment.

    Attributes:
        total: The total price in euros.
        lines: The priced items, ``(description, amount)``.
        trace: How the price was found, one line per step.
    """

    total: Decimal = Decimal("0")
    lines: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    def add(self, description, amount):
        """Add one priced item."""
        self.lines.append((description, amount))
        self.total = round_money(self.total + amount)
        self.trace.append(f"  + {description}: {fmt(amount)} (running {fmt(self.total)})")


def quote(shipment):
    """Price ``shipment`` (a dict as in ``scenarios/*.json``) and return a :class:`Quote`."""
    result = Quote()
    mode = shipment["mode"]
    zone = zones.zone_for(shipment["postcode"])
    remote = zones.is_remote(shipment["postcode"])
    result.trace.append(f"  destination {zones.describe(shipment['postcode'])}")
    requested = datetime.date.fromisoformat(shipment["pickup"])
    result.trace.append(f"  {calendar.describe(requested)}")
    for parcel in shipment["parcels"]:
        ref = parcel["ref"]
        volumetric = weights.volumetric_kg(parcel, mode)
        chargeable = weights.chargeable_kg(parcel, mode)
        result.trace.append(
            f"  parcel {ref}: {parcel['length_cm']}x{parcel['width_cm']}x{parcel['height_cm']} cm,"
            f" {parcel['weight_kg']} kg actual, {volumetric:.2f} kg volumetric ({mode}),"
            f" {chargeable} kg chargeable"
        )
        base = rates.base_rate(zone, chargeable, mode)
        result.add(f"base rate {ref} ({zone}, {chargeable} kg, {mode})", base)
        for name, amount in surcharges.parcel_surcharges(parcel, base, mode):
            result.add(f"{name} {ref}", amount)
        for name, amount in surcharges.shipment_surcharges(shipment, remote, calendar.pickup_day(requested)):
            result.add(name, amount)
    return result


# --- shipment records ------------------------------------------------------------------
#
# The helpers below handle the shipment records that the operations team exports
# from the carrier portal. They do not take part in pricing.

QUOTE_RECORD_FIELDS = ('batch', 'customer', 'depot', 'channel', 'reference', 'weight_class', 'contact')
QUOTE_STATES = ('in_transit', 'booked', 'cancelled', 'collected', 'returned', 'draft')


def shipment_reference(number):
    """Return the reference of shipment ``number``: ``QUO-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a shipment number: {number!r}")
    return f"QUO-{number:06d}"


def parse_shipment_reference(text):
    """Return the number in a shipment reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "QUO" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a shipment reference: {text!r}")
    return int(tail)


def parse_shipment_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(QUOTE_RECORD_FIELDS):
        raise ValueError(f"expected {len(QUOTE_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(QUOTE_RECORD_FIELDS, parts))


def render_shipment_record(record):
    """Render a record as an exported line; the inverse of ``parse_shipment_record``."""
    return ";".join(str(record.get(name, "")) for name in QUOTE_RECORD_FIELDS)


def can_move_in_transit_to_booked(record):
    """Whether a shipment record in state ``in_transit`` may move on to ``booked``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "in_transit":
        return False
    if not record.get("customer"):
        return False
    return "booked" != "held" or bool(record.get("note"))


def can_move_booked_to_cancelled(record):
    """Whether a shipment record in state ``booked`` may move on to ``cancelled``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "booked":
        return False
    if not record.get("customer"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def can_move_cancelled_to_collected(record):
    """Whether a shipment record in state ``cancelled`` may move on to ``collected``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("customer"):
        return False
    return "collected" != "held" or bool(record.get("note"))


def can_move_collected_to_returned(record):
    """Whether a shipment record in state ``collected`` may move on to ``returned``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "collected":
        return False
    if not record.get("customer"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_draft(record):
    """Whether a shipment record in state ``returned`` may move on to ``draft``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("customer"):
        return False
    return "draft" != "held" or bool(record.get("note"))


def group_shipment_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_shipment_states(records):
    """Return ``{state: count}`` over ``records``, in the order of QUOTE_STATES."""
    counts = {state: 0 for state in QUOTE_STATES}
    for record in records:
        if record.get("status") in counts:
            counts[record["status"]] += 1
    return counts


def validate_shipment_batch(records):
    """Return the problems of a batch of records: bad references, duplicates, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            parse_shipment_reference(record.get("batch", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["batch"] in seen:
            problems.append(f"record {number}: duplicate {record['batch']}")
        seen.add(record["batch"])
        if record.get("status") not in QUOTE_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_shipment_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def shipment_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in QUOTE_RECORD_FIELDS)


def summarise_shipment_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_shipment_states(records)
    lines = [f"{len(records)} shipment record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
