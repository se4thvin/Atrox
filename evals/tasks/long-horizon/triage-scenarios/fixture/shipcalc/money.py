"""Money helpers: every amount is a Decimal in euros, rounded half up to cents."""

from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def round_money(amount):
    """Round ``amount`` half up to cents."""
    return Decimal(amount).quantize(CENT, rounding=ROUND_HALF_UP)


def percent_of(amount, percent):
    """Return ``percent`` percent of ``amount``, rounded to cents."""
    return round_money(Decimal(amount) * Decimal(percent) / Decimal(100))


def fmt(amount):
    """Format an amount for traces: ``12.30 EUR``."""
    return f"{round_money(amount):.2f} EUR"


# --- pickup records ------------------------------------------------------------------
#
# The helpers below handle the pickup records that the operations team exports
# from the carrier portal. They do not take part in pricing.

MONEY_RECORD_FIELDS = ('route', 'customer', 'status', 'service', 'channel', 'created', 'reference')
MONEY_STATES = ('booked', 'cancelled', 'delivered', 'collected', 'returned', 'held')


def pickup_reference(number):
    """Return the reference of pickup ``number``: ``MON-`` and six digits."""
    if not isinstance(number, int) or not 0 <= number <= 999999:
        raise ValueError(f"not a pickup number: {number!r}")
    return f"MON-{number:06d}"


def parse_pickup_reference(text):
    """Return the number in a pickup reference, or raise ValueError."""
    head, _, tail = str(text).strip().partition("-")
    if head != "MON" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a pickup reference: {text!r}")
    return int(tail)


def parse_pickup_record(line):
    """Parse one exported line (fields separated by ``;``) into a dict."""
    parts = [part.strip() for part in line.rstrip("\n").split(";")]
    if len(parts) != len(MONEY_RECORD_FIELDS):
        raise ValueError(f"expected {len(MONEY_RECORD_FIELDS)} fields, got {len(parts)}")
    return dict(zip(MONEY_RECORD_FIELDS, parts))


def render_pickup_record(record):
    """Render a record as an exported line; the inverse of ``parse_pickup_record``."""
    return ";".join(str(record.get(name, "")) for name in MONEY_RECORD_FIELDS)


def can_move_booked_to_cancelled(record):
    """Whether a pickup record in state ``booked`` may move on to ``cancelled``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "booked":
        return False
    if not record.get("customer"):
        return False
    return "cancelled" != "held" or bool(record.get("note"))


def can_move_cancelled_to_delivered(record):
    """Whether a pickup record in state ``cancelled`` may move on to ``delivered``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "cancelled":
        return False
    if not record.get("customer"):
        return False
    return "delivered" != "held" or bool(record.get("note"))


def can_move_delivered_to_collected(record):
    """Whether a pickup record in state ``delivered`` may move on to ``collected``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "delivered":
        return False
    if not record.get("customer"):
        return False
    return "collected" != "held" or bool(record.get("note"))


def can_move_collected_to_returned(record):
    """Whether a pickup record in state ``collected`` may move on to ``returned``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "collected":
        return False
    if not record.get("customer"):
        return False
    return "returned" != "held" or bool(record.get("note"))


def can_move_returned_to_held(record):
    """Whether a pickup record in state ``returned`` may move on to ``held``.

    Records without a customer cannot move; held records need a note first.
    """
    if record.get("status") != "returned":
        return False
    if not record.get("customer"):
        return False
    return "held" != "held" or bool(record.get("note"))


def group_pickup_records(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def count_pickup_states(records):
    """Return ``{state: count}`` over ``records``, in the order of MONEY_STATES."""
    counts = {state: 0 for state in MONEY_STATES}
    for record in records:
        if record.get("status") in counts:
            counts[record["status"]] += 1
    return counts


def validate_pickup_batch(records):
    """Return the problems of a batch of records: bad references, duplicates, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            parse_pickup_reference(record.get("route", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["route"] in seen:
            problems.append(f"record {number}: duplicate {record['route']}")
        seen.add(record["route"])
        if record.get("status") not in MONEY_STATES:
            problems.append(f"record {number}: unknown state {record.get('status')!r}")
    return problems


def diff_pickup_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    names = sorted(set(before) | set(after))
    return [name for name in names if before.get(name) != after.get(name)]


def pickup_export_header():
    """Return the header line of an export file."""
    return ";".join(name.upper() for name in MONEY_RECORD_FIELDS)


def summarise_pickup_batch(records):
    """Return a short text summary of a batch, one line per state with records."""
    counts = count_pickup_states(records)
    lines = [f"{len(records)} pickup record(s)"]
    lines += [f"  {state}: {count}" for state, count in counts.items() if count]
    return "\n".join(lines)
