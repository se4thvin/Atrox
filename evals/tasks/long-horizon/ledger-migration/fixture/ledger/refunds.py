"""Refunds: how much of a purchase is refunded, and how it goes back to the cards used.

Full refund within 14 days, half up to 30 days, nothing later. Returned goods pay a
restocking fee of 10 %, at least 2.50.
"""

from ledger import legacy

FULL_DAYS = 14
HALF_DAYS = 30
RESTOCKING_RATE = 0.10
RESTOCKING_MINIMUM = 2.50


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

REFUNDS_STATES = ('settled', 'void', 'draft', 'disputed', 'archived')
RECORD_FIELDS = ("id",) + ('branch', 'source', 'region', 'created', 'channel', 'updated')


def check_order_id(value):
    """Raise ValueError unless ``value`` looks like ``ORD-`` and 8 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "ORD" or len(tail) != 8 or not tail.isdigit():
        raise ValueError(f"not a order id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('settled', "advance"): 'void',
        ('void', "advance"): 'draft',
        ('draft', "advance"): 'disputed',
        ('disputed', "advance"): 'archived',
        ('archived', "reopen"): 'settled',
    }
    try:
        return table[(state, event)]
    except KeyError:
        raise ValueError(f"{event!r} is not allowed in state {state!r}") from None


def parse_record(line):
    """Parse one exported line (fields separated by ``|``) into a dict."""
    parts = [part.strip() for part in line.split("|")]
    if len(parts) != len(RECORD_FIELDS):
        raise ValueError(f"expected {len(RECORD_FIELDS)} fields, got {len(parts)}")
    record = dict(zip(RECORD_FIELDS, parts))
    check_order_id(record["id"])
    return record


def render_record(record):
    """Render a record as an exported line; the inverse of ``parse_record``."""
    return " | ".join(str(record.get(field, "")) for field in RECORD_FIELDS)


def group_by(records, field):
    """Group records by the value of ``field``, keeping their order."""
    groups = {}
    for record in records:
        groups.setdefault(record.get(field), []).append(record)
    return groups


def validate_batch(records):
    """Return a list of problems in ``records``: bad ids, duplicate ids, unknown states."""
    problems = []
    seen = set()
    for number, record in enumerate(records, 1):
        try:
            check_order_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in REFUNDS_STATES:
            problems.append(f"record {number}: unknown state {state!r}")
    return problems


def diff_records(before, after):
    """Return the fields whose values differ between two versions of a record."""
    fields = sorted(set(before) | set(after))
    return [field for field in fields if before.get(field) != after.get(field)]


def export_header():
    """Return the header line of an export file."""
    return " | ".join(field.upper() for field in RECORD_FIELDS)


def summarise(records):
    """Return ``{state: count}`` over ``records``, in the order of REFUNDS_STATES."""
    counts = {state: 0 for state in REFUNDS_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def refund_amount(paid, days_since_purchase):
    """Return how much of ``paid`` is refunded ``days_since_purchase`` days after the purchase."""
    if days_since_purchase <= FULL_DAYS:
        return legacy.amount(paid)
    if days_since_purchase <= HALF_DAYS:
        return legacy.percent(paid, 0.5)
    return 0.0


def split_refund(refund, cards):
    """Split a refund equally over the ``cards`` cards the purchase was paid with."""
    return legacy.split(refund, cards)


def restocking_fee(refund):
    """Return the restocking fee for returned goods worth ``refund``."""
    return max(legacy.percent(refund, RESTOCKING_RATE), RESTOCKING_MINIMUM)


def refund_note(order_id, refund):
    """Return the note sent with a refund."""
    check_order_id(order_id)
    return f"Refund for {order_id}: {legacy.fmt(refund, BOOK_CURRENCY)}"
