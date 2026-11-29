"""Discounts: percentages, coupons and quantity tiers.

Tiers: 5 % from 10 items, 12 % from 100 items. A coupon never makes a price negative.
"""

from ledger import legacy


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

DISCOUNTS_STATES = ('disputed', 'reopened', 'held', 'settled', 'open')
RECORD_FIELDS = ("id",) + ('reference', 'channel', 'branch', 'updated', 'source', 'created')


def check_coupon_id(value):
    """Raise ValueError unless ``value`` looks like ``CPN-`` and 5 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "CPN" or len(tail) != 5 or not tail.isdigit():
        raise ValueError(f"not a coupon id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('disputed', "advance"): 'reopened',
        ('reopened', "advance"): 'held',
        ('held', "advance"): 'settled',
        ('settled', "advance"): 'open',
        ('open', "reopen"): 'disputed',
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
    check_coupon_id(record["id"])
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
            check_coupon_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in DISCOUNTS_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of DISCOUNTS_STATES."""
    counts = {state: 0 for state in DISCOUNTS_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def apply_percent(price, percent):
    """Return ``price`` minus ``percent`` percent (``percent`` 15 for 15 %)."""
    return legacy.add(price, -legacy.percent(price, percent / 100))


def apply_coupon(price, coupon_value):
    """Return ``price`` minus a coupon worth ``coupon_value``, never below zero."""
    return max(legacy.add(price, -coupon_value), 0.0)


def tier_percent(quantity):
    """Return the tier discount in percent for ``quantity`` items."""
    if quantity >= 100:
        return 12
    if quantity >= 10:
        return 5
    return 0


def tiered_total(unit_price, quantity):
    """Return the total for ``quantity`` items after the tier discount."""
    return apply_percent(legacy.amount(unit_price * quantity), tier_percent(quantity))
