"""Subscriptions: prorating, yearly plans and family plans.

A yearly plan costs ten monthly prices (two months free).
"""

from ledger import legacy


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

SUBSCRIPTIONS_STATES = ('disputed', 'reopened', 'void', 'settled', 'pending')
RECORD_FIELDS = ("id",) + ('created', 'reference', 'owner', 'source', 'region', 'batch')


def check_subscription_id(value):
    """Raise ValueError unless ``value`` looks like ``SUB-`` and 6 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "SUB" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a subscription id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('disputed', "advance"): 'reopened',
        ('reopened', "advance"): 'void',
        ('void', "advance"): 'settled',
        ('settled', "advance"): 'pending',
        ('pending', "reopen"): 'disputed',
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
    check_subscription_id(record["id"])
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
            check_subscription_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in SUBSCRIPTIONS_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of SUBSCRIPTIONS_STATES."""
    counts = {state: 0 for state in SUBSCRIPTIONS_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def prorate(monthly_price, days_used, days_in_month):
    """Return the part of ``monthly_price`` for ``days_used`` of ``days_in_month`` days."""
    return legacy.amount(monthly_price * days_used / days_in_month)


def yearly_price(monthly_price):
    """Return the price of a yearly plan."""
    return legacy.amount(monthly_price * 10)


def split_family(price, members):
    """Split a family plan's price equally between ``members`` members."""
    return legacy.split(price, members)


def renewal_notice(subscription_id, price):
    """Return the renewal notice line."""
    check_subscription_id(subscription_id)
    return f"{subscription_id} renews at {legacy.fmt(price, BOOK_CURRENCY)}"
