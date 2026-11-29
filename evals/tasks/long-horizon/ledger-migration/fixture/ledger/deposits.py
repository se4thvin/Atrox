"""Term deposits: interest for a number of days, value at maturity, early withdrawal.

Interest is simple interest on a 365-day year. Withdrawing early costs 0.5 % of the amount.
"""

from ledger import legacy

EARLY_WITHDRAWAL_RATE = 0.005


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

DEPOSITS_STATES = ('pending', 'settled', 'disputed', 'draft', 'reopened')
RECORD_FIELDS = ("id",) + ('updated', 'owner', 'channel', 'comment', 'region', 'source')


def check_deposit_id(value):
    """Raise ValueError unless ``value`` looks like ``DEP-`` and 6 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "DEP" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a deposit id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('pending', "advance"): 'settled',
        ('settled', "advance"): 'disputed',
        ('disputed', "advance"): 'draft',
        ('draft', "advance"): 'reopened',
        ('reopened', "reopen"): 'pending',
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
    check_deposit_id(record["id"])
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
            check_deposit_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in DEPOSITS_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of DEPOSITS_STATES."""
    counts = {state: 0 for state in DEPOSITS_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def deposit_interest(amount, annual_rate, days):
    """Return the interest on ``amount`` for ``days`` days."""
    return legacy.percent(amount, annual_rate * days / 365)


def maturity_value(amount, annual_rate, days):
    """Return what the deposit is worth at maturity."""
    return legacy.add(amount, deposit_interest(amount, annual_rate, days))


def early_withdrawal_fee(amount):
    """Return the fee for withdrawing ``amount`` before maturity."""
    return legacy.percent(amount, EARLY_WITHDRAWAL_RATE)


def certificate_line(deposit_id, value):
    """Return the deposit certificate's value line."""
    check_deposit_id(deposit_id)
    return f"deposit {deposit_id} matures at {legacy.fmt(value, BOOK_CURRENCY)}"
