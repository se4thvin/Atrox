"""Interest on loan balances: monthly interest, accrual over months, penalties.
"""

from ledger import legacy

PENALTY_FIXED = 25.0
PENALTY_RATE = 0.02


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

INTEREST_STATES = ('archived', 'pending', 'reopened', 'void', 'held')
RECORD_FIELDS = ("id",) + ('branch', 'reference', 'channel', 'comment', 'created', 'source')


def check_loan_id(value):
    """Raise ValueError unless ``value`` looks like ``LN-`` and 7 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "LN" or len(tail) != 7 or not tail.isdigit():
        raise ValueError(f"not a loan id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('archived', "advance"): 'pending',
        ('pending', "advance"): 'reopened',
        ('reopened', "advance"): 'void',
        ('void', "advance"): 'held',
        ('held', "reopen"): 'archived',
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
    check_loan_id(record["id"])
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
            check_loan_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in INTEREST_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of INTEREST_STATES."""
    counts = {state: 0 for state in INTEREST_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def monthly_interest(balance, annual_rate):
    """Return one month of interest on ``balance`` at ``annual_rate`` (0.05 for 5 %)."""
    return legacy.percent(balance, annual_rate / 12)


def accrue(balance, annual_rate, months):
    """Return the balance after ``months`` months of monthly compounding."""
    for _ in range(months):
        balance = legacy.add(balance, monthly_interest(balance, annual_rate))
    return balance


def penalty(balance):
    """Return the penalty for a missed payment: 25.00 plus 2 % of the balance."""
    return legacy.add(PENALTY_FIXED, legacy.percent(balance, PENALTY_RATE))


def statement_line(loan_id, balance):
    """Return the loan statement's summary line."""
    check_loan_id(loan_id)
    return f"loan {loan_id}: {legacy.fmt(balance, BOOK_CURRENCY)}"
