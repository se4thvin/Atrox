"""Payroll: gross and net pay, bonuses.

Hours above 40 in a week are paid at 1.5 times the hourly rate.
"""

from ledger import legacy

REGULAR_HOURS = 40
OVERTIME_FACTOR = 1.5


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

PAYROLL_STATES = ('archived', 'pending', 'disputed', 'draft', 'settled')
RECORD_FIELDS = ("id",) + ('comment', 'updated', 'channel', 'source', 'region', 'batch')


def check_employee_id(value):
    """Raise ValueError unless ``value`` looks like ``EMP-`` and 4 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "EMP" or len(tail) != 4 or not tail.isdigit():
        raise ValueError(f"not a employee id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('archived', "advance"): 'pending',
        ('pending', "advance"): 'disputed',
        ('disputed', "advance"): 'draft',
        ('draft', "advance"): 'settled',
        ('settled', "reopen"): 'archived',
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
    check_employee_id(record["id"])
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
            check_employee_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in PAYROLL_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of PAYROLL_STATES."""
    counts = {state: 0 for state in PAYROLL_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def gross_pay(hourly_rate, hours):
    """Return the gross pay for ``hours`` hours in one week."""
    regular = min(hours, REGULAR_HOURS)
    overtime = max(0, hours - REGULAR_HOURS)
    return legacy.add(legacy.amount(hourly_rate * regular), legacy.amount(hourly_rate * OVERTIME_FACTOR * overtime))


def net_pay(gross, tax_rate):
    """Return the pay after withholding ``tax_rate`` (0.3 for 30 %)."""
    return legacy.add(gross, -legacy.percent(gross, tax_rate))


def split_bonus(bonus, employees):
    """Split a team bonus equally between ``employees`` people."""
    return legacy.split(bonus, employees)


def payslip_line(employee_id, net):
    """Return the payslip's summary line."""
    check_employee_id(employee_id)
    return f"{employee_id} net {legacy.fmt(net, BOOK_CURRENCY)}"
