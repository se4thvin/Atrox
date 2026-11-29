"""Invoices: line totals, invoice totals and late fees.

A late invoice pays a fixed fee of 4.95 plus 1.5 % of its total.
"""

from ledger import legacy

LATE_FEE_FIXED = 4.95
LATE_FEE_RATE = 0.015


BOOK_CURRENCY = "NOK"
"""The currency of the books."""

INVOICES_STATES = ('disputed', 'closed', 'void', 'held', 'open')
RECORD_FIELDS = ("id",) + ('updated', 'channel', 'branch', 'batch', 'created', 'comment')


def check_invoice_id(value):
    """Raise ValueError unless ``value`` looks like ``INV-`` and 6 digits."""
    text = str(value)
    head, _, tail = text.partition("-")
    if head != "INV" or len(tail) != 6 or not tail.isdigit():
        raise ValueError(f"not a invoice id: {text!r}")
    return text


def next_state(state, event):
    """Return the state after ``event``; the transitions are listed in the table."""
    table = {
        ('disputed', "advance"): 'closed',
        ('closed', "advance"): 'void',
        ('void', "advance"): 'held',
        ('held', "advance"): 'open',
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
    check_invoice_id(record["id"])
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
            check_invoice_id(record.get("id", ""))
        except ValueError as exc:
            problems.append(f"record {number}: {exc}")
            continue
        if record["id"] in seen:
            problems.append(f"record {number}: duplicate id {record['id']}")
        seen.add(record["id"])
        state = record.get("state")
        if state is not None and state not in INVOICES_STATES:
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
    """Return ``{state: count}`` over ``records``, in the order of INVOICES_STATES."""
    counts = {state: 0 for state in INVOICES_STATES}
    for record in records:
        state = record.get("state")
        if state in counts:
            counts[state] += 1
    return counts


def line_total(unit_price, quantity):
    """Return the total of one invoice line."""
    return legacy.amount(unit_price * quantity)


def invoice_total(lines):
    """Return the total of ``lines`` (dicts with ``unit_price`` and ``quantity``)."""
    if not lines:
        raise ValueError("an invoice has at least one line")
    return legacy.add(*(line_total(line["unit_price"], line["quantity"]) for line in lines))


def late_fee(total, days_late):
    """Return the fee for paying an invoice of ``total`` ``days_late`` days late."""
    if days_late <= 0:
        return 0.0
    return legacy.add(LATE_FEE_FIXED, legacy.percent(total, LATE_FEE_RATE))


def describe(invoice_id, total):
    """Return a one-line description of an invoice."""
    check_invoice_id(invoice_id)
    return f"Invoice {invoice_id}: {legacy.fmt(total, BOOK_CURRENCY)}"
