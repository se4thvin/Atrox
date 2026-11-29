"""Legacy money helpers: amounts as floats, rounded to two decimals.

Deprecated: being replaced by ``ledger.money.Money`` (see ``MIGRATION.md``).
Floats cannot hold most decimal amounts exactly, ``split`` loses cents, and
``percent`` rounds whatever way the float happens to fall.
"""


def amount(value):
    """Return ``value`` as a float amount rounded to two decimals."""
    return round(float(value), 2)


def add(*values):
    """Return the sum of the amounts, rounded to two decimals."""
    return round(sum(float(value) for value in values), 2)


def percent(value, rate):
    """Return ``value * rate`` rounded to two decimals (``rate`` 0.2 for 20 %)."""
    return round(float(value) * float(rate), 2)


def split(value, parts):
    """Split ``value`` into ``parts`` equal amounts (the remainder is lost)."""
    return [round(float(value) / parts, 2)] * parts


def fmt(value, currency):
    """Return ``NOK 1,234.50``."""
    return f"{currency} {float(value):,.2f}"
