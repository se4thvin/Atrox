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
