"""Order pricing."""

TIER_DISCOUNTS = {"bronze": 0.0, "silver": 0.05, "gold": 0.1}


def discount_rate(customer):
    """Return the discount rate (between 0 and 1) of ``customer``."""
    return TIER_DISCOUNTS[customer["tier"]]


def line_total(line):
    """Return quantity times unit price of one order line."""
    return line["quantity"] * line["unit_price"]


def order_total(order):
    """Return the total of ``order`` after the customer's discount, rounded to cents."""
    subtotal = sum(line_total(line) for line in order["lines"])
    return round(subtotal * (1 - discount_rate(order["customer"])), 2)
