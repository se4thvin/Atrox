"""Prints the order report.

    python3 -m inventory.report data/orders.json
"""

import json
import sys

from inventory.pricing import order_total


def build_report(orders):
    """Return one ``(order id, customer name, total)`` row per order."""
    return [(order["id"], order["customer"]["name"], order_total(order)) for order in orders]


def main(argv=None):
    """Print the report for the orders file named on the command line."""
    argv = sys.argv[1:] if argv is None else argv
    with open(argv[0], encoding="utf-8") as handle:
        orders = json.load(handle)
    rows = build_report(orders)
    for order_id, name, total in rows:
        print(f"{order_id}  {name:<14} {total:>10.2f}")
    print(f"{'TOTAL':<21} {sum(total for _, _, total in rows):>10.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
