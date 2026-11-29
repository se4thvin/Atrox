"""Surcharges on top of the base rates.

Per parcel:

* **oversize**: 8.50 EUR for a parcel whose longest side is more than 120 cm.
* **fuel**: a percentage of the parcel's base rate: 6.5 % by road, 11 % by air.

Per shipment (once, however many parcels it has):

* **remote area**: 12.00 EUR when the destination postcode lies in a remote
  area (``zones.is_remote``).
* **saturday pickup**: 15.00 EUR when the pickup day is a Saturday.
"""

from decimal import Decimal

from shipcalc.money import percent_of
from shipcalc.weights import longest_side_cm

OVERSIZE_SIDE_CM = 120
OVERSIZE_FEE = Decimal("8.50")
FUEL_PERCENT = {"road": Decimal("6.5"), "air": Decimal("11")}
REMOTE_FEE = Decimal("12.00")
SATURDAY_FEE = Decimal("15.00")


def parcel_surcharges(parcel, base, mode):
    """Return the per-parcel surcharges as a list of ``(name, amount)``."""
    found = []
    if longest_side_cm(parcel) >= OVERSIZE_SIDE_CM:
        found.append(("oversize", OVERSIZE_FEE))
    found.append(("fuel", percent_of(base, FUEL_PERCENT[mode])))
    return found


def shipment_surcharges(shipment, remote, pickup_day):
    """Return the per-shipment surcharges as a list of ``(name, amount)``.

    Args:
        shipment: The shipment (its parcels are not looked at).
        remote: Whether the destination is a remote area.
        pickup_day: The pickup date (a ``datetime.date``).
    """
    del shipment
    found = []
    if remote:
        found.append(("remote area", REMOTE_FEE))
    if pickup_day.weekday() == 5:
        found.append(("saturday pickup", SATURDAY_FEE))
    return found
