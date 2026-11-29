"""Quotes: the price of a shipment, with a trace of how it was found."""

import datetime
from dataclasses import dataclass, field
from decimal import Decimal

from shipcalc import calendar, rates, surcharges, weights, zones
from shipcalc.money import fmt, round_money


@dataclass
class Quote:
    """The price of one shipment.

    Attributes:
        total: The total price in euros.
        lines: The priced items, ``(description, amount)``.
        trace: How the price was found, one line per step.
    """

    total: Decimal = Decimal("0")
    lines: list = field(default_factory=list)
    trace: list = field(default_factory=list)

    def add(self, description, amount):
        """Add one priced item."""
        self.lines.append((description, amount))
        self.total = round_money(self.total + amount)
        self.trace.append(f"  + {description}: {fmt(amount)} (running {fmt(self.total)})")


def quote(shipment):
    """Price ``shipment`` (a dict as in ``scenarios/*.json``) and return a :class:`Quote`."""
    result = Quote()
    mode = shipment["mode"]
    zone = zones.zone_for(shipment["postcode"])
    remote = zones.is_remote(shipment["postcode"])
    result.trace.append(f"  destination {zones.describe(shipment['postcode'])}")
    requested = datetime.date.fromisoformat(shipment["pickup"])
    result.trace.append(f"  {calendar.describe(requested)}")
    for parcel in shipment["parcels"]:
        ref = parcel["ref"]
        volumetric = weights.volumetric_kg(parcel, mode)
        chargeable = weights.chargeable_kg(parcel, mode)
        result.trace.append(
            f"  parcel {ref}: {parcel['length_cm']}x{parcel['width_cm']}x{parcel['height_cm']} cm,"
            f" {parcel['weight_kg']} kg actual, {volumetric:.2f} kg volumetric ({mode}),"
            f" {chargeable} kg chargeable"
        )
        base = rates.base_rate(zone, chargeable, mode)
        result.add(f"base rate {ref} ({zone}, {chargeable} kg, {mode})", base)
        for name, amount in surcharges.parcel_surcharges(parcel, base, mode):
            result.add(f"{name} {ref}", amount)
        for name, amount in surcharges.shipment_surcharges(shipment, remote, calendar.pickup_day(requested)):
            result.add(name, amount)
    return result
