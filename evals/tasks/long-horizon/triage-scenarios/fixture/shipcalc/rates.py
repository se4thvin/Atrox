"""Base rates: the price of carrying one parcel, before surcharges.

The rate depends on the zone and on the chargeable weight band. Above the
largest band, every started 5 kg costs the zone's per-5-kg price on top of the
largest band's rate. Air transport costs the road rate times the zone's air
factor.
"""

import math
from decimal import Decimal

from shipcalc.money import round_money

# Upper end of each band in kg (inclusive) -> price per zone, in euros.
BANDS = (
    (Decimal("2"), {"Z1": "4.90", "Z2": "5.60", "Z3": "6.40", "Z4": "7.10", "Z5": "8.30", "Z6": "9.90"}),
    (Decimal("5"), {"Z1": "6.20", "Z2": "7.10", "Z3": "8.20", "Z4": "9.00", "Z5": "10.60", "Z6": "12.40"}),
    (Decimal("10"), {"Z1": "8.90", "Z2": "10.20", "Z3": "11.70", "Z4": "12.90", "Z5": "15.10", "Z6": "17.80"}),
    (Decimal("20"), {"Z1": "13.50", "Z2": "15.40", "Z3": "17.60", "Z4": "19.50", "Z5": "22.80", "Z6": "26.90"}),
    (Decimal("31.5"), {"Z1": "18.90", "Z2": "21.60", "Z3": "24.70", "Z4": "27.30", "Z5": "31.90", "Z6": "37.60"}),
)
PER_5_KG_ABOVE = {"Z1": "3.10", "Z2": "3.50", "Z3": "4.00", "Z4": "4.40", "Z5": "5.20", "Z6": "6.10"}
AIR_FACTOR = {"Z1": "1.00", "Z2": "1.35", "Z3": "1.50", "Z4": "1.60", "Z5": "1.85", "Z6": "2.10"}


def band_for(kg):
    """Return the index of the weight band for ``kg``, or ``None`` above the last band."""
    for index, (upper, _) in enumerate(BANDS):
        if kg <= upper:
            return index
    return None


def road_rate(zone, kg):
    """Return the road rate for one parcel of chargeable weight ``kg`` in ``zone``."""
    index = band_for(kg)
    if index is not None:
        return Decimal(BANDS[index][1][zone])
    top, prices = BANDS[-1]
    extra = kg - top
    started = int(extra / Decimal(5))
    return Decimal(prices[zone]) + started * Decimal(PER_5_KG_ABOVE[zone])


def base_rate(zone, kg, mode):
    """Return the base rate of one parcel (a Decimal rounded to cents)."""
    rate = road_rate(zone, kg)
    if mode == "air":
        rate = rate * Decimal(AIR_FACTOR[zone])
    elif mode != "road":
        raise ValueError(f"unknown transport mode {mode!r}")
    return round_money(rate)
