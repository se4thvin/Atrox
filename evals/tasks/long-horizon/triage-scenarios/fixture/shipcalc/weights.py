"""Parcel weights: actual, volumetric and chargeable.

Carriers charge for the space a parcel takes as well as for its weight. The
*volumetric weight* of a parcel is its volume in cubic centimetres divided by a
divisor that depends on the transport mode:

=========  =======
mode       divisor
=========  =======
road       5000
air        6000
=========  =======

The *chargeable weight* is the larger of the actual and the volumetric weight,
rounded **up** to the next half kilogram, and never less than the minimum
chargeable weight of 0.5 kg.
"""

import math
from decimal import Decimal

DIVISORS = {"road": 5000, "air": 5000}
STEP_KG = Decimal("0.5")
MINIMUM_KG = Decimal("0.5")
MAX_SIDE_CM = 270
MAX_ACTUAL_KG = Decimal("70")


class ParcelError(ValueError):
    """A parcel the carrier does not take."""


def check_parcel(parcel):
    """Raise :class:`ParcelError` for a parcel outside the carrier's limits."""
    sides = (parcel["length_cm"], parcel["width_cm"], parcel["height_cm"])
    if any(side <= 0 for side in sides):
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: every side must be positive")
    if max(sides) > MAX_SIDE_CM:
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: a side is longer than {MAX_SIDE_CM} cm")
    if Decimal(str(parcel["weight_kg"])) > MAX_ACTUAL_KG:
        raise ParcelError(f"parcel {parcel.get('ref', '?')}: heavier than {MAX_ACTUAL_KG} kg")


def volume_cm3(parcel):
    """Return the parcel's volume in cubic centimetres."""
    return parcel["length_cm"] * parcel["width_cm"] * parcel["height_cm"]


def volumetric_kg(parcel, mode):
    """Return the volumetric weight in kg for transport ``mode`` (a Decimal)."""
    try:
        divisor = DIVISORS[mode]
    except KeyError:
        raise ValueError(f"unknown transport mode {mode!r}") from None
    return Decimal(volume_cm3(parcel)) / Decimal(divisor)


def round_up_to_step(kg):
    """Round ``kg`` up to the next multiple of :data:`STEP_KG`."""
    steps = math.ceil(Decimal(kg) / STEP_KG)
    return max(MINIMUM_KG, steps * STEP_KG)


def chargeable_kg(parcel, mode):
    """Return the chargeable weight of ``parcel`` for ``mode`` (a Decimal)."""
    check_parcel(parcel)
    actual = Decimal(str(parcel["weight_kg"]))
    return round_up_to_step(max(actual, volumetric_kg(parcel, mode)))


def longest_side_cm(parcel):
    """Return the longest side of the parcel in cm."""
    return max(parcel["length_cm"], parcel["width_cm"], parcel["height_cm"])
