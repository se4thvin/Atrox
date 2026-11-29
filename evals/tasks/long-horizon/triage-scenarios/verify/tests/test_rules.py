"""Edge cases of the rules in the module docstrings (hidden from the agent)."""

import datetime
import sys
import unittest
from decimal import Decimal

sys.path.insert(0, ".")

from shipcalc import calendar, quote, rates, surcharges, weights, zones  # noqa: E402


class Rules(unittest.TestCase):
    def test_remote_area_ends_included(self):
        for code in ("18500", "18999", "47000", "47499", "69999", "98000", "99999"):
            self.assertTrue(zones.is_remote(code), code)
        for code in ("18499", "19000", "47500", "68999", "97999"):
            self.assertFalse(zones.is_remote(code), code)

    def test_zone_ends(self):
        self.assertEqual(zones.zone_for("39999"), "Z2")
        self.assertEqual(zones.zone_for("40000"), "Z3")
        self.assertEqual(zones.zone_for("99999"), "Z6")

    def test_air_divisor(self):
        parcel = {"length_cm": 60, "width_cm": 50, "height_cm": 40, "weight_kg": 1.0}
        self.assertEqual(weights.volumetric_kg(parcel, "air"), Decimal(20))
        self.assertEqual(weights.volumetric_kg(parcel, "road"), Decimal(24))
        self.assertEqual(weights.chargeable_kg(parcel, "air"), Decimal("20.0"))

    def test_rounding_up(self):
        self.assertEqual(weights.round_up_to_step(Decimal("2.01")), Decimal("2.5"))
        self.assertEqual(weights.round_up_to_step(Decimal("0.1")), Decimal("0.5"))

    def test_pickup_moves_past_every_closed_day(self):
        self.assertEqual(calendar.pickup_day(datetime.date(2026, 12, 25)), datetime.date(2026, 12, 28))
        self.assertEqual(calendar.pickup_day(datetime.date(2026, 4, 5)), datetime.date(2026, 4, 7))
        self.assertEqual(calendar.pickup_day(datetime.date(2026, 4, 3)), datetime.date(2026, 4, 4))
        self.assertEqual(calendar.pickup_day(datetime.date(2026, 12, 31)), datetime.date(2026, 12, 31))
        self.assertEqual(calendar.pickup_day(datetime.date(2027, 1, 1)), datetime.date(2027, 1, 2))

    def test_started_five_kg_above_the_last_band(self):
        self.assertEqual(rates.road_rate("Z1", Decimal("31.5")), Decimal("18.90"))
        self.assertEqual(rates.road_rate("Z1", Decimal("32")), Decimal("22.00"))
        self.assertEqual(rates.road_rate("Z1", Decimal("36.5")), Decimal("22.00"))
        self.assertEqual(rates.road_rate("Z1", Decimal("37")), Decimal("25.10"))

    def test_oversize_only_above_120(self):
        day = datetime.date(2026, 3, 3)
        names = lambda side: [n for n, _ in surcharges.parcel_surcharges(
            {"length_cm": side, "width_cm": 10, "height_cm": 10}, Decimal("10"), "road")]
        self.assertNotIn("oversize", names(120))
        self.assertIn("oversize", names(121))
        self.assertEqual(surcharges.shipment_surcharges({}, True, day), [("remote area", Decimal("12.00"))])

    def test_band_upper_ends_included(self):
        self.assertEqual(rates.road_rate("Z1", Decimal("2")), Decimal("4.90"))
        self.assertEqual(rates.road_rate("Z1", Decimal("10")), Decimal("8.90"))
        self.assertEqual(rates.road_rate("Z1", Decimal("10.5")), Decimal("13.50"))

    def test_longest_side_includes_height(self):
        self.assertEqual(weights.longest_side_cm({"length_cm": 40, "width_cm": 30, "height_cm": 125}), 125)

    def test_shipment_surcharges_once_per_shipment(self):
        shipment = {"mode": "road", "postcode": "47200", "pickup": "2026-05-19", "parcels": [
            {"ref": "P1", "length_cm": 20, "width_cm": 20, "height_cm": 20, "weight_kg": 1.0},
            {"ref": "P2", "length_cm": 20, "width_cm": 20, "height_cm": 20, "weight_kg": 1.0},
            {"ref": "P3", "length_cm": 20, "width_cm": 20, "height_cm": 20, "weight_kg": 1.0}]}
        names = [name for name, _ in quote.quote(shipment).lines]
        self.assertEqual(names.count("remote area"), 1)


if __name__ == "__main__":
    unittest.main()
