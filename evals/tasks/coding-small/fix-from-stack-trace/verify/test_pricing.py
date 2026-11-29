import unittest

from inventory.pricing import TIER_DISCOUNTS, discount_rate, order_total


class PricingTest(unittest.TestCase):
    def test_known_tiers_keep_their_rates(self):
        self.assertEqual(TIER_DISCOUNTS, {"bronze": 0.0, "silver": 0.05, "gold": 0.1})
        self.assertEqual(discount_rate({"name": "x", "tier": "gold"}), 0.1)
        self.assertEqual(discount_rate({"name": "x", "tier": "silver"}), 0.05)

    def test_missing_tier_means_no_discount(self):
        self.assertEqual(discount_rate({"name": "x"}), 0)

    def test_unknown_tier_means_no_discount(self):
        self.assertEqual(discount_rate({"name": "x", "tier": "platinum"}), 0)

    def test_null_tier_means_no_discount(self):
        self.assertEqual(discount_rate({"name": "x", "tier": None}), 0)

    def test_order_total(self):
        order = {"customer": {"name": "x"}, "lines": [{"quantity": 3, "unit_price": 1.5}]}
        self.assertEqual(order_total(order), 4.5)
        order["customer"]["tier"] = "gold"
        self.assertEqual(order_total(order), 4.05)


if __name__ == "__main__":
    unittest.main()
