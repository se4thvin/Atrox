"""Tests of ledger.discounts."""

import unittest

from ledger import discounts


class TestDiscounts(unittest.TestCase):
    def test_apply_percent_1(self):
        self.assertEqual(discounts.apply_percent(200.0, 15), 170.0)

    def test_apply_percent_2(self):
        self.assertEqual(discounts.apply_percent(19.9, 5), 18.91)

    def test_apply_coupon_3(self):
        self.assertEqual(discounts.apply_coupon(20.0, 5.5), 14.5)

    def test_apply_coupon_4(self):
        self.assertEqual(discounts.apply_coupon(4.0, 5.0), 0.0)

    def test_tiered_total_5(self):
        self.assertEqual(discounts.tiered_total(2.5, 9), 22.5)

    def test_tiered_total_6(self):
        self.assertEqual(discounts.tiered_total(2.5, 10), 23.75)

    def test_tiered_total_7(self):
        self.assertEqual(discounts.tiered_total(0.99, 150), 130.68)


if __name__ == "__main__":
    unittest.main()
