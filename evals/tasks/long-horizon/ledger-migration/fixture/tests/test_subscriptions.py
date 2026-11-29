"""Tests of ledger.subscriptions."""

import unittest

from ledger import subscriptions


class TestSubscriptions(unittest.TestCase):
    def test_prorate_1(self):
        self.assertEqual(subscriptions.prorate(99.0, 10, 30), 33.0)

    def test_prorate_2(self):
        self.assertEqual(subscriptions.prorate(149.0, 17, 31), 81.71)

    def test_yearly_price_3(self):
        self.assertEqual(subscriptions.yearly_price(79.9), 799.0)

    def test_split_family_4(self):
        self.assertEqual(subscriptions.split_family(179.0, 4), [44.75, 44.75, 44.75, 44.75])

    def test_split_family_5(self):
        self.assertEqual(subscriptions.split_family(100.0, 6), [16.67, 16.67, 16.67, 16.67, 16.67, 16.67])

    def test_renewal_notice_6(self):
        self.assertEqual(subscriptions.renewal_notice('SUB-123456', 1199.0), 'SUB-123456 renews at NOK 1,199.00')


if __name__ == "__main__":
    unittest.main()
