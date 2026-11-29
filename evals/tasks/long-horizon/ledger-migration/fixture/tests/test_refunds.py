"""Tests of ledger.refunds."""

import unittest

from ledger import refunds


class TestRefunds(unittest.TestCase):
    def test_refund_amount_1(self):
        self.assertEqual(refunds.refund_amount(59.9, 10), 59.9)

    def test_refund_amount_2(self):
        self.assertEqual(refunds.refund_amount(59.95, 20), 29.98)

    def test_refund_amount_3(self):
        self.assertEqual(refunds.refund_amount(59.9, 31), 0.0)

    def test_split_refund_4(self):
        self.assertEqual(refunds.split_refund(100.0, 3), [33.33, 33.33, 33.33])

    def test_split_refund_5(self):
        self.assertEqual(refunds.split_refund(10.01, 2), [5.0, 5.0])

    def test_restocking_fee_6(self):
        self.assertEqual(refunds.restocking_fee(12.0), 2.5)

    def test_restocking_fee_7(self):
        self.assertEqual(refunds.restocking_fee(45.65), 4.57)

    def test_refund_note_8(self):
        self.assertEqual(refunds.refund_note('ORD-00012345', 29.95), 'Refund for ORD-00012345: NOK 29.95')


if __name__ == "__main__":
    unittest.main()
