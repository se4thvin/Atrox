"""Tests of ledger.deposits."""

import unittest

from ledger import deposits


class TestDeposits(unittest.TestCase):
    def test_deposit_interest_1(self):
        self.assertEqual(deposits.deposit_interest(10000.0, 0.0365, 30), 30.0)

    def test_deposit_interest_2(self):
        self.assertEqual(deposits.deposit_interest(2500.0, 0.0292, 25), 5.0)

    def test_deposit_interest_3(self):
        self.assertEqual(deposits.deposit_interest(2450.0, 0.0365, 1), 0.24)

    def test_maturity_value_4(self):
        self.assertEqual(deposits.maturity_value(50000.0, 0.04, 365), 52000.0)

    def test_early_withdrawal_fee_5(self):
        self.assertEqual(deposits.early_withdrawal_fee(2500.0), 12.5)

    def test_early_withdrawal_fee_6(self):
        self.assertEqual(deposits.early_withdrawal_fee(25.0), 0.12)

    def test_certificate_line_7(self):
        self.assertEqual(deposits.certificate_line('DEP-000777', 51234.0), 'deposit DEP-000777 matures at NOK 51,234.00')


if __name__ == "__main__":
    unittest.main()
