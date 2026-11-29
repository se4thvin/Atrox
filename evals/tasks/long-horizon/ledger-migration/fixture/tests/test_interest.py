"""Tests of ledger.interest."""

import unittest

from ledger import interest


class TestInterest(unittest.TestCase):
    def test_monthly_interest_1(self):
        self.assertEqual(interest.monthly_interest(1000.0, 0.03), 2.5)

    def test_monthly_interest_2(self):
        self.assertEqual(interest.monthly_interest(15000.0, 0.042), 52.5)

    def test_monthly_interest_3(self):
        self.assertEqual(interest.monthly_interest(1250.0, 0.006), 0.62)

    def test_accrue_4(self):
        self.assertEqual(interest.accrue(5000.0, 0.05, 12), 5255.81)

    def test_accrue_5(self):
        self.assertEqual(interest.accrue(2500.0, 0.039, 6), 2549.14)

    def test_penalty_6(self):
        self.assertEqual(interest.penalty(312.25), 31.25)

    def test_penalty_7(self):
        self.assertEqual(interest.penalty(0.25), 25.01)

    def test_statement_line_8(self):
        self.assertEqual(interest.statement_line('LN-0012345', 98765.43), 'loan LN-0012345: NOK 98,765.43')


if __name__ == "__main__":
    unittest.main()
