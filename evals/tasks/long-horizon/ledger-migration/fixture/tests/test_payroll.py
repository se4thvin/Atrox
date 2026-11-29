"""Tests of ledger.payroll."""

import unittest

from ledger import payroll


class TestPayroll(unittest.TestCase):
    def test_gross_pay_1(self):
        self.assertEqual(payroll.gross_pay(212.5, 38), 8075.0)

    def test_gross_pay_2(self):
        self.assertEqual(payroll.gross_pay(199.99, 45), 9499.53)

    def test_net_pay_3(self):
        self.assertEqual(payroll.net_pay(10000.0, 0.335), 6650.0)

    def test_net_pay_4(self):
        self.assertEqual(payroll.net_pay(4321.15, 0.25), 3240.86)

    def test_split_bonus_5(self):
        self.assertEqual(payroll.split_bonus(1000.0, 3), [333.33, 333.33, 333.33])

    def test_split_bonus_6(self):
        self.assertEqual(payroll.split_bonus(0.05, 4), [0.01, 0.01, 0.01, 0.01])

    def test_payslip_line_7(self):
        self.assertEqual(payroll.payslip_line('EMP-0042', 6650.0), 'EMP-0042 net NOK 6,650.00')


if __name__ == "__main__":
    unittest.main()
