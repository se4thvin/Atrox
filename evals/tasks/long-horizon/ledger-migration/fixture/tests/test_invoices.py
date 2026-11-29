"""Tests of ledger.invoices."""

import unittest

from ledger import invoices


class TestInvoices(unittest.TestCase):
    def test_line_total_1(self):
        self.assertEqual(invoices.line_total(19.99, 3), 59.97)

    def test_line_total_2(self):
        self.assertEqual(invoices.line_total(0.35, 7), 2.45)

    def test_invoice_total_3(self):
        self.assertEqual(invoices.invoice_total([{'unit_price': 12.5, 'quantity': 2}, {'unit_price': 3.33, 'quantity': 3}]), 34.99)

    def test_late_fee_4(self):
        self.assertEqual(invoices.late_fee(100.0, 3), 6.45)

    def test_late_fee_5(self):
        self.assertEqual(invoices.late_fee(123.3, 1), 6.8)

    def test_late_fee_6(self):
        self.assertEqual(invoices.late_fee(80.0, 0), 0.0)

    def test_describe_7(self):
        self.assertEqual(invoices.describe('INV-004211', 1234.5), 'Invoice INV-004211: NOK 1,234.50')


if __name__ == "__main__":
    unittest.main()
