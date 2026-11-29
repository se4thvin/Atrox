"""Tests of ledger.taxes."""

import unittest

from ledger import taxes


class TestTaxes(unittest.TestCase):
    def test_vat_1(self):
        self.assertEqual(taxes.vat(100.0, 0.25), 25.0)

    def test_vat_2(self):
        self.assertEqual(taxes.vat(19.98, 0.15), 3.0)

    def test_gross_from_net_3(self):
        self.assertEqual(taxes.gross_from_net(80.0, 0.25), 100.0)

    def test_net_from_gross_4(self):
        self.assertEqual(taxes.net_from_gross(100.0, 0.25), 80.0)

    def test_net_from_gross_5(self):
        self.assertEqual(taxes.net_from_gross(99.99, 0.15), 86.95)

    def test_tax_lines_6(self):
        self.assertEqual(taxes.tax_lines([10.0, 0.1, 33.33], 0.25), [2.5, 0.03, 8.33])


if __name__ == "__main__":
    unittest.main()
