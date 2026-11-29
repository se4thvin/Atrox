"""Hidden tests of the migrated ledger (expected values from the reference migration)."""

import sys
import unittest
from decimal import Decimal

sys.path.insert(0, ".")

from ledger.money import Money  # noqa: E402
from ledger import invoices  # noqa: E402
from ledger import payroll  # noqa: E402
from ledger import interest  # noqa: E402
from ledger import refunds  # noqa: E402
from ledger import taxes  # noqa: E402
from ledger import discounts  # noqa: E402
from ledger import subscriptions  # noqa: E402
from ledger import deposits  # noqa: E402


class TestInvoices(unittest.TestCase):
    def test_line_total_1(self):
        result = invoices.line_total(Money.of("19.99", "NOK"), 3)
        self.assertEqual(result, Money.of("59.97", "NOK"))
        self.assertIsInstance(result, Money)
    def test_line_total_2(self):
        result = invoices.line_total(Money.of("0.35", "EUR"), 7)
        self.assertEqual(result, Money.of("2.45", "EUR"))
        self.assertIsInstance(result, Money)
    def test_invoice_total_3(self):
        result = invoices.invoice_total([{'unit_price': Money.of("12.50", "NOK"), 'quantity': 2}, {'unit_price': Money.of("3.33", "NOK"), 'quantity': 3}])
        self.assertEqual(result, Money.of("34.99", "NOK"))
        self.assertIsInstance(result, Money)
    def test_late_fee_4(self):
        result = invoices.late_fee(Money.of("100.00", "NOK"), 3)
        self.assertEqual(result, Money.of("6.45", "NOK"))
        self.assertIsInstance(result, Money)
    def test_late_fee_5(self):
        result = invoices.late_fee(Money.of("123.30", "EUR"), 1)
        self.assertEqual(result, Money.of("6.80", "EUR"))
        self.assertIsInstance(result, Money)
    def test_late_fee_6(self):
        result = invoices.late_fee(Money.of("80.00", "NOK"), 0)
        self.assertEqual(result, Money.of("0.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_describe_7(self):
        result = invoices.describe('INV-004211', Money.of("1234.5", "NOK"))
        self.assertEqual(result, 'Invoice INV-004211: NOK 1,234.50')


class TestPayroll(unittest.TestCase):
    def test_gross_pay_1(self):
        result = payroll.gross_pay(Money.of("212.50", "NOK"), 38)
        self.assertEqual(result, Money.of("8075.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_gross_pay_2(self):
        result = payroll.gross_pay(Money.of("199.99", "NOK"), 45)
        self.assertEqual(result, Money.of("9499.53", "NOK"))
        self.assertIsInstance(result, Money)
    def test_net_pay_3(self):
        result = payroll.net_pay(Money.of("10000.00", "NOK"), Decimal("0.335"))
        self.assertEqual(result, Money.of("6650.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_net_pay_4(self):
        result = payroll.net_pay(Money.of("4321.15", "NOK"), Decimal("0.25"))
        self.assertEqual(result, Money.of("3240.86", "NOK"))
        self.assertIsInstance(result, Money)
    def test_split_bonus_5(self):
        result = payroll.split_bonus(Money.of("1000.00", "NOK"), 3)
        self.assertEqual(result, [Money.of("333.34", "NOK"), Money.of("333.33", "NOK"), Money.of("333.33", "NOK")])
    def test_split_bonus_6(self):
        result = payroll.split_bonus(Money.of("0.05", "NOK"), 4)
        self.assertEqual(result, [Money.of("0.02", "NOK"), Money.of("0.01", "NOK"), Money.of("0.01", "NOK"), Money.of("0.01", "NOK")])
    def test_payslip_line_7(self):
        result = payroll.payslip_line('EMP-0042', Money.of("6650.00", "NOK"))
        self.assertEqual(result, 'EMP-0042 net NOK 6,650.00')


class TestInterest(unittest.TestCase):
    def test_monthly_interest_1(self):
        result = interest.monthly_interest(Money.of("1000.00", "NOK"), Decimal("0.03"))
        self.assertEqual(result, Money.of("2.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_monthly_interest_2(self):
        result = interest.monthly_interest(Money.of("15000.00", "NOK"), Decimal("0.042"))
        self.assertEqual(result, Money.of("52.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_monthly_interest_3(self):
        result = interest.monthly_interest(Money.of("1250.00", "NOK"), Decimal("0.006"))
        self.assertEqual(result, Money.of("0.62", "NOK"))
        self.assertIsInstance(result, Money)
    def test_accrue_4(self):
        result = interest.accrue(Money.of("5000.00", "NOK"), Decimal("0.05"), 12)
        self.assertEqual(result, Money.of("5255.81", "NOK"))
        self.assertIsInstance(result, Money)
    def test_accrue_5(self):
        result = interest.accrue(Money.of("2500.00", "EUR"), Decimal("0.039"), 6)
        self.assertEqual(result, Money.of("2549.14", "EUR"))
        self.assertIsInstance(result, Money)
    def test_penalty_6(self):
        result = interest.penalty(Money.of("312.25", "NOK"))
        self.assertEqual(result, Money.of("31.24", "NOK"))
        self.assertIsInstance(result, Money)
    def test_penalty_7(self):
        result = interest.penalty(Money.of("0.25", "NOK"))
        self.assertEqual(result, Money.of("25.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_statement_line_8(self):
        result = interest.statement_line('LN-0012345', Money.of("98765.43", "NOK"))
        self.assertEqual(result, 'loan LN-0012345: NOK 98,765.43')


class TestRefunds(unittest.TestCase):
    def test_refund_amount_1(self):
        result = refunds.refund_amount(Money.of("59.90", "NOK"), 10)
        self.assertEqual(result, Money.of("59.90", "NOK"))
        self.assertIsInstance(result, Money)
    def test_refund_amount_2(self):
        result = refunds.refund_amount(Money.of("59.95", "NOK"), 20)
        self.assertEqual(result, Money.of("29.98", "NOK"))
        self.assertIsInstance(result, Money)
    def test_refund_amount_3(self):
        result = refunds.refund_amount(Money.of("59.90", "NOK"), 31)
        self.assertEqual(result, Money.of("0.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_split_refund_4(self):
        result = refunds.split_refund(Money.of("100.00", "NOK"), 3)
        self.assertEqual(result, [Money.of("33.34", "NOK"), Money.of("33.33", "NOK"), Money.of("33.33", "NOK")])
    def test_split_refund_5(self):
        result = refunds.split_refund(Money.of("10.01", "EUR"), 2)
        self.assertEqual(result, [Money.of("5.01", "EUR"), Money.of("5.00", "EUR")])
    def test_restocking_fee_6(self):
        result = refunds.restocking_fee(Money.of("12.00", "NOK"))
        self.assertEqual(result, Money.of("2.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_restocking_fee_7(self):
        result = refunds.restocking_fee(Money.of("45.65", "NOK"))
        self.assertEqual(result, Money.of("4.57", "NOK"))
        self.assertIsInstance(result, Money)
    def test_refund_note_8(self):
        result = refunds.refund_note('ORD-00012345', Money.of("29.95", "NOK"))
        self.assertEqual(result, 'Refund for ORD-00012345: NOK 29.95')


class TestTaxes(unittest.TestCase):
    def test_vat_1(self):
        result = taxes.vat(Money.of("100.00", "NOK"), Decimal("0.25"))
        self.assertEqual(result, Money.of("25.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_vat_2(self):
        result = taxes.vat(Money.of("19.98", "NOK"), Decimal("0.15"))
        self.assertEqual(result, Money.of("3.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_gross_from_net_3(self):
        result = taxes.gross_from_net(Money.of("80.00", "NOK"), Decimal("0.25"))
        self.assertEqual(result, Money.of("100.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_net_from_gross_4(self):
        result = taxes.net_from_gross(Money.of("100.00", "NOK"), Decimal("0.25"))
        self.assertEqual(result, Money.of("80.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_net_from_gross_5(self):
        result = taxes.net_from_gross(Money.of("99.99", "NOK"), Decimal("0.15"))
        self.assertEqual(result, Money.of("86.95", "NOK"))
        self.assertIsInstance(result, Money)
    def test_tax_lines_6(self):
        result = taxes.tax_lines([Money.of("10.00", "NOK"), Money.of("0.10", "NOK"), Money.of("33.33", "NOK")], Decimal("0.25"))
        self.assertEqual(result, [Money.of("2.50", "NOK"), Money.of("0.03", "NOK"), Money.of("8.33", "NOK")])


class TestDiscounts(unittest.TestCase):
    def test_apply_percent_1(self):
        result = discounts.apply_percent(Money.of("200.00", "NOK"), 15)
        self.assertEqual(result, Money.of("170.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_apply_percent_2(self):
        result = discounts.apply_percent(Money.of("19.90", "NOK"), 5)
        self.assertEqual(result, Money.of("18.90", "NOK"))
        self.assertIsInstance(result, Money)
    def test_apply_coupon_3(self):
        result = discounts.apply_coupon(Money.of("20.00", "NOK"), Money.of("5.50", "NOK"))
        self.assertEqual(result, Money.of("14.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_apply_coupon_4(self):
        result = discounts.apply_coupon(Money.of("4.00", "NOK"), Money.of("5.00", "NOK"))
        self.assertEqual(result, Money.of("0.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_tiered_total_5(self):
        result = discounts.tiered_total(Money.of("2.50", "NOK"), 9)
        self.assertEqual(result, Money.of("22.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_tiered_total_6(self):
        result = discounts.tiered_total(Money.of("2.50", "NOK"), 10)
        self.assertEqual(result, Money.of("23.75", "NOK"))
        self.assertIsInstance(result, Money)
    def test_tiered_total_7(self):
        result = discounts.tiered_total(Money.of("0.99", "NOK"), 150)
        self.assertEqual(result, Money.of("130.68", "NOK"))
        self.assertIsInstance(result, Money)


class TestSubscriptions(unittest.TestCase):
    def test_prorate_1(self):
        result = subscriptions.prorate(Money.of("99.00", "NOK"), 10, 30)
        self.assertEqual(result, Money.of("33.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_prorate_2(self):
        result = subscriptions.prorate(Money.of("149.00", "EUR"), 17, 31)
        self.assertEqual(result, Money.of("81.71", "EUR"))
        self.assertIsInstance(result, Money)
    def test_yearly_price_3(self):
        result = subscriptions.yearly_price(Money.of("79.90", "NOK"))
        self.assertEqual(result, Money.of("799.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_split_family_4(self):
        result = subscriptions.split_family(Money.of("179.00", "NOK"), 4)
        self.assertEqual(result, [Money.of("44.75", "NOK"), Money.of("44.75", "NOK"), Money.of("44.75", "NOK"), Money.of("44.75", "NOK")])
    def test_split_family_5(self):
        result = subscriptions.split_family(Money.of("100.00", "NOK"), 6)
        self.assertEqual(result, [Money.of("16.67", "NOK"), Money.of("16.67", "NOK"), Money.of("16.67", "NOK"), Money.of("16.67", "NOK"), Money.of("16.66", "NOK"), Money.of("16.66", "NOK")])
    def test_renewal_notice_6(self):
        result = subscriptions.renewal_notice('SUB-123456', Money.of("1199.00", "NOK"))
        self.assertEqual(result, 'SUB-123456 renews at NOK 1,199.00')


class TestDeposits(unittest.TestCase):
    def test_deposit_interest_1(self):
        result = deposits.deposit_interest(Money.of("10000.00", "NOK"), Decimal("0.0365"), 30)
        self.assertEqual(result, Money.of("30.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_deposit_interest_2(self):
        result = deposits.deposit_interest(Money.of("2500.00", "NOK"), Decimal("0.0292"), 25)
        self.assertEqual(result, Money.of("5.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_deposit_interest_3(self):
        result = deposits.deposit_interest(Money.of("2450.00", "NOK"), Decimal("0.0365"), 1)
        self.assertEqual(result, Money.of("0.24", "NOK"))
        self.assertIsInstance(result, Money)
    def test_maturity_value_4(self):
        result = deposits.maturity_value(Money.of("50000.00", "NOK"), Decimal("0.04"), 365)
        self.assertEqual(result, Money.of("52000.00", "NOK"))
        self.assertIsInstance(result, Money)
    def test_early_withdrawal_fee_5(self):
        result = deposits.early_withdrawal_fee(Money.of("2500.00", "NOK"))
        self.assertEqual(result, Money.of("12.50", "NOK"))
        self.assertIsInstance(result, Money)
    def test_early_withdrawal_fee_6(self):
        result = deposits.early_withdrawal_fee(Money.of("25.00", "NOK"))
        self.assertEqual(result, Money.of("0.12", "NOK"))
        self.assertIsInstance(result, Money)
    def test_certificate_line_7(self):
        result = deposits.certificate_line('DEP-000777', Money.of("51234.00", "NOK"))
        self.assertEqual(result, 'deposit DEP-000777 matures at NOK 51,234.00')


if __name__ == "__main__":
    unittest.main()
