# Changelog

## 3.8.0

### Features

- Offer partial refunds in shipping (SHOP-2297)
- Allow CSV import for notifications (SHOP-2685)
- Offer the catalog audit trail (SHOP-5037)
- Offer duplicate accounts notifications (SHOP-5169)
- Introduce returns lookups by external id (SHOP-5331)
- Offer the accounts audit trail (SHOP-6511)
- Allow CSV import for reports (SHOP-7393)
- Add the shipping audit trail (SHOP-7590)
- Introduce notifications webhooks (SHOP-8173)
- Offer the cart retry queue (SHOP-8188)
- Offer the export of shipping data (SHOP-8278)
- Introduce the export of notifications data (SHOP-8340)
- Allow time zones in returns reports (SHOP-8928)
- Introduce CSV import for notifications (SHOP-9410)

### Fixes

- Correct bulk edits of reports entries (SHOP-1129)
- Handle the shipping audit trail (SHOP-1389)
- Correct the export of invoices data (SHOP-2013)
- Handle notifications filters on mobile (SHOP-2186)
- Correct the checkout nightly job (SHOP-2863)
- Correct CSV import for inventory (SHOP-3030)
- Stop the inventory retry queue (SHOP-3244)
- Correct cart pagination (SHOP-3271)
- Repair the notifications retry queue (SHOP-4049)
- Correct the catalog nightly job (SHOP-4122)
- Correct invoices webhooks (SHOP-4689)
- Correct search pagination (SHOP-5850)
- Repair rounding in payments totals (SHOP-6268)
- Repair CSV import for payments (SHOP-7028)
- Correct the returns nightly job (SHOP-7430)
- Correct accounts lookups by external id (SHOP-8271)
- Fix empty accounts pages (SHOP-8431)
- Stop the returns nightly job (SHOP-8535)
- Handle notifications webhooks (SHOP-8923)
- Repair empty payments pages (SHOP-9263)
- Fix the invoices nightly job (SHOP-9342)
- Repair duplicate checkout notifications (SHOP-9842)

### Performance

- Stream inventory webhooks (SHOP-1158)
- Stream the cart audit trail (SHOP-1920)
- Stream notifications filters on mobile (SHOP-4618)
- Batch the accounts nightly job (SHOP-4881)
- Parallelise bulk edits of cart entries (SHOP-6252)
- Speed up keyboard shortcuts in shipping (SHOP-6540)
- Stream shipping filters on mobile (SHOP-8809)

## 3.7.4

### Fixes

- Fix rounding in cart totals (SHOP-1187)
- Handle empty search pages (SHOP-2290)

## 3.7.3

### Fixes

- Stop duplicate payments notifications (SHOP-1043)
