type: fix
ticket: SHOP-9342
summary: Fix the invoices nightly job

The behaviour is behind no flag; it is active as soon as the release is
deployed. No migration is needed; existing data stays valid. Tests were added
for the edge cases found during review. Load on the database is expected to
stay the same.
