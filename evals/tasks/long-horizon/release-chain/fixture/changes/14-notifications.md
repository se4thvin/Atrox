type: feat
ticket: SHOP-9410
summary: Introduce CSV import for notifications

The change was discussed in the weekly sync and agreed with the product owner.
No migration is needed; existing data stays valid. Load on the database is
expected to stay the same. The behaviour is behind no flag; it is active as
soon as the release is deployed.
