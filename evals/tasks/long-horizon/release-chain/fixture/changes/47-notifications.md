type: feat
ticket: SHOP-2685
summary: Allow CSV import for notifications

Load on the database is expected to stay the same. The behaviour is behind no
flag; it is active as soon as the release is deployed. No migration is needed;
existing data stays valid.
