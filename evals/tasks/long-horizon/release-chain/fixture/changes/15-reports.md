type: docs
ticket: SHOP-9069
summary: Document reports webhooks

The behaviour is behind no flag; it is active as soon as the release is
deployed. Load on the database is expected to stay the same. No migration is
needed; existing data stays valid. The change was discussed in the weekly sync
and agreed with the product owner. Customers reported this through support
several times this quarter. Tests were added for the edge cases found during
review.
