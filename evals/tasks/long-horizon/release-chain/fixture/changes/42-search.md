type: fix
ticket: SHOP-5850
summary: Correct search pagination

The previous behaviour was documented nowhere, which caused confusion.
Customers reported this through support several times this quarter. No
migration is needed; existing data stays valid. Load on the database is
expected to stay the same. QA verified the change on the staging copy with
production-like data. Tests were added for the edge cases found during review.
