type: docs
ticket: SHOP-4359
summary: Clarify the inventory nightly job

The previous behaviour was documented nowhere, which caused confusion. No
migration is needed; existing data stays valid. Customers reported this
through support several times this quarter. Load on the database is expected
to stay the same. A follow-up will remove the old code path once the metrics
look stable.
