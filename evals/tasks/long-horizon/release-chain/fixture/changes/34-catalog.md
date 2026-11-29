type: feat
ticket: SHOP-5037
summary: Offer the catalog audit trail

No migration is needed; existing data stays valid. A follow-up will remove the
old code path once the metrics look stable. QA verified the change on the
staging copy with production-like data. Customers reported this through
support several times this quarter.
