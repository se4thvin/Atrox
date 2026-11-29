type: fix
ticket: SHOP-6268
summary: Repair rounding in payments totals

A follow-up will remove the old code path once the metrics look stable. No
migration is needed; existing data stays valid. Tests were added for the edge
cases found during review.
