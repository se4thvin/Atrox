type: fix
ticket: SHOP-9842
summary: Repair duplicate checkout notifications

No migration is needed; existing data stays valid. The behaviour is behind no
flag; it is active as soon as the release is deployed. A follow-up will remove
the old code path once the metrics look stable. QA verified the change on the
staging copy with production-like data. Tests were added for the edge cases
found during review.
