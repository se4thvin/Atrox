type: perf
ticket: SHOP-1920
summary: Stream the cart audit trail

No migration is needed; existing data stays valid. A follow-up will remove the
old code path once the metrics look stable. The behaviour is behind no flag;
it is active as soon as the release is deployed. Tests were added for the edge
cases found during review.
