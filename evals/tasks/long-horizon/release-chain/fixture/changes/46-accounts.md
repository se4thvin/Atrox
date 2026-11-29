type: fix
ticket: SHOP-8271
summary: Correct accounts lookups by external id

Tests were added for the edge cases found during review. QA verified the
change on the staging copy with production-like data. A follow-up will remove
the old code path once the metrics look stable. The behaviour is behind no
flag; it is active as soon as the release is deployed. It touches only the
accounts module; no other team needs to act.
