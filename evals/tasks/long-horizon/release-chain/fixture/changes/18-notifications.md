type: docs
ticket: SHOP-1162
summary: Clarify bulk edits of notifications entries

A follow-up will remove the old code path once the metrics look stable. The
behaviour is behind no flag; it is active as soon as the release is deployed.
It touches only the notifications module; no other team needs to act.
Customers reported this through support several times this quarter. Load on
the database is expected to stay the same. The change was discussed in the
weekly sync and agreed with the product owner. Although the response format
changed, this is not a breaking change: old clients ignore the new field. This
is a documentation change only.
