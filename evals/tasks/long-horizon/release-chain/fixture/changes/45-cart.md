type: perf
ticket: SHOP-6252
summary: Parallelise bulk edits of cart entries

The change was discussed in the weekly sync and agreed with the product owner.
The behaviour is behind no flag; it is active as soon as the release is
deployed. A follow-up will remove the old code path once the metrics look
stable. QA verified the change on the staging copy with production-like data.
