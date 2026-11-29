type: fix
ticket: SHOP-1129
summary: Correct bulk edits of reports entries

A follow-up will remove the old code path once the metrics look stable. No
migration is needed; existing data stays valid. QA verified the change on the
staging copy with production-like data. It touches only the reports module; no
other team needs to act. Tests were added for the edge cases found during
review.
