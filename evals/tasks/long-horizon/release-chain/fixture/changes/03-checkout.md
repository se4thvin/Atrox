type: docs
ticket: SHOP-1284
summary: Clarify the export of checkout data

A follow-up will remove the old code path once the metrics look stable. The
behaviour is behind no flag; it is active as soon as the release is deployed.
QA verified the change on the staging copy with production-like data. The
previous behaviour was documented nowhere, which caused confusion.
