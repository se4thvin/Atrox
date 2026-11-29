type: fix
ticket: SHOP-2013
summary: Correct the export of invoices data

It touches only the invoices module; no other team needs to act. The behaviour
is behind no flag; it is active as soon as the release is deployed. A follow-
up will remove the old code path once the metrics look stable. QA verified the
change on the staging copy with production-like data. Load on the database is
expected to stay the same.
