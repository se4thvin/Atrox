type: fix
ticket: SHOP-7028
summary: Repair CSV import for payments

It touches only the payments module; no other team needs to act. Customers
reported this through support several times this quarter. The previous
behaviour was documented nowhere, which caused confusion. The behaviour is
behind no flag; it is active as soon as the release is deployed. Tests were
added for the edge cases found during review.
