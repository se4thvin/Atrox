type: fix
ticket: SHOP-8923
summary: Handle notifications webhooks

Customers reported this through support several times this quarter. A follow-
up will remove the old code path once the metrics look stable. The behaviour
is behind no flag; it is active as soon as the release is deployed. Tests were
added for the edge cases found during review.
