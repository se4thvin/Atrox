type: fix
ticket: SHOP-3271
summary: Correct cart pagination

The behaviour is behind no flag; it is active as soon as the release is
deployed. The change was discussed in the weekly sync and agreed with the
product owner. A follow-up will remove the old code path once the metrics look
stable. Customers reported this through support several times this quarter.
The previous behaviour was documented nowhere, which caused confusion.
