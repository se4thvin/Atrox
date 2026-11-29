type: fix
ticket: SHOP-7430
summary: Correct the returns nightly job

The behaviour is behind no flag; it is active as soon as the release is
deployed. The previous behaviour was documented nowhere, which caused
confusion. Customers reported this through support several times this quarter.
The change was discussed in the weekly sync and agreed with the product owner.
A follow-up will remove the old code path once the metrics look stable. Load
on the database is expected to stay the same.
