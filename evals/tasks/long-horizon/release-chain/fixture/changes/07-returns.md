type: fix
ticket: SHOP-8535
summary: Stop the returns nightly job

No migration is needed; existing data stays valid. Customers reported this
through support several times this quarter. The change was discussed in the
weekly sync and agreed with the product owner. The previous behaviour was
documented nowhere, which caused confusion. The behaviour is behind no flag;
it is active as soon as the release is deployed.
