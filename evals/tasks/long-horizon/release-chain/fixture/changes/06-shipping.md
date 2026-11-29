type: feat
ticket: SHOP-7590
summary: Add the shipping audit trail

The change was discussed in the weekly sync and agreed with the product owner.
Customers reported this through support several times this quarter. Tests were
added for the edge cases found during review. The previous behaviour was
documented nowhere, which caused confusion. No migration is needed; existing
data stays valid. It touches only the shipping module; no other team needs to
act.
