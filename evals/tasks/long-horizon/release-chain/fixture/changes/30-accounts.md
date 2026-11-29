type: fix
ticket: SHOP-8431
summary: Fix empty accounts pages

QA verified the change on the staging copy with production-like data. The
previous behaviour was documented nowhere, which caused confusion. The change
was discussed in the weekly sync and agreed with the product owner. It touches
only the accounts module; no other team needs to act. Tests were added for the
edge cases found during review. Customers reported this through support
several times this quarter.
