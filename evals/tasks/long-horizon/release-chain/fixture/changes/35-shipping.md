type: feat
ticket: SHOP-8278
summary: Offer the export of shipping data

Tests were added for the edge cases found during review. The behaviour is
behind no flag; it is active as soon as the release is deployed. The change
was discussed in the weekly sync and agreed with the product owner. The
previous behaviour was documented nowhere, which caused confusion. Load on the
database is expected to stay the same. A follow-up will remove the old code
path once the metrics look stable.
