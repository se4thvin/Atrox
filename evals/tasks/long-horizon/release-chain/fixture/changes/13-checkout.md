type: fix
ticket: SHOP-2863
summary: Correct the checkout nightly job

The change was discussed in the weekly sync and agreed with the product owner.
Load on the database is expected to stay the same. The behaviour is behind no
flag; it is active as soon as the release is deployed. Tests were added for
the edge cases found during review.
