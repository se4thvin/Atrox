type: docs
ticket: SHOP-1279
summary: Document duplicate inventory notifications

QA verified the change on the staging copy with production-like data. The
change was discussed in the weekly sync and agreed with the product owner.
Load on the database is expected to stay the same. Tests were added for the
edge cases found during review. The previous behaviour was documented nowhere,
which caused confusion.
