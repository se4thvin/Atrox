type: feat
ticket: SHOP-8188
summary: Offer the cart retry queue

The previous behaviour was documented nowhere, which caused confusion. Tests
were added for the edge cases found during review. No migration is needed;
existing data stays valid.
