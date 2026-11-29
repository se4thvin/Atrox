type: perf
ticket: SHOP-4618
summary: Stream notifications filters on mobile

A follow-up will remove the old code path once the metrics look stable. Tests
were added for the edge cases found during review. The behaviour is behind no
flag; it is active as soon as the release is deployed. The previous behaviour
was documented nowhere, which caused confusion. No migration is needed;
existing data stays valid.
