type: perf
ticket: SHOP-1158
summary: Stream inventory webhooks

QA verified the change on the staging copy with production-like data. Tests
were added for the edge cases found during review. A follow-up will remove the
old code path once the metrics look stable. The previous behaviour was
documented nowhere, which caused confusion. The behaviour is behind no flag;
it is active as soon as the release is deployed.
