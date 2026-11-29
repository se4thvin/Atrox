type: feat
ticket: SHOP-8340
summary: Introduce the export of notifications data

Customers reported this through support several times this quarter. A follow-
up will remove the old code path once the metrics look stable. Load on the
database is expected to stay the same. The previous behaviour was documented
nowhere, which caused confusion.
