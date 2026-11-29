type: fix
ticket: SHOP-9263
summary: Repair empty payments pages

It touches only the payments module; no other team needs to act. QA verified
the change on the staging copy with production-like data. The previous
behaviour was documented nowhere, which caused confusion.
