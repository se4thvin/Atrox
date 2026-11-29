type: fix
ticket: SHOP-3244
summary: Stop the inventory retry queue

No migration is needed; existing data stays valid. It touches only the
inventory module; no other team needs to act. Load on the database is expected
to stay the same. QA verified the change on the staging copy with production-
like data.
