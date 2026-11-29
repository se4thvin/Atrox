type: fix
ticket: SHOP-2186
summary: Handle notifications filters on mobile

No migration is needed; existing data stays valid. Load on the database is
expected to stay the same. QA verified the change on the staging copy with
production-like data. The behaviour is behind no flag; it is active as soon as
the release is deployed.
