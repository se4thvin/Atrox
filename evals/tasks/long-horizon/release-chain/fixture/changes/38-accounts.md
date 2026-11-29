type: feat
ticket: SHOP-5169
summary: Offer duplicate accounts notifications

It touches only the accounts module; no other team needs to act. QA verified
the change on the staging copy with production-like data. Load on the database
is expected to stay the same. The behaviour is behind no flag; it is active as
soon as the release is deployed.
