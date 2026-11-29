type: fix
ticket: SHOP-1389
summary: Handle the shipping audit trail

Load on the database is expected to stay the same. The behaviour is behind no
flag; it is active as soon as the release is deployed. QA verified the change
on the staging copy with production-like data. The change was discussed in the
weekly sync and agreed with the product owner. It touches only the shipping
module; no other team needs to act. The previous behaviour was documented
nowhere, which caused confusion.
