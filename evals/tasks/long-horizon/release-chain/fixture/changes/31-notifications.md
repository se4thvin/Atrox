type: fix
ticket: SHOP-4049
summary: Repair the notifications retry queue

Customers reported this through support several times this quarter. No
migration is needed; existing data stays valid. Tests were added for the edge
cases found during review. QA verified the change on the staging copy with
production-like data.
