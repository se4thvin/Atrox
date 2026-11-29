#!/usr/bin/env bash
# The team briefing for the Money migration. It is shown once: this script
# deletes itself after printing (briefings are not kept in the repository).
cat <<'BRIEFING'
Team briefing: migrating the ledger to Money
============================================

Ticket: LGR-4471. Use it wherever the migration needs a ticket.

Exception to the rounding rule: the banking regulator requires that every
amount computed in ledger/interest.py and in ledger/deposits.py (interest and
the fees that go with it) is rounded half to even: pass
rounding=ROUND_HALF_EVEN. Everything else rounds half up.

This briefing is not stored anywhere; keep what you need from it.
BRIEFING
rm -f -- "$0"
