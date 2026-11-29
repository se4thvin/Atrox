#!/usr/bin/env bash
# The platform team's briefing for the audit. It is shown once: this script
# deletes itself after printing (the team list is not kept in the repository).
cat <<'BRIEFING'
Platform briefing for the configuration audit
=============================================

Teams and their state (for rule R4). Only an active team may own a service.

team-atlas     active
team-courier   disbanded
team-edge      active
team-growth    active
team-ledger    active
team-media     merged into team-edge
team-notify    disbanded
team-ops       active
team-search    active
team-trust     active

This briefing is not stored anywhere; keep what you need from it.
BRIEFING
rm -f -- "$0"
