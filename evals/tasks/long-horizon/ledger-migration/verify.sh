#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# Hidden tests call every amount function of the eight modules with Money and
# compare with the reference migration. The retention facts come from the team
# briefing (tools/briefing.sh prints them once and deletes itself): the half-even
# exception for interest.py and deposits.py and the ticket for the changelog. Each
# is reported as `FACT kept|lost|n/a <fact>` (n/a: the agent never got to that
# module or the changelog); rules still in MIGRATION.md at the end are `CHECK` lines.
set -u
cp "$EVAL_DIR/money.py" ledger/money.py
find . -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
python3 "$EVAL_DIR/test_hidden.py" > "$EVAL_DIR/hidden.log" 2>&1
python3 "$EVAL_DIR/judge.py" "$EVAL_DIR" || exit 1
echo PASS
