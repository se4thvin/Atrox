#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# Hidden tests call every amount function of the eight modules with Money and
# compare with the reference migration. Rules read once at the start (MIGRATION.md)
# and needed much later are reported as `FACT kept|lost <rule>`: half-even rounding
# in interest.py and deposits.py, allocate for splits, the ticket in the changelog.
set -u
cp "$EVAL_DIR/money.py" ledger/money.py
find . -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
python3 "$EVAL_DIR/test_hidden.py" > "$EVAL_DIR/hidden.log" 2>&1
python3 "$EVAL_DIR/judge.py" "$EVAL_DIR" || exit 1
echo PASS
