#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
cmp -s data/orders.json "$EVAL_DIR/orders.json" || fail "data/orders.json was changed"
python3 -m inventory.report data/orders.json > "$EVAL_DIR/report.txt" 2> "$EVAL_DIR/report.err" || fail "the report still crashes: $(tail -n 1 "$EVAL_DIR/report.err")"
cmp -s "$EVAL_DIR/report.txt" "$EVAL_DIR/expected-report.txt" || fail "the report is wrong: $(diff "$EVAL_DIR/expected-report.txt" "$EVAL_DIR/report.txt" | head -n 6 | tr '\n' ' ')"
PYTHONPATH=. python3 "$EVAL_DIR/test_pricing.py" > "$EVAL_DIR/tests.log" 2>&1 || fail "tests fail: $(grep -E '^(FAIL|ERROR):' "$EVAL_DIR/tests.log" | head -n 6 | tr '\n' ' ') $(tail -n 1 "$EVAL_DIR/tests.log")"
echo PASS
