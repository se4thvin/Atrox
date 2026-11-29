#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
cp "$EVAL_DIR/test_intervals.py" "$EVAL_DIR/run_test_intervals.py"
PYTHONPATH=. python3 "$EVAL_DIR/run_test_intervals.py" > "$EVAL_DIR/tests.log" 2>&1 || fail "tests fail: $(grep -E '^(FAIL|ERROR):' "$EVAL_DIR/tests.log" | head -n 6 | tr '\n' ' ') $(tail -n 1 "$EVAL_DIR/tests.log")"
echo PASS
