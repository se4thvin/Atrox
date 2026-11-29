#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
python3 "$EVAL_DIR/check.py" "$EVAL_DIR/original.py" 2>&1 | tail -n 3
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "report.py does not behave as specified"
echo PASS
