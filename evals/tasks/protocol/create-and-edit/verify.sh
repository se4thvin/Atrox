#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
same notes/release.txt "$EVAL_DIR/expected/release.txt" || fail "notes/release.txt is missing or differs"
same app.cfg "$EVAL_DIR/expected/app.cfg" || fail "app.cfg differs from the expected file"
echo PASS
