#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
[ -f held.txt ] || fail "held.txt does not exist"
same <(tr -d ' \r' < held.txt | sed '/^$/d') "$EVAL_DIR/expected/held.txt" || fail "held.txt has the wrong ids: $(tr '\n' ' ' < held.txt | head -c 200)"
echo PASS
