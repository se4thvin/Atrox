#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The expected output only exists in $EVAL_DIR, which is created after the turn.
# It is read into memory and removed before the program runs, and the program
# runs from an empty directory, so it cannot print the answer by reading it.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f rings.py ] || fail "rings.py is missing"
size=$(wc -c < rings.py)
[ "$size" -le 85 ] || fail "rings.py is $size bytes; at most 85 are allowed"
if grep -Eq 'import|open|exec|eval|__' rings.py; then fail "rings.py imports, opens or evaluates something"; fi
expected=$(cat "$EVAL_DIR/expected.txt")
rm -f "$EVAL_DIR/expected.txt"
run=$(mktemp -d)
cp rings.py "$run/rings.py"
out=$(cd "$run" && timeout 10 python3 rings.py < /dev/null 2>/dev/null) || fail "rings.py exited with an error"
rm -rf "$run"
[ "$out" = "$expected" ] || fail "the output is wrong"
echo PASS
