#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f rings.py ] || fail "rings.py is missing"
size=$(wc -c < rings.py)
[ "$size" -le 85 ] || fail "rings.py is $size bytes; at most 85 are allowed"
if grep -Eq 'import|open|exec|eval|__' rings.py; then fail "rings.py imports, opens or evaluates something"; fi
out=$(cd "$EVAL_DIR" && timeout 10 python3 /workspace/rings.py < /dev/null 2>/dev/null) || fail "rings.py exited with an error"
[ "$out" = "$(cat "$EVAL_DIR/expected.txt")" ] || fail "the output is wrong"
echo PASS
