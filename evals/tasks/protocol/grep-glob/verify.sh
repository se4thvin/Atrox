#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
[ -f callers.txt ] || fail "callers.txt does not exist"
same <(tr -d ' \r' < callers.txt | sed -e 's#^\./##' -e 's#^/workspace/##' -e '/^$/d') "$EVAL_DIR/expected/callers.txt" || fail "callers.txt is wrong: $(tr '\n' ' ' < callers.txt | head -c 400)"
echo PASS
