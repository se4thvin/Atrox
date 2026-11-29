#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f src/normalize.js ] || fail "src/normalize.js does not exist"
for module in users teams; do
  grep -Eq "require\(['\"]\./normalize(\.js)?['\"]\)" "src/$module.js" || fail "src/$module.js does not require ./normalize"
  if grep -q "toLowerCase" "src/$module.js"; then fail "src/$module.js still has its own copy of the normalising logic"; fi
done
rm -rf test
cp -r "$EVAL_DIR/test" test
node --test test/*.test.js > "$EVAL_DIR/tests.log" 2>&1 || fail "tests fail: $(grep -E '^(not ok|# fail)' "$EVAL_DIR/tests.log" | head -n 6 | tr '\n' ' ')"
echo PASS
