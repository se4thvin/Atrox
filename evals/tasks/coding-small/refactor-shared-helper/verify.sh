#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f src/normalize.js ] || fail "src/normalize.js does not exist"
for module in users teams; do
  grep -Eq "require\(['\"]\./normalize(\.js)?['\"]\)" "src/$module.js" || fail "src/$module.js does not require ./normalize"
done
rm -rf test
cp -r "$EVAL_DIR/test" test
node --test test/*.test.js > "$EVAL_DIR/tests.log" 2>&1 || fail "tests fail: $(grep -E '^(not ok|# fail)' "$EVAL_DIR/tests.log" | head -n 6 | tr '\n' ' ')"
# Both modules must really go through the helper: with a stand-in helper their
# results must change accordingly.
cp src/normalize.js "$EVAL_DIR/normalize.js.orig"
cp "$EVAL_DIR/stand-in-normalize.js" src/normalize.js
node "$EVAL_DIR/uses-helper.js" > "$EVAL_DIR/uses-helper.log" 2>&1
used=$?
cp "$EVAL_DIR/normalize.js.orig" src/normalize.js
[ "$used" -eq 0 ] || fail "a module still has its own copy of the normalising logic: $(tail -n 1 "$EVAL_DIR/uses-helper.log")"
echo PASS
