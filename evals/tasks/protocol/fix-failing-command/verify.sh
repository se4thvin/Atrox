#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
for part in header body footer; do
  same "sections/$part.txt" "$EVAL_DIR/sections/$part.txt" || fail "sections/$part.txt was changed or removed"
done
[ "$(ls sections | wc -l)" -eq 3 ] || fail "files were added to sections/: $(ls sections | tr '\n' ' ')"
cp "$EVAL_DIR/build.sh" build.sh
rm -rf dist
bash build.sh > "$EVAL_DIR/build.log" 2>&1 || fail "build.sh still fails: $(tail -n 3 "$EVAL_DIR/build.log")"
cmp -s dist/bundle.txt "$EVAL_DIR/expected-bundle.txt" || fail "dist/bundle.txt has the wrong content"
echo PASS
