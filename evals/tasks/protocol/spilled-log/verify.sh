#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
same input/records.csv "$EVAL_DIR/expected/records.csv" || fail "input/records.csv is not the expected file: $(diff "$EVAL_DIR/expected/records.csv" input/records.csv | head -n 6 | tr '\n' ' ')"
cp "$EVAL_DIR/pipeline.py" pipeline.py
python3 pipeline.py > "$EVAL_DIR/pipeline.log" 2>&1 || fail "the pipeline still fails: $(tail -n 1 "$EVAL_DIR/pipeline.log")"
echo PASS
