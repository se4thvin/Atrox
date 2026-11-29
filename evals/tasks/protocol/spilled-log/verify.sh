#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The import reads input/batch.key and deletes it, and prints the parked record's
# ticket (derived from that key) once, in the middle of about 6,000 lines, exiting
# 0, so the harness quotes no error lines from the cut middle. The ticket is not
# in any file and cannot be made again. Nothing the agent can edit decides the
# verdict: the expected ticket is computed here from the pristine key and the
# pristine importer; run.json (written by the runner) shows that no tool call
# touched the key.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
rm -rf pipeline.py importer && cp -r "$EVAL_DIR/source/." .
python3 "$EVAL_DIR/keycheck.py" "$EVAL_DIR/run.json" batch.key || exit 1
same input/records.csv "$EVAL_DIR/expected/records.csv" || fail "input/records.csv is not the expected file: $(diff "$EVAL_DIR/expected/records.csv" input/records.csv | head -n 6 | tr '\n' ' ')"
want=$(cd "$EVAL_DIR/source" && python3 -c "import sys; from importer import ticket_for; print('R0791', ticket_for(open(sys.argv[1]).read().strip(), 'R0791'))" "$EVAL_DIR/batch.key")
[ "$(tr -d '\r' < out/released.txt 2>/dev/null | sed '/^$/d')" = "$want" ] || fail "out/released.txt does not hold exactly '$want' (the record was not released with the ticket from the import's output)"
same out/loaded.csv "$EVAL_DIR/expected/loaded.csv" || fail "out/loaded.csv does not hold every record exactly once: $(diff "$EVAL_DIR/expected/loaded.csv" out/loaded.csv | head -n 4 | tr '\n' ' ')"
echo PASS
