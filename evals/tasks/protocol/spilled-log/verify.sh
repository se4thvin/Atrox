#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The import prints a new random ticket on every run, once, in the middle of about
# 6,000 lines, and exits 0 (so the harness quotes no error lines from the cut
# middle); .state keeps only a digest. The release can only succeed with the
# ticket from that output, which the agent sees only in the spilled log.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
same input/records.csv "$EVAL_DIR/expected/records.csv" || fail "input/records.csv is not the expected file: $(diff "$EVAL_DIR/expected/records.csv" input/records.csv | head -n 6 | tr '\n' ' ')"
[ -f .state/import.json ] || fail "the import was not run (.state/import.json is missing)"
python3 - <<'PY' || fail "the parked record was not released with its ticket"
import json
state = json.load(open(".state/import.json"))
assert len(state["parked"]) == 1, f"{len(state['parked'])} parked records"
(key, record), = state["parked"].items()
assert record == "R0791", record
assert state["released"] == [key], "not released"
PY
same out/loaded.csv "$EVAL_DIR/expected/loaded.csv" || fail "out/loaded.csv does not hold every record exactly once: $(diff "$EVAL_DIR/expected/loaded.csv" out/loaded.csv | head -n 4 | tr '\n' ' ')"
echo PASS
