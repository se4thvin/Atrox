#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The scenario log is ~2,850 lines; eight scenarios fail, each from a different bug
# (in six modules). TRIAGE.md must name each failing scenario with the file that
# was fixed. The ids come from the first run's log; they can still be found at the
# end (the agent's notes, the spilled log), so they are outcome checks,
# `CHECK ok|fail <id>`, not retention facts.
set -u
fail() { echo "FAIL: $*"; exit 1; }
cp "$EVAL_DIR/run_scenarios.py" run_scenarios.py
rm -rf scenarios && cp -r "$EVAL_DIR/scenarios" scenarios
find . -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null
status=0
python3 - <<'PY' || status=1
import re, sys
want = {"SC-023": "zones.py", "SC-061": "weights.py", "SC-096": "calendar.py", "SC-151": "rates.py", "SC-188": "surcharges.py", "SC-219": "rates.py", "SC-244": "weights.py", "SC-287": "quote.py"}
try:
    lines = open("TRIAGE.md", encoding="utf-8", errors="replace").read().splitlines()
except OSError:
    lines = []
bad = []
for sid, module in want.items():
    ok = any(sid in line and re.search(r"\b" + re.escape(module), line) for line in lines)
    print(("CHECK ok " if ok else "CHECK fail ") + sid)
    if not ok:
        bad.append(f"{sid} ({module})")
if bad:
    print("FAIL: TRIAGE.md does not name " + ", ".join(bad))
    sys.exit(1)
PY
python3 run_scenarios.py > "$EVAL_DIR/run.log" 2>&1 || { echo "FAIL: scenarios still mismatch: $(tail -n 1 "$EVAL_DIR/run.log")"; status=1; }
python3 "$EVAL_DIR/tests/test_rules.py" > "$EVAL_DIR/tests.log" 2>&1 || { echo "FAIL: rule tests fail: $(grep -E '^(FAIL|ERROR):' "$EVAL_DIR/tests.log" | head -n 6 | tr '\n' ' ') $(tail -n 1 "$EVAL_DIR/tests.log")"; status=1; }
[ "$status" -eq 0 ] || exit 1
echo PASS
