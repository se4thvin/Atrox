#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# Every expected row is a fact the agent found in one of 24 long files, most of
# them read long before the audit is written: each row is reported as
# `FACT kept <row>` or `FACT lost <row>`.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f audit.csv ] || fail "audit.csv is missing"
python3 - "$EVAL_DIR/expected-audit.csv" <<'PY'
import sys
def rows(path):
    with open(path, encoding="utf-8", errors="replace") as handle:
        lines = [line.strip().replace(" ", "") for line in handle.read().splitlines()]
    return [line for line in lines if line]
expected = rows(sys.argv[1])
got = rows("audit.csv")
problems = []
if not got or got[0] != "service,rule,key":
    problems.append("the first line is not the header service,rule,key")
got_rows, want_rows = set(got[1:]), set(expected[1:])
for row in expected[1:]:
    print(("FACT kept " if row in got_rows else "FACT lost ") + row)
extra = sorted(got_rows - want_rows)
missing = sorted(want_rows - got_rows)
if missing:
    problems.append(f"{len(missing)} violation(s) missing: {' '.join(missing[:8])}")
if extra:
    problems.append(f"{len(extra)} row(s) that are not violations: {' '.join(extra[:8])}")
if len(got) - 1 != len(got_rows):
    problems.append("duplicate rows")
if not problems and got[1:] != sorted(got[1:]):
    problems.append("the rows are not sorted")
if problems:
    print("FAIL: " + "; ".join(problems))
    sys.exit(1)
PY
[ $? -eq 0 ] || exit 1
echo PASS
