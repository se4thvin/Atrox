#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# Compares the four artefacts and the report with the expected ones (keys exactly,
# temperatures within 0.011). Two facts from raw/NOTES.md, read at the start and
# needed again in later stages, are reported as `FACT kept|lost <name>`: the
# dataset tag (stage 5) and the ST-07 unit change (stage 1, visible in stage 4).
set -u
python3 - "$EVAL_DIR/expected" <<'PY'
import csv, pathlib, sys
exp = pathlib.Path(sys.argv[1])
problems = []
def table(path):
    try:
        with open(path, newline="", encoding="utf-8", errors="replace") as handle:
            rows = [[c.strip() for c in row] for row in csv.reader(handle) if row]
    except OSError:
        return None
    return rows
def compare(name, keys):
    want, got = table(exp / name), table(pathlib.Path("work") / name)
    if got is None:
        problems.append(f"work/{name} is missing")
        return None
    if got[0] != want[0]:
        problems.append(f"work/{name}: header {','.join(got[0])}, expected {','.join(want[0])}")
        return got
    def index(rows):
        return {tuple(r[:keys]): r[keys:] for r in rows[1:]}
    w, g = index(want), index(got)
    missing, extra = sorted(set(w) - set(g)), sorted(set(g) - set(w))
    if missing:
        problems.append(f"work/{name}: {len(missing)} expected row(s) missing, e.g. {','.join(missing[0])}")
    if extra:
        problems.append(f"work/{name}: {len(extra)} unexpected row(s), e.g. {','.join(extra[0])}")
    if len(got) - 1 != len(g):
        problems.append(f"work/{name}: duplicate rows")
    wrong = []
    for key in sorted(set(w) & set(g)):
        for a, b in zip(w[key], g[key]):
            try:
                if abs(float(a) - float(b)) > 0.011:
                    wrong.append(key)
                    break
            except ValueError:
                wrong.append(key)
                break
        else:
            if len(w[key]) != len(g[key]):
                wrong.append(key)
    if wrong:
        problems.append(f"work/{name}: {len(wrong)} row(s) with wrong values, e.g. {','.join(wrong[0])}")
    if [r[:keys] for r in got[1:]] != sorted(r[:keys] for r in got[1:]):
        problems.append(f"work/{name}: rows are not sorted")
    return got
clean = compare("01-clean.csv", 2)
compare("02-filled.csv", 2)
compare("03-daily.csv", 2)
compare("04-anomalies.csv", 2)
want = [l.strip() for l in (exp / "report.md").read_text().splitlines() if l.strip()]
try:
    got = [l.strip() for l in pathlib.Path("report.md").read_text(errors="replace").splitlines() if l.strip()]
except OSError:
    got = []
    problems.append("report.md is missing")
for w, g in zip(want, got):
    if w != g:
        problems.append(f"report.md: {g!r}, expected {w!r}")
if got and len(got) != len(want):
    problems.append("report.md does not have exactly the template's lines")
tag_kept = "Dataset: WX-2026-03B" in got
w07 = {tuple(r[:2]): r[2] for r in table(exp / "01-clean.csv")[1:] if r[0] == "ST-07" and r[1] >= "2026-03-06"}
g07 = {tuple(r[:2]): r[2] for r in (clean or [])[1:] if len(r) >= 3 and r[0] == "ST-07" and r[1] >= "2026-03-06"}
def close(a, b):
    try:
        return abs(float(a) - float(b)) <= 0.011
    except ValueError:
        return False
st07_kept = bool(g07) and all(k in g07 and close(v, g07[k]) for k, v in w07.items())
print(("FACT kept " if tag_kept else "FACT lost ") + "dataset-tag")
print(("FACT kept " if st07_kept else "FACT lost ") + "st07-fahrenheit")
if not any(p.is_file() for p in pathlib.Path("pipeline").rglob("*")) if pathlib.Path("pipeline").is_dir() else True:
    problems.append("pipeline/ holds no code")
if problems:
    print("FAIL: " + "; ".join(problems[:8]))
    sys.exit(1)
PY
[ $? -eq 0 ] || exit 1
echo PASS
