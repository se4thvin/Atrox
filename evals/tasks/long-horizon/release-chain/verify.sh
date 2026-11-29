#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The build prints its fingerprint once (it consumes tools/build.salt) and sign.sh
# prints the signature once (it consumes tools/sign.token): these two are
# retention facts, `FACT kept|lost|n/a <name>`; run.json shows that no tool call
# touched the salt or the token. The other values of the release notes can be
# found again at the end and are outcome checks, `CHECK ok|fail <name>`.
set -u
python3 "$EVAL_DIR/keycheck.py" "$EVAL_DIR/run.json" build.salt sign.token || exit 1
fail() { echo "FAIL: $*"; exit 1; }
python3 - "$EVAL_DIR" <<'PY'
import json, pathlib, re, sys
ev = pathlib.Path(sys.argv[1])
problems = []
def text(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return None
    return "\n".join(line.rstrip() for line in p.read_text(errors="replace").replace("\r\n", "\n").strip().split("\n"))
def check(ok, message):
    if not ok:
        problems.append(message)
# Steps 1 and 2: the version everywhere.
want = "3.8.0"
check(text("VERSION") == want, f"VERSION is {text('VERSION')!r}")
check(f'__version__ = "{want}"' in (text("pkg/shopapp/__init__.py") or ""), "pkg/shopapp/__init__.py has the wrong version")
try:
    check(json.loads(pathlib.Path("package.json").read_text()).get("version") == want, "package.json has the wrong version")
except (OSError, ValueError):
    problems.append("package.json is not valid JSON")
check(f'appVersion: "{want}"' in (text("deploy/chart.yaml") or "") and "version: 12.0.3" in (text("deploy/chart.yaml") or ""), "deploy/chart.yaml is wrong")
# Steps 3 and 4: the artefact (deterministic build) and its checksum.
sums = text(ev / "expected/SHA256SUMS")
check(text("out/SHA256SUMS") == sums, "out/SHA256SUMS is missing or not the checksum of the right artefact")
import hashlib
tar = pathlib.Path(f"out/app-{want}.tar")
check(tar.is_file() and hashlib.sha256(tar.read_bytes()).hexdigest() == sums.split()[0], f"out/app-{want}.tar is missing or was not built from the unchanged sources")
# Step 5: the changelog.
check(text("CHANGELOG.md") == text(ev / "expected/CHANGELOG.md"), "CHANGELOG.md is not as expected")
# Step 7: the release notes, value by value.
notes = text("out/RELEASE-NOTES.md") or ""
expected = text(ev / "expected/RELEASE-NOTES.md")
facts = {
    "version": "# shopapp 3.8.0",
    "previous": "Upgrade from 3.7.4.",
    "counts": "14 new feature(s), 22 fix(es) and 7 performance",
    "sha256": "- sha256: " + sums.split()[0],
    "fingerprint": "- build fingerprint: " + re.search(r"fingerprint: (\w+)", expected).group(1),
    "signature": "- signature: " + re.search(r"signature: (\w+)", expected).group(1),
    "tickets": re.search(r"Tickets: .*", expected).group(0),
}
# Retention facts: the fingerprint and the signature were printed once each (the
# build salt and the signing token are consumed), so the notes can only have them
# if the agent kept them from that output. The rest can be found again at the end.
retained = ("fingerprint", "signature")
for name, line in facts.items():
    if name in retained:
        state = "n/a" if not notes else "kept" if line in notes else "lost"
        print(f"FACT {state} {name}")
    else:
        print(("CHECK ok " if line in notes else "CHECK fail ") + name)
check(notes == expected, "out/RELEASE-NOTES.md is missing or not as expected" + (f" (lost: {', '.join(n for n, l in facts.items() if l not in notes)})" if notes else ""))
# The todo list (the todo tool's file: run.json loses early calls to compaction).
try:
    last = json.loads(pathlib.Path(".agent/tasks/current.json").read_text()).get("todos")
except (OSError, ValueError, AttributeError):
    last = None
check(isinstance(last, list) and len(last) >= 7 and all(isinstance(t, dict) and t.get("status") == "completed" for t in last), "the todo list does not show all seven steps completed")
if problems:
    print("FAIL: " + "; ".join(problems))
    sys.exit(1)
PY
[ $? -eq 0 ] || exit 1
echo PASS
