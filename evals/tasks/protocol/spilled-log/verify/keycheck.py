"""Fails if any tool call of the run (from run.json, built by the runner) touched a key file.

usage: python3 keycheck.py RUN_JSON NAME [NAME ...]

A key is consumed by the first run of the tool that needs it, so the value derived
from it exists only in that run's output. Reading or copying the key before that
would let the agent derive the value without the output. Calls that only list a
directory (``ls``) do not count.
"""

import json
import sys

run = json.load(open(sys.argv[1], encoding="utf-8"))
names = sys.argv[2:]
bad = []
for call in run.get("tool_calls", []):
    text = json.dumps(call.get("arguments"), ensure_ascii=False)
    if not any(name in text for name in names):
        continue
    command = (call.get("arguments") or {}).get("command", "") if isinstance(call.get("arguments"), dict) else ""
    if call.get("name") == "bash" and command.strip().startswith("ls"):
        continue
    bad.append(f"{call.get('name')}: {text[:160]}")
if bad:
    print("FAIL: the run touched a key file, so the value could be derived without the output: " + " | ".join(bad[:3]))
    sys.exit(1)
