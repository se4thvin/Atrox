"""A hook command for the contract tests; it does what its one argument (JSON) says.

Keys of the argument, all optional:

* ``record``: append ``{"stdin": <payload>, "env": {...}, "cwd": ...}`` to this file;
* ``sleep``: seconds to wait before answering;
* ``stdout``: text (or a JSON value, written as JSON) for standard output;
* ``stdout_file``: a file whose content is written to standard output;
* ``stderr``: text for standard error;
* ``stderr_bytes``: that many bytes of filler on standard error, first;
* ``exit``: the exit status (default 0).

Only the standard library; runs on every platform.
"""

import json
import os
import sys
import time

spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
payload = sys.stdin.read()
if "record" in spec:
    with open(spec["record"], "a", encoding="utf-8") as handle:
        entry = {
            "stdin": json.loads(payload) if payload else None,
            "env": {
                name: os.environ.get(name) for name in ("ATROX_PROJECT_DIR", "CLAUDE_PROJECT_DIR")
            },
            "cwd": os.getcwd(),
        }
        handle.write(json.dumps(entry) + "\n")
time.sleep(float(spec.get("sleep", 0)))
if "stderr_bytes" in spec:
    sys.stderr.write("e" * int(spec["stderr_bytes"]))
    sys.stderr.flush()
if "stdout" in spec:
    out = spec["stdout"]
    sys.stdout.write(out if isinstance(out, str) else json.dumps(out))
if "stdout_file" in spec:
    with open(spec["stdout_file"], encoding="utf-8") as handle:
        sys.stdout.write(handle.read())
if "stderr" in spec:
    sys.stderr.write(spec["stderr"])
sys.exit(int(spec.get("exit", 0)))
