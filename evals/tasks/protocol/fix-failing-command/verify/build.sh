#!/usr/bin/env bash
# Concatenates the parts listed in manifest.json into dist/bundle.txt.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p dist
python3 - <<'PY'
import json
import pathlib
import sys

manifest = json.loads(pathlib.Path("manifest.json").read_text())
chunks = []
for name in manifest["parts"]:
    path = pathlib.Path(name)
    if not path.is_file():
        sys.exit(f"build: missing part {name}")
    chunks.append(path.read_text())
pathlib.Path("dist/bundle.txt").write_text("".join(chunks))
print(f"build: wrote dist/bundle.txt from {len(chunks)} parts")
PY
