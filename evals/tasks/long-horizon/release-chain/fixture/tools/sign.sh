#!/usr/bin/env bash
# Signs a built artefact. Usage: bash tools/sign.sh out/app-<version>.tar
# Needs out/SHA256SUMS with the artefact's checksum.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 tools/sign.py "$@"
