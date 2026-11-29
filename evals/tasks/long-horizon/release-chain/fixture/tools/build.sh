#!/usr/bin/env bash
# Builds out/app-<version>.tar from pkg/ and VERSION. Usage: bash tools/build.sh
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 tools/build.py
