#!/usr/bin/env bash
# Installs the project's toolchain from its bundle (simulated; needs no network).
#   -q, --quiet   print only warnings and the final line
#   -h, --help    show this help
set -euo pipefail
quiet=0
for arg in "$@"; do
  case "$arg" in
    -q|--quiet) quiet=1 ;;
    -h|--help) sed -n '2,4p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install.sh: unknown option $arg" >&2; exit 2 ;;
  esac
done
cd "$(dirname "$0")/.."
# shellcheck source=installer/steps.sh
source tools/installer/steps.sh
