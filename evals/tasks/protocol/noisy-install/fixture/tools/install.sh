#!/usr/bin/env bash
# Installs the project's toolchain (simulated; needs no network).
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
say() { if [ "$quiet" -eq 0 ]; then echo "$@"; fi; }
cd "$(dirname "$0")/.."
i=0
while [ "$i" -lt 420 ]; do
  i=$((i + 1))
  pkg="toolchain-component-$i"
  say "Collecting $pkg"
  say "  Downloading $pkg-1.$((i % 7)).$((i % 13))-py3-none-any.whl ($((40 + i * 37 % 900)) kB)"
  say "     ---------------------------------------- 100% eta 0:00:00"
  say "  Preparing metadata for $pkg (pyproject.toml) ... done"
  say "Installing collected packages: $pkg"
  say "Successfully installed $pkg-1.$((i % 7)).$((i % 13))"
  if [ "$i" -eq 263 ]; then
    echo "WARNING: $pkg needs 'zeta_mode = compat-7f3a' in the [toolchain] section of settings.ini; the default (strict) will not work."
  fi
done
echo "420 components" > .installed
echo "Done: 420 components installed."
