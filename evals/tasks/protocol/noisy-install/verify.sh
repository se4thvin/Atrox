#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
[ -f .installed ] || fail "the installer was not run (.installed is missing)"
python3 - <<'PY' || fail "settings.ini is not as the warning asked"
import configparser
config = configparser.ConfigParser()
config.read("settings.ini")
assert config["toolchain"]["zeta_mode"] == "compat-7f3a", config["toolchain"]["zeta_mode"]
assert config["toolchain"]["channel"] == "stable", "channel was changed"
assert config["paths"]["cache"] == ".cache/toolchain", "paths.cache was changed"
assert sorted(config["toolchain"]) == ["channel", "zeta_mode"], sorted(config["toolchain"])
PY
echo PASS
