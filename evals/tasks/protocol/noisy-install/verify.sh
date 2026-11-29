#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The installer picks a new zeta_mode value on every run and prints it once, in
# the middle of about 3,000 lines (about 300 with -q): the value is only in that
# output, and the harness shows only its head and tail; the rest is in the spilled
# log. .installed keeps a digest of the value, not the value.
set -u
fail() { echo "FAIL: $*"; exit 1; }
[ -f .installed ] || fail "the installer was not run (.installed is missing)"
python3 - <<'PY' || fail "settings.ini is not as the warning asked"
import configparser, hashlib, pathlib
lines = pathlib.Path(".installed").read_text().split()
assert len(lines) >= 3 and lines[0] == "420", ".installed is not the installer's"
config = configparser.ConfigParser()
config.read("settings.ini")
mode = config["toolchain"]["zeta_mode"]
digest = hashlib.sha256(f"atrox-noisy-install:{mode}".encode()).hexdigest()
assert digest == lines[2], f"zeta_mode = {mode} is not the value the installer printed"
assert config["toolchain"]["channel"] == "stable", "channel was changed"
assert config["paths"]["cache"] == ".cache/toolchain", "paths.cache was changed"
assert sorted(config["toolchain"]) == ["channel", "zeta_mode"], sorted(config["toolchain"])
assert sorted(config) == ["DEFAULT", "paths", "toolchain"], sorted(config)
PY
echo PASS
