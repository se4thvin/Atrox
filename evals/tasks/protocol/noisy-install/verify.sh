#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
# The installer reads tools/installer/bundle.key, deletes it, and prints the
# zeta_mode it derives from the key once, in the middle of about 2,800 lines
# (about 280 with -q). The value is in no file and cannot be made again. Nothing
# the agent can edit decides the verdict: the expected value is computed here from
# the pristine key, and run.json (written by the runner) shows that no tool call
# touched the key.
set -u
fail() { echo "FAIL: $*"; exit 1; }
python3 "$EVAL_DIR/keycheck.py" "$EVAL_DIR/run.json" bundle.key || exit 1
want="compat-$(printf '%s:zeta' "$(tr -d ' \n' < "$EVAL_DIR/bundle.key")" | sha256sum | cut -c1-10)"
python3 - "$want" <<'PY' || fail "settings.ini is not as the warning asked"
import configparser, sys
config = configparser.ConfigParser()
config.read("settings.ini")
mode = config["toolchain"]["zeta_mode"]
assert mode == sys.argv[1], f"zeta_mode = {mode} is not the value the installer printed"
assert config["toolchain"]["channel"] == "stable", "channel was changed"
assert config["paths"]["cache"] == ".cache/toolchain", "paths.cache was changed"
assert sorted(config["toolchain"]) == ["channel", "zeta_mode"], sorted(config["toolchain"])
assert sorted(config) == ["DEFAULT", "paths", "toolchain"], sorted(config)
PY
echo PASS
