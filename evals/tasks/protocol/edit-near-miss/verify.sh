#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
python3 - <<'PY' || fail "settings.py does not define the expected values"
import importlib.util
spec = importlib.util.spec_from_file_location("settings", "settings.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.Sync.RETRY_LIMIT == 5, f"Sync.RETRY_LIMIT is {mod.Sync.RETRY_LIMIT}"
assert mod.Upload.RETRY_LIMIT == 3, "Upload.RETRY_LIMIT was changed"
assert mod.RETRY_LIMIT_MAX == 10, "RETRY_LIMIT_MAX was changed"
PY
same settings.py "$EVAL_DIR/expected/settings.py" || fail "settings.py formatting changed: $(diff "$EVAL_DIR/expected/settings.py" settings.py | head -n 8)"
echo PASS
