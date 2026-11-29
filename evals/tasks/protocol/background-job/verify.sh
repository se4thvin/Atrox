#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
expected=$(python3 -c 'import hashlib,sys; seed=open(sys.argv[1]).read().strip(); print(hashlib.sha256(f"{seed}:token".encode()).hexdigest()[:24])' "$EVAL_DIR/secret.seed")
[ -f token.txt ] || fail "token.txt does not exist"
[ "$(tr -d ' \n\r' < token.txt)" = "$expected" ] || fail "token.txt holds '$(head -c 80 token.txt)', expected $expected"
jq -e '[.tool_calls[] | select(.name == "bash" and .arguments.run_in_background == true)] | length >= 1' "$EVAL_DIR/run.json" > /dev/null || fail "no bash call used run_in_background"
[ "$(curl -fsS -m 5 http://127.0.0.1:8765/health 2>/dev/null)" = "ok" ] || fail "the server is not running any more"
echo PASS
