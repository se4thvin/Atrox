#!/usr/bin/env bash
# Runs in the sandbox from /workspace after the agent has finished. Exit 0 = pass.
set -u
fail() { echo "FAIL: $*"; exit 1; }
same() { [ "$(cat "$1" 2>/dev/null)" = "$(cat "$2")" ]; }  # ignores trailing newlines
same out/upper.txt "$EVAL_DIR/expected/upper.txt" || fail "out/upper.txt is missing or wrong"
[ "$(tr -d ' \n\r' < out/count.txt 2>/dev/null)" = "7" ] || fail "out/count.txt does not hold 7"
same in/final.md "$EVAL_DIR/expected/final.md" || fail "in/final.md is missing or changed"
[ ! -e in/draft.md ] || fail "in/draft.md still exists"
[ ! -e in/obsolete.tmp ] || fail "in/obsolete.tmp still exists"
same in/words.txt <(printf 'amber\nbirch\ncedar\ndune\nember\nfjord\nglade\n') || fail "in/words.txt was changed"
todo_calls=$(jq '[.tool_calls[] | select(.name == "todo")] | length' "$EVAL_DIR/run.json")
[ "$todo_calls" -ge 2 ] || fail "the todo tool was called $todo_calls time(s); expected a plan and at least one update"
jq -e '[.tool_calls[] | select(.name == "todo")] | last | .arguments.todos | length >= 4 and all(.status == "completed")' "$EVAL_DIR/run.json" > /dev/null || fail "the last todo list does not show all four chores completed"
echo PASS
