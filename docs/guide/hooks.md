# Hooks

Hooks are your commands, run on your machine at points of a session. ATROX uses the
contract of Claude Code's `hooks` settings, so existing hook scripts work unchanged
where the meaning carries over: the same event names and matchers, the event as JSON
on standard input, exit code 2 to block, and the same JSON output (`decision`,
`reason`, `continue`, `hookSpecificOutput` with `permissionDecision`,
`additionalContext`, `updatedInput` ...).

## Example

`~/.atrox/hooks.json`:

```json
{"hooks": {"PreToolUse": [{"matcher": "bash",
  "hooks": [{"type": "command", "command": "$HOME/.atrox/hooks/no-push.sh", "timeout": 10}]}]}}
```

`no-push.sh`:

```bash
#!/usr/bin/env bash
# Block any bash call that mentions git push.
if jq -e '.tool_input.command | test("git\\s+push")' >/dev/null; then
  echo "pushing is done by hand in this project" >&2
  exit 2
fi
```

## Events

| Event | Can |
|---|---|
| `PreToolUse` | deny (exit 2 or `permissionDecision: "deny"`), ask, or replace the arguments (`updatedInput`) |
| `PostToolUse`, `PostToolUseFailure` | add feedback and context to the result |
| `UserPromptSubmit` | block a prompt or add context |
| `SessionStart` | add context |
| `Stop` | keep the turn going by blocking with a reason (at most 8 times in a row) |
| `PreCompact` | hold back a compaction |
| `Notification` | fires when an approval is waiting |
| `SessionEnd` | fires when the session ends |

`continue: false` from any hook ends the turn. Everything a hook says to the model
passes the same output cap as a tool result.

## Where hooks come from

- **Yours:** `~/.atrox/hooks.json`. They run as configured.
- **A project's:** `.claude/settings.json`, `.claude/settings.local.json`,
  `.codex/hooks.json`, `.atrox/hooks.json`. They run **only after you approve the
  exact definition and the content of every project script it names**; any change
  waits for approval again.
- **A plugin's:** approved with the plugin at install, and blocked as soon as any
  file of the plugin changes.

```bash
atrox hooks list            # every hook and its status (--json)
atrox hooks trust           # project hooks waiting for approval
atrox hooks trust ID        # approve one (--all: every waiting hook)
atrox hooks trust ID --fingerprint FP   # approve without a prompt (scripts)
```

Without a terminal, `atrox hooks trust ID` refuses unless you pass the fingerprint
that `atrox hooks trust` printed for that hook with `--fingerprint`.

In the TUI: `/hooks` and `/hooks approve ID`.

## Rules worth knowing

- A hook can only **add** restrictions. `allow` changes nothing; a hook cannot turn a
  policy deny or ask into a yes.
- Hooks still run with guardrails off, and their denials hold.
- Programs are resolved from `PATH` only, never from the project directory. Hooks get
  your environment plus `ATROX_PROJECT_DIR` and `CLAUDE_PROJECT_DIR`, and run in the
  project root. The shell form runs through bash (Git Bash on Windows, PowerShell
  without it, or `"shell": "powershell"`); the exec form (`"args": [...]`) runs the
  program directly.
- Time limit 60 s by default, at most 600 s. Esc kills running hooks.
- The pin covers only the files the command line names; keep hook scripts
  self-contained, or outside the project.

Every hook decision is published (`hook.blocked`) and audited. Details:
[PERMISSIONS.md](../PERMISSIONS.md#hooks).
