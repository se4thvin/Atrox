# Headless mode

`atrox -p TASK` (or `--print TASK`) runs one task to completion without a UI and
exits. It is how scripts, CI and the eval runner drive ATROX.

```bash
atrox -p "fix the failing test"                  # text on a terminal, JSONL when piped
atrox -p "fix the failing test" --format text    # a transcript for people
atrox -p "fix the failing test" > run.jsonl      # the event stream as JSONL
echo "explain this repo" | atrox -p -            # the task from standard input
atrox -p "..." --show-reasoning --format text    # include the model's reasoning
```

## Output

- **`--format text`** (the default on a terminal): a transcript. Each tool call is a
  `>` line with its command, then its status and a few lines of output
  (`cli.tool_preview_lines`), then the answer and a `-- done:` line with steps,
  tokens and time. Progress notes and warnings go to standard error.
- **`--format jsonl`** (the default when standard output is not a terminal): one
  JSON event per line, the same events the TUI renders: `session.started`,
  `turn.started`, `model.text_delta`, `tool.requested`, `tool.completed`,
  `context.compaction_completed`, `turn.ended` ... Every event has `type`,
  `session_id`, `seq` and `ts`. The schema is versioned and documented in
  [PROTOCOL.md](../PROTOCOL.md).

Pick the field you need with `jq`:

```bash
atrox -p "run the tests" --format jsonl | jq -c 'select(.type == "turn.ended")'
```

A run that waits for the model server (below) can have more than one turn; take the
last `turn.ended`.

## Exit codes

| Code | Meaning |
|---|---|
| `0` | done: the model answered without a further tool call |
| `1` | failed |
| `2` | usage or startup error (bad flag, invalid config, no model server) |
| `3` | stopped at a limit (steps, tokens, time, denials); the session can be resumed |
| `130` | interrupted (Ctrl+C) |

Ctrl+C once stops the turn cleanly; twice quits. Either way the session is saved.

## When the model server goes away

If no model server answers when the run starts, `atrox -p` exits with code `2`
(`no model server answers at ...`). If the server stops answering during a turn, the
turn ends as `provider_unavailable` with exit code `3`, and the session can be
continued with `atrox --resume SESSION`.

To wait instead, set `[watchdog] interactive_wait_s` in your own config (or
`ATROX_WATCHDOG__INTERACTIVE_WAIT_S`). The run then checks the server with back-off
(`first_wait_s`, doubling up to `max_wait_s`), runs your `restart_command` if you set
one, and continues the turn once the server answers. Each step is a warning
(`model.waiting`, `model.restart`, ..., `model.back`, or `model.gave_up`).

```toml
# ~/.atrox/config.toml
[watchdog]
interactive_wait_s = 1800   # wait up to 30 minutes in total per turn
```

`interactive_wait_s` is the total time spent waiting across all of a turn's
outages. The turn continues with what is left of its step, token and time budgets,
and an outage that follows another starts at twice the last wait. At the cap the run
exits with code `3`, resumable. See
[Running for days](running-for-days.md#when-the-model-server-goes-away).

While it waits, the text transcript says so (`-- waiting for the model server ...`)
and ends with one `-- done:` (or `-- stopped`) line for the whole task. The JSONL
stream keeps every turn as it happened: the turn the outage ended has its own
`turn.ended` with reason `provider_unavailable`, and the turn that carries it on
starts with a `turn.started` whose `continues` names that turn. The result of the
run is the **last** `turn.ended`, or `session.ended`, not the first:

```bash
atrox -p "run the tests" --format jsonl | jq -cs 'map(select(.type == "turn.ended")) | last'
```

## Permissions without a person

Nobody can answer a question in a headless run, so:

- the permission mode is **`accept-edits`** unless you set one (an explicit
  `--permission-mode default` is respected): file edits inside the workspace run;
- anything that would ask is **denied**, and the model is told it needs a person.
  This covers pushes, HTTP writes, MCP tools, writes to files the host runs, and every
  always-ask action of a tainted session;
- three denials in a row, or twenty in a turn, end the turn (exit code `3`).

To let more through, add `allow` rules, or set `permissions.unattended = "allow"` in
your own config if you accept every question unseen (a tainted session still denies).
See [Permissions and guardrails](safety.md).

## Sessions

Every run is a stored session. Continue it, in the TUI or headless:

```bash
atrox --continue -p "now add a test for it"    # this directory's most recent session
atrox --resume ses_01M8 -p "..."               # a session by id, or an unambiguous start or end of one
atrox sessions list                            # this directory's sessions (--all: every directory)
atrox sessions show ses_01M8                   # a session's turns (--json)
atrox sessions fork ses_01M8 --at 12           # copy the first 12 messages into a new session
```

Sessions are append-only JSONL files under `~/.atrox/sessions/`; event traces and
metrics are under `~/.atrox/traces/`.

## Useful flags

| Flag | Effect |
|---|---|
| `--model ID` | model to request (default: whatever the server has loaded) |
| `--base-url URL` | model server (default `http://localhost:1234/v1`) |
| `--provider chat_completions\|anthropic` | API to speak (aliases `openai`, `local`, `claude`) |
| `--sandbox docker\|host` | where commands run |
| `--workspace DIR` | project directory (default: the current one) |
| `--max-steps N` | most model requests in one turn (default 100) |
| `--permission-mode MODE` | `default`, `accept-edits` or `plan` |
| `--no-guardrails` | turn the guardrails off (see [Permissions](safety.md#the-guardrails-master-switch)) |
| `--trust-project` | apply this project's security-sensitive settings for this run only |

Every flag overrides the config files and environment for this run;
[Configuration](configuration.md) has the rest.
