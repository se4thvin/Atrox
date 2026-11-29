# The terminal UI

`atrox` with no task opens the terminal UI in the current directory:

```bash
atrox                          # a new session in this directory
atrox --continue               # the most recent session of this directory
atrox --resume ses_01M8...     # any stored session (an id, or an unambiguous start or end of one)
atrox --workspace ../other     # another directory
```

![The ATROX terminal UI](../images/tui.svg)

The conversation scrolls above the prompt. Tool calls show their command and a short
preview of the output; Ctrl+O opens the full output and the model's reasoning. The
session is saved as it goes (`~/.atrox/sessions/`), so quitting never loses it.

## Keys

| Key | Idle | While the agent works |
|---|---|---|
| Enter | send | steer: the agent reads it before its next step |
| Tab | complete (in a menu) | queue: sent as the next turn |
| Esc | close the menu | interrupt the turn; again: cancel at once |
| Ctrl+C | clear the prompt; on an empty one, exit | as Esc |
| Ctrl+J, Alt+Enter, Shift+Enter, `\` Enter | new line | new line |
| Up / Down | input history | input history |
| Ctrl+O | open or close tool output and reasoning | same |
| Ctrl+D | exit (the session is saved) | |

`@path` anywhere in the prompt completes file names of the workspace. `/` at the
start completes commands.

An interrupted turn stays in the session; `/continue` carries it on.

## When the model server goes away

If the model server does not answer (LM Studio was stopped, the model is reloading,
the network dropped), the turn is not lost: the UI waits for the server like a goal
or `atrox -p` does (`[watchdog]`, see [Reliability](../RELIABILITY.md)). The status
line and a notice say `model server unavailable — retrying in Ns`, counting down to
the next check, and the turn carries on by itself once the server answers (your
message is already in the session; nothing is sent twice).

| Key | While waiting for the model server |
|---|---|
| Ctrl+R | check the server now |
| Esc, Ctrl+C | stop waiting; `/continue` carries the turn on later |
| Enter | queue the message: sent once the turn carries on and ends |

Slash commands that need no model (`/help`, `/model`, `/mode`, `/sessions`,
`/queue`, `/theme`, ...) keep working; those that would start or change the turn
(`/continue`, `/compact`, `/undo`, `/rewind`, `/trust`, plugin commands) wait. The
UI checks at most 5 s after the outage and then at most every 60 s
(`first_wait_s` and `max_wait_s` cap at those, since a person is watching), and
runs your `restart_command` like a goal would, if you set one. If the server is not
up when you start `atrox`, it waits the same way before the UI opens (Ctrl+C stops).

All the outages of one turn share one back-off: if the server answers the health
check but still refuses the chat request (busy, HTTP 429 or 5xx, a model that is
not loaded), the next wait is twice the last one instead of starting over. They also
share one cap: after `watchdog.tui_wait_s` (default 30 minutes) of waiting in a turn,
the UI stops the turn (resumable with `/continue`). And the turn carries on with
what is left of its `engine.max_steps`, `max_turn_tokens` and `max_turn_seconds`,
not with fresh budgets; time spent waiting does not count against them.

## Slash commands

| Command | What it does |
|---|---|
| `/help` | show the commands and the keys |
| `/compact` | summarise the conversation now to free context |
| `/undo [force]` | take back the files changed by the last write step |
| `/rewind N [force]` | take back the last N write steps |
| `/snapshots` | list the workspace snapshots `/undo` and `/rewind` restore |
| `/queue [drop N \| drop all]` | list the queued messages; drop one or all |
| `/model` | show the model, its profile and the context window |
| `/mcp [approve NAME]` | show the MCP servers and what waits for approval |
| `/hooks [approve ID]` | show project hooks waiting for approval |
| `/memory` | show what the agent remembers about this project |
| `/skills` | show the skills the agent can load |
| `/trust [revoke]` | trust this project's settings and skills (from the next session on) |
| `/sessions [resume ID \| fork [ID]]` | list this project's sessions; resume or fork one |
| `/mode [default \| accept-edits \| plan]` | show or set what runs without asking |
| `/guardrails [on \| off]` | show or turn the guardrails master switch |
| `/goal ...` | long-horizon goals: define, supervise here, watch, pause, wake, extend (see [Goals](goals.md#from-the-terminal-ui)) |
| `/continue` | carry on with a turn that was interrupted |
| `/theme [dark \| light]` | switch the colours |
| `/clear` | clear the screen (the conversation itself is kept) |
| `/exit`, `/quit` | leave; the session is saved |

Installed [plugins](plugins.md) add their own commands, namespaced as
`/plugin:command`. Running one sends the command's prompt, fenced as the plugin's
text, and marks the session tainted (see [Permissions](safety.md#tainted-sessions)).

## Approvals

When a call needs your approval, a card appears above the prompt showing exactly what
will run: the command with all its arguments, the diff, the address or the payload.
Control and invisible characters are written out (`\x1b`, `<U+202E>`), and nothing is
cut without saying so; `v` opens the whole action.

| Key | Answer |
|---|---|
| `1` | allow once |
| `2`, then `y` | allow for this session (for an always-ask rule: only this exact call) |
| `3` | deny |
| `4` | deny and tell the agent why |

An answer key counts only after a short pause in typing, so text you were typing when
the card appeared goes to the prompt instead of answering it. An unanswered request is
denied after `engine.approval_timeout_s` (an hour by default).

What asks and why is explained in [Permissions and guardrails](safety.md).

## The status line

The status line shows the model, the context used (with the compaction mark), cache
and speed figures, the sandbox and the permission mode. It shows a **GUARDRAILS OFF**
badge whenever the master switch is off, and a taint mark when untrusted content has
entered the session (hover it to see where it came from).

## Themes and colour

`ATROX_TUI_THEME=light` (or `/theme light`) picks the light theme. `NO_COLOR` is
honoured.

## No terminal?

Without a terminal, `atrox` has nothing to show: use [headless mode](headless.md)
(`atrox -p TASK`). `atrox --resume ID` without `-p` and without a terminal carries
on an interrupted turn of that session.
