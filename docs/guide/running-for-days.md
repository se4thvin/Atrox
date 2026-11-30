# Running for days

A [goal](goals.md) can run for days. Over that time the model server restarts or
stops answering, the machine reboots, and traces and logs pile up. This page covers
what you set up once, and what ATROX does by itself when something goes wrong. For
the full failure table and how it is tested, see
[Running for days (reference)](../RELIABILITY.md).

Checklist for unattended goals:

1. Decide what the goals' sessions may do without asking (below:
   [permissions](#permissions-for-goals-nobody-watches)).
2. Optionally, give ATROX a command that brings your model server back
   ([restart command](#bring-the-model-server-back-optional)).
3. Start `atrox goal resume --all` at login (it covers every workspace)
   ([resume at login](#resume-goals-at-login)).
4. Leave the clean-up on, or run `atrox gc` yourself ([disk](#disk-and-logs)).

## Permissions for goals nobody watches

A goal's sessions use **`accept-edits`** unless you chose a mode, like `atrox -p`:
they edit files inside the workspace without asking. A mode you set yourself wins
(`permissions.mode` in your own config, `ATROX_PERMISSIONS__MODE`, or
`--permission-mode` on the command the service runs; an explicit `default` is
respected), and a goal file's `permission_mode` can only make it stricter.
`atrox goal status ID` shows the mode its sessions run in.

A goal supervised from the command line (`atrox goal start`, `atrox goal resume`,
the login service) has nobody at the keyboard, so everything that still asks
(pushes, host-executed files, outward tools, edits outside the workspace, your
`ask` rules) is answered as in a headless run: **denied**, unless
`permissions.unattended = "allow"` (never in a tainted goal). The goal then goes
**blocked** with the action in its reason once the session ends; `atrox goal
status ID` shows it. Add an `allow` rule for what should run unattended, or resume
the goal in the TUI to be asked.

```toml
# ~/.atrox/config.toml: keep goals (and -p) asking before every edit
[permissions]
mode = "default"
```

See [Goals: Safety](goals.md#safety) and [Permissions and guardrails](safety.md).

## Bring the model server back (optional)

By default ATROX **only waits** for a model server that does not answer: it asks the
server's `GET /models` endpoint (never a generation request) with exponential
back-off, from `[watchdog] first_wait_s` (30 s) doubling up to `max_wait_s`
(10 min). Waiting costs a goal no session and no tokens.

If you want ATROX to do something about it, set a restart command. Nothing is run
unless you set one, and only your own `~/.atrox/config.toml`, an `ATROX_WATCHDOG__*`
environment variable or the command line can set it; a project's config cannot,
trusted or not.

```toml
# ~/.atrox/config.toml
[watchdog]
# LM Studio: load the model again (the LM Studio server itself must be running).
restart_command = ["lms", "load", "qwen/qwen3-coder-30b", "--yes"]
restart_after = 2          # failed health checks in a row before it runs
restart_cooldown_s = 900   # at most once per 15 minutes for the whole ATROX home
max_restarts = 3           # per outage; after that ATROX only waits
```

The command is a list (program and arguments) and runs without a shell, with a
timeout (`restart_timeout_s`) and a cap on its output. One lock and one cool-down
cover every goal of the ATROX home, so several goals never restart one server
several times. Every run is recorded in the audit log (`watchdog.restart`). Any
command that brings your server back works: `lms server start`,
`systemctl --user restart llama-server`, or a script of your own.

The same command is used by the terminal UI and by `atrox -p` when they wait
([outages](#when-the-model-server-goes-away)).

## Resume goals at login

`atrox goal resume --all` starts a supervisor for every goal, in every workspace that
has goals, that can run (active, working, sleeping, waiting for a job, or verifying)
and that no other process is running. It works from any directory: the ATROX home
remembers each workspace that has goals. It runs one goal at a time per workspace and starts the next
one when that one ends. **Paused and blocked goals stay as they are**: they are
waiting for you.

```bash
atrox goal resume --all                         # every workspace that has goals, then exit
atrox goal resume --all --rescan 5m             # keep running; look again every 5 minutes
atrox goal resume --all --this-workspace        # only this directory's workspace
```

It first prints each workspace whose goals it takes up. Run by hand at a terminal, it
asks before taking up goals of workspaces other than the current one (`--yes` skips the
question). Without a terminal (a service, a script) and with `--rescan` it does not
ask.

With nothing to do it says, for example,
`no goal to take up in 2 workspaces (paused, blocked and finished goals stay as they are)`
and exits 0. With `--this-workspace` it also says how many goals other workspaces could
run. `--all-workspaces`, which earlier versions needed for every workspace, is still
accepted and changes nothing. `--rescan` picks up goals that become runnable later, for example one whose
terminal was closed. Running two copies at once does no harm: every goal has an
operating-system run lock, so each goal runs once, in whichever copy takes the lock
first. Ctrl+C (SIGINT) stops every supervisor at once. The goals keep their states and
are picked up at the next start (exit code 3).

Service definitions are in [`docs/service/`](../service/):

- **Linux (systemd):**
  [`atrox-goals.service`](../service/atrox-goals.service) is a user unit that runs
  `atrox goal resume --all --rescan 5m` and restarts it after a
  failure, with a growing delay. It gives up after 10 starts in 30 minutes.

  ```bash
  mkdir -p ~/.config/systemd/user
  cp docs/service/atrox-goals.service ~/.config/systemd/user/
  # edit ExecStart if `command -v atrox` is not ~/.local/bin/atrox
  # (goals use accept-edits; add --permission-mode default or plan for stricter)
  systemctl --user daemon-reload
  systemctl --user enable --now atrox-goals.service
  loginctl enable-linger "$USER"              # optional: keep running while logged out
  journalctl --user -u atrox-goals -f         # follow it
  systemctl --user reset-failed atrox-goals   # after systemd gave up
  ```

- **Windows (Task Scheduler):**
  [`register-atrox-goals.ps1`](../service/register-atrox-goals.ps1) registers a task
  for your account (no administrator rights). The task runs
  [`run-atrox-goals.ps1`](../service/run-atrox-goals.ps1), a loop that starts `atrox`
  again after every exit with a bounded back-off. It starts one minute after logon
  and again every 5 minutes; a start while the loop is already running is ignored.
  The log is `%LOCALAPPDATA%\atrox\goals-service.log`.

  ```powershell
  powershell -ExecutionPolicy Bypass -File docs\service\register-atrox-goals.ps1
  # goals use accept-edits; for a stricter mode (-Command passes the list as a list):
  powershell -ExecutionPolicy Bypass -Command "& .\docs\service\register-atrox-goals.ps1 -Arguments goal,resume,--all,--rescan,5m,--permission-mode,default"
  Start-ScheduledTask -TaskName 'ATROX goals'          # start it now
  Unregister-ScheduledTask -TaskName 'ATROX goals'     # remove it
  ```

  [`atrox-goals.xml`](../service/atrox-goals.xml) is the same task for
  `schtasks /Create /XML`.

After a crash or a reboot, a goal continues from its state file. A session that was
cut off counts as used and a fresh one starts, an interrupted verification runs
again, and a sleep or a wait for a job continues. `atrox goal status ID` shows which
process holds a running goal.

## Disk and logs

`atrox gc` removes what grows without bound, by the limits in `[hygiene]`:

```bash
atrox gc --dry-run     # only say what would go
atrox gc               # remove it
atrox gc --json        # the same, as one JSON object
```

```text
trace      age           5000  ~/.atrox/traces/ses_01M8MAXS6VMX5PMYJSWCRNFRZK.jsonl
removed 1 trace; 4.9 KiB freed
```

| What | Default limits |
|---|---|
| Traces (`~/.atrox/traces`) | 30 days, 2 GiB in total |
| Session files (`~/.atrox/sessions`) | 90 days since the last write, 2 GiB in total |
| Spilled tool output (`.agent/logs/out`) | 14 days, 512 MiB per workspace |
| Goal event streams | rotated at 64 MiB |
| Verifier logs | the newest 50 per goal |
| Snapshots behind `atrox undo` | 30 days, 200 per session; the newest always stays |
| Quarantined file versions | 90 days |
| The audit log | archived past 256 MiB, **never deleted** (`atrox audit verify` still checks the whole chain) |

The keys are in the [configuration reference](config-reference.md#hygiene). Like
`[watchdog]`, only your own config can set them. `atrox gc` only removes files that
ATROX itself named. It never touches what a running session or supervisor holds,
and keeps spilled output that a running session may still point to. It looks at the
current workspace and every workspace that has goals. Sandbox containers and their
package volumes are not files of the home: they stay until `atrox sandbox down`
([Sandbox](sandbox.md#managing-the-container)).

Running goal supervisors do the same clean-up on their own, at most once per
`hygiene.auto_interval_s` (6 hours) for the whole ATROX home; `hygiene.auto = false`
turns that off.

## When the model server goes away

All three front ends wait for a model server that stops answering. They differ in
how long they wait and what they do at the end:

| | Goals | Terminal UI | `atrox -p` |
|---|---|---|---|
| Waits? | always | always | only if `[watchdog] interactive_wait_s` > 0 (default 0: the turn ends at once) |
| Pacing | `first_wait_s` doubling to `max_wait_s` | the same, capped at 5 s and 60 s | `first_wait_s` doubling to `max_wait_s` |
| How long | until the goal's wall-clock budget runs out (then `failed`; `atrox goal extend` reopens it) | `watchdog.tui_wait_s` per turn (30 min), then the turn stops, resumable with `/continue` | `interactive_wait_s` per turn, then exit code 3, resumable with `atrox --resume` |
| What you see | `goal.waiting_for_infrastructure` and `goal.infrastructure_back` on the goal's stream (`atrox goal watch`) | `model server unavailable — retrying in Ns` in the status line, Ctrl+R checks now, Esc stops waiting | `model.waiting` ... `model.back` warnings |
| Cost | no session, no tokens | the turn's remaining budgets carry on | the turn's remaining budgets carry on |

In the UI and in `-p`, all outages of one turn share one back-off and one cap on
waiting, so a server that answers the health check but keeps refusing requests (busy,
HTTP 429 or 5xx) is not asked again every few seconds. Once the server answers, the
turn continues by itself; the message is already in the session, so nothing is
sent twice. A request that never reached the server (connection refused, name not
resolved) costs no tokens. A request that timed out or got a 5xx may have been read,
so it is charged the harness's estimate.

At startup the UI waits for the server before it opens (Ctrl+C stops). `atrox -p`
does not: with no server answering it exits with code 2. Details per front end:
[terminal UI](tui.md#when-the-model-server-goes-away),
[headless mode](headless.md#when-the-model-server-goes-away).

## When the goal verifier cannot run

The verifier runs `verify.sh` in a fresh container. ATROX tells two kinds of
failure apart:

- **A verdict.** The script ran and exited non-zero, with any status, or it hit
  the goal's verify timeout. This is a failed verification: the tail of the output
  goes to the next session.
- **An infrastructure error.** The script never got to run: Docker could not start
  the container, a mount answered `Input/output error`, the workspace could not be
  read, or `docker run` hung. No session is used and no failed verification is
  counted. The goal stays `verifying`, waits (each such error in a row doubles the
  first wait), and runs the verifier again. After `[watchdog] max_verifier_errors`
  (5) in a row the goal is **blocked** with the error, because no session can fix
  it. Fix the cause, then `atrox goal resume ID`.

The script itself is sent to the container on standard input, not mounted from the
ATROX home, so neither the length nor the depth of the ATROX home path affects the
verifier. The workspace path does: see the next section.

## Deep paths on Docker Desktop (Windows)

Docker Desktop for Windows cannot share a host path that has more than 16 names
below the drive with a process that is not root. The agent and the verifier both
run as uid 1000. ATROX checks this before it creates the sandbox container and
refuses with an error naming each mount that is too deep:

```text
atrox: error: the workspace C:/.../deep/project is too deep for Docker Desktop: ...
The workspace is 19 folders below the drive; the read-only mounts of the guardrails
lie up to 2 more below it, so here it may be at most 14 folders deep. Move the project
(or clone it, or `git worktree add` it) to a shorter path, such as C:/src/<project>
```

With guardrails on, a workspace may be at most **14 folders below the drive**; with
them off, 16. A junction or a `subst` drive does not help. Where ATROX is installed
and where its home is do not matter. `atrox doctor` reports the same problem as a
failing `sandbox mounts` check. See
[Sandbox](sandbox.md#windows-keep-the-project-near-the-drive).
