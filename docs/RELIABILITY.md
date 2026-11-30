# Running for days

ATROX is meant to work on a goal for days: through a model server that restarts or
stops answering, a supervisor that is killed, a machine that reboots, and the files
that pile up meanwhile. This page says what ATROX does about each, what you set up
once, and how it is tested. The goal feature itself is described in
[DESIGN.md section 12a](DESIGN.md#12a-goals-m7).

## What can go wrong, and what happens

| Failure | What ATROX does |
|---|---|
| The model server stops answering (crash, reload, network) | The work session ends as an **outage**: no session of the budget is used, nothing counts as a session without progress. The supervisor waits with exponential back-off (`[watchdog] first_wait_s`, doubled up to `max_wait_s`) and asks the server (`GET /models`, never a generation request) until it answers. Each step is a `warning` on the goal's stream: `goal.waiting_for_infrastructure`, then `goal.infrastructure_back`. |
| The model server stays away | Only if you set `[watchdog] restart_command`: after `restart_after` failed checks the command runs (`goal.model_restart`, then `goal.model_restarted` or `goal.model_restart_failed`), at most `max_restarts` runs per outage (a restart declined because another goal just restarted the server does not count) and once per `restart_cooldown_s` for the whole ATROX home, whichever goal asks. Otherwise ATROX only waits. |
| The verifier cannot run (Docker cannot start its container, a mount answers `Input/output error`, the script cannot be staged, `docker run` hangs) | An **infrastructure error**, not a failed verification: no session is used, `verify_failures` does not grow, and the goal stays `verifying`. The supervisor waits (`goal.waiting_for_infrastructure`, the problem starting with `the verifier could not run`) and runs the verifier again; each further such error in a row doubles the first wait, up to `max_wait_s`. After `[watchdog] max_verifier_errors` (5) such errors in a row the goal is `blocked` with the last error (for example a workspace the verifier's uid 1000 cannot read after a `chmod 000`, which no session can repair); the count is kept in the state file (`infra_failures`) across restarts, and a verdict or `atrox goal resume` resets it. A `docker run` that outlives the goal's verifier timeout by two minutes counts as such an error, not as a timeout of the script: `timeout` is the container's PID 1 and ends the script well before. A `verify.sh` that runs and exits non-zero (any status) is a normal failed verification. On Docker Desktop for Windows a workspace more than 16 folders below the drive cannot be shared with the container (the sandbox refuses to start for one, 14 with guardrails on; see SECURITY.md): move it to a shorter path. |
| Docker or the sandbox container is gone | The next work session starts the container again (`docker compose up` creates what is missing). A background job that ran in the old container is reported as lost to the session that waited for it. The verifier always runs in a fresh one-off container. |
| The supervisor process is killed (`kill -9`, `taskkill /F`, a crash, a reboot) | The goal's state file is written atomically after every transition, and tokens are written as each model response completes, so nothing is lost. `atrox goal resume` (or the service below) takes the goal up exactly where it was: a session that was cut off counts as used and a fresh one starts; an interrupted verification runs again; a sleep or a wait for a job goes on. |
| Two supervisors try to run one goal | Every goal has a run lock, an operating-system lock that the system releases when its holder dies, however it dies. A second supervisor cannot take it and does not run. A lock can therefore never go stale; `run.owner` next to it only names the holder for `atrox goal status`. |
| A request times out or the server answers 5xx | The server may have read the prompt (the expensive part), so the request is charged the harness's estimate, and a goal whose requests always time out runs out of its token budget. Only a request that provably never left (the connection refused, the name did not resolve) costs nothing. |
| A headless run (`atrox -p`) loses the model server | It ends the turn as `provider_unavailable` (exit code 3, resumable), as before. With `[watchdog] interactive_wait_s` above 0 it waits instead, publishing `model.waiting`, `model.restart` ... `model.back` warnings, and carries the turn on once the server answers. As in the terminal UI (`atrox.app.outages`), a turn's outages share one back-off (a server that answers the health check but refuses the chat is not asked again every few seconds), one cap on the time spent waiting (`interactive_wait_s`, summed) and the turn's step, token and time budgets; at the cap the turn stops, exit code 3, resumable. |
| The terminal UI loses the model server (at startup or mid-turn) | It waits, always: the status line and a notice count down to the next check (`model server unavailable — retrying in Ns`), Ctrl+R checks at once, Esc stops waiting, and the turn carries on by itself once the server answers. Slash commands that need no model keep working and typed messages are queued. One turn's outages share one back-off (a server that answers the health check but refuses the chat is not asked again every few seconds), one cap on waiting (`watchdog.tui_wait_s`, default 30 min, then the turn stops, resumable) and the turn's step, token and time budgets. The steps are `model.*` warnings in the trace, as for `-p`. See [the terminal UI](guide/tui.md#when-the-model-server-goes-away). |
| The disk fills up with traces, sessions and logs | `atrox gc` (and, every `[hygiene] auto_interval_s`, any running supervisor) removes what is old by the limits of `[hygiene]`, never anything a running session needs. See below. |

## Set up once

### The restart command (optional)

Nothing is ever run unless you set it, and only your own `~/.atrox/config.toml`, the
environment or the command line can set it (a project file cannot, trusted or not):

```toml
[watchdog]
# LM Studio: load the model again (the server itself must be running).
restart_command = ["lms", "load", "qwen/qwen3-coder-30b", "--yes"]
restart_after = 2          # failed health checks in a row before it runs
restart_cooldown_s = 900   # at most once per 15 minutes, across all goals
restart_timeout_s = 180
max_restarts = 3           # per outage; then the watchdog only waits
first_wait_s = 30
max_wait_s = 600
```

The command runs without a shell, with a timeout and a capped output, under a lock in
`~/.atrox/watchdog/` so two goals never restart the server at once, and every run is
written to the audit log (`watchdog.restart`). Use any command that brings your server
back: `lms server start`, `systemctl --user restart llama-server`, a script of your own.

### Resume at login

`atrox goal resume --all` starts a supervisor for every goal, in every workspace that
has goals (from whatever directory it runs), that can run (active, working, sleeping,
waiting for a job or verifying) and that nobody runs, one goal at a time per workspace
(the next one starts when it ends). Paused and blocked goals stay as they are: they wait
for you. `--this-workspace` keeps it to the current directory's workspace
(`--all-workspaces` is accepted for older service files and changes nothing), and `--rescan 5m` keeps it running and
looking again every five minutes, so a goal whose terminal was closed is picked up. Two
copies at once are harmless: each goal runs once, whoever takes its lock first.

* **Linux (systemd):** [`service/atrox-goals.service`](service/atrox-goals.service), a
  user unit with `Restart=on-failure`: 10 s after a crash, then longer after each
  further one, up to 10 minutes (`RestartSteps`, `RestartMaxDelaySec`; systemd 254 or
  later), and at most 10 starts in 30 minutes, after which systemd gives up and shows
  the unit as failed (a broken configuration does not restart for ever; fix it, then
  `systemctl --user reset-failed atrox-goals`). Copy it to `~/.config/systemd/user/`,
  then `systemctl --user enable --now atrox-goals`; `loginctl enable-linger` keeps it
  running while you are logged out.
* **Windows (Task Scheduler):**
  [`service/register-atrox-goals.ps1`](service/register-atrox-goals.ps1) registers a
  task for your account (no administrator rights needed). Task Scheduler's own
  "restart on failure" does not run a task again after its program exits with an
  error, so the task runs [`service/run-atrox-goals.ps1`](service/run-atrox-goals.ps1),
  a loop that starts `atrox` again after every exit, 10 s after the first and doubling
  up to 10 minutes (a run of 10 minutes or more resets the wait); exit code 3 (stopped
  on request) ends it. The task starts at logon (one minute late, for Docker Desktop
  and the model server) and again every 5 minutes; a start while it runs is ignored,
  so a killed loop is back within 5 minutes. The log is
  `%LOCALAPPDATA%\atrox\goals-service.log`.
  [`service/atrox-goals.xml`](service/atrox-goals.xml) is the same task for
  `schtasks /Create /XML`. Both were checked on Windows 11: a program that keeps
  failing is started again after 10, 20, 40 s ..., and the killed loop was back at
  the next repetition.

Stopping the service (SIGINT, Ctrl+C) stops every supervisor at once; the goals keep
their states and are taken up at the next start (exit code 3, not a failure).

## Disk and log hygiene

`atrox gc` cleans up by the limits of `[hygiene]` (`--dry-run` says what would go,
`--json` gives the details). Running goal supervisors do the same on their own, at most
once per `auto_interval_s` (six hours) for the whole home.

| What | Limit (default) | How |
|---|---|---|
| Traces (`~/.atrox/traces`) | `traces_max_age_days` (30), `traces_max_bytes` (2 GiB) | removed oldest first; one trace is also capped where it is written (`tracing.max_bytes`) |
| Session files (`~/.atrox/sessions`) | `sessions_max_age_days` (90), `sessions_max_bytes` (2 GiB) | removed when not written for that long, then the least recently written while over the cap |
| Spilled tool output (`.agent/logs/out`) | `spill_max_age_days` (14), `spill_max_bytes` (512 MiB) per workspace | removed oldest first |
| Goal event streams | `goal_events_max_bytes` (64 MiB) | rotated by the supervisor itself (`events.1.jsonl` keeps the previous part; `seq` goes on) |
| Verifier logs | `verify_logs_kept` (50) per goal | the oldest removed |
| Snapshots (undo) | `snapshots_max_age_days` (30), `snapshots_per_session` (200) | `git gc` of the snapshot store; the newest snapshot always stays |
| Audit log | `audit_archive_bytes` (256 MiB) | **archived**, never deleted: older segments move to `audit/archive/` behind a link record, and `atrox audit verify` still checks the whole chain |
| Quarantined file versions | `quarantine_max_age_days` (90) | removed (they are also capped by count and size where they are kept) |
| Temporary files of interrupted writes | `temp_max_age_s` (1 h) | removed |
| Lock files of removed sessions and traces | - | removed with their file, and orphans whose file is gone |

Nothing a running session needs is removed: a session or trace file is removed only
while holding the lock its writer holds for as long as it runs, a goal's files only
while holding its run lock, and spilled output newer than the oldest running session
is kept (that session's history may point at it). Known workspaces are the current one
and every workspace that has goals.

## How it is tested

Unit tests drive the watchdog, the supervisor's outages, the fleet and the clean-up
with a fake clock and fake processes (`tests/goals/test_goal_watchdog.py`,
`tests/goals/test_goal_fleet.py`, `tests/app/test_app_hygiene.py`,
`tests/app/test_app_watchdog.py`, `tests/cli/test_cli_reliability.py`).

The soak test, [`evals/soak/soak.py`](../evals/soak/soak.py), runs goals for hours
against a fake OpenAI-compatible model server in a directory of its own (never the
real ATROX home or model server), with the real CLI, the Docker sandbox and the
verifier, while it injects a fault every minute or so: the model server killed (left
for the restart command half of the time), the service and the foreground supervisor
killed hard, the sandbox container killed, the network refused or blackholed, a second
service started next to the first, and old junk files for the clean-up. It checks that
state files stay consistent (revisions, tokens and sessions never go down, sessions
within budget, no session twice), that no goal ever counts more tokens than the server
handed out, that two requests of one goal never overlap (no duplicate supervisor), that
completed goals passed their verifier and goals keep completing, that logs stay within
their caps after each clean-up, and that no container or process is left at the end.

```sh
uv run python evals/soak/soak.py run --hours 2     # compressed: about 2 hours
uv run python evals/soak/soak.py run --hours 12    # the long run
```
