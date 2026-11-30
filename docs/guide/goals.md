# Goals

A goal is a long-horizon objective that outlives any single session. You define what
"done" means as a script; a **supervisor** runs work sessions until that script
passes, a budget runs out, or you stop it. Each session starts from a fresh context
rebuilt from the goal file, the handoff in `progress.md`, the todo list and memory,
never from a giant transcript. The agent can sleep, or wait for a background job, at
no token cost; the supervisor wakes it.

The model can only *claim* completion. The goal is completed when your `verify.sh`
exits 0, run from an approved copy the agent cannot touch.

## A worked example

A project with a bug and a test for it:

```text
calc/
  calc.py              def add(a, b): return a - b
  tests/test_calc.py   asserts add(2, 3) == 5 and add(-1, 1) == 0, prints "ok"
  verify.sh
```

`tests/test_calc.py`:

```python
import sys

sys.path.insert(0, "/workspace")
from calc import add

assert add(2, 3) == 5
assert add(-1, 1) == 0
print("ok")
```

`verify.sh` decides when the goal is met. It runs in a fresh container with the
workspace mounted at `/workspace`, no network and a clean environment, so run the
test **by explicit path**:

```bash
#!/usr/bin/env bash
set -euo pipefail
python3 /workspace/tests/test_calc.py
```

Define the goal. `--pin` records the test's hash in the approved `verify.sh`, so the
goal fails if the agent edits or deletes the test (or plants a module that shadows
it) instead of fixing the code:

```bash
cd calc
atrox trust                    # your own project: sessions start untainted
atrox goal new \
  --objective "Make tests/test_calc.py pass by fixing calc.py." \
  --criterion "python3 tests/test_calc.py prints ok" \
  --verify verify.sh --pin tests/test_calc.py \
  --wall-clock 1h --tokens 500k --max-sessions 3
```

```text
created goal_01M8MAXS6VMX5PMYJSWCRNFRZK: Make tests/test_calc.py pass by fixing calc.py.
  .../calc/.agent/goals/goal_01M8MAXS6VMX5PMYJSWCRNFRZK/goal.md
  verify.sh approved; the supervisor only ever runs this copy
start it with `atrox goal start goal_01M8MAXS6VMX5PMYJSWCRNFRZK`
```

Run it from the command line (or with `/goal start` in the [TUI](#from-the-terminal-ui)).
Like `atrox -p`, a goal's sessions use `accept-edits` unless you set a mode, so they
edit files in the workspace without asking (see [Safety](#safety)):

```bash
atrox goal start goal_01M8MAXS
```

```text
19:01:23  supervising goal_01M8MAXS6VMX5PMYJSWCRNFRZK (active)
19:01:23  working  (session 1 starting)
19:06:53  verifying  (session 1 claims completion)
19:06:55  verify.sh passed (exit 0, 0.6s)
19:06:55  completed  (verify.sh passed)
19:06:55  supervisor stopped, goal completed: verify.sh passed
```

```bash
atrox goal status goal_01M8MAXS
```

```text
goal_01M8MAXS6VMX5PMYJSWCRNFRZK: Make tests/test_calc.py pass by fixing calc.py.
  state     completed
  why       verify.sh passed
  sessions  1 of 3
  tokens    26335 of 500000
  deadline  2026-11-29T20:01:23Z
  mode      accept-edits (unattended: what needs approval blocks the goal; in the TUI you are asked)
  verifier  passed at 2026-11-29T19:06:55Z (exit 0)
```

Had the verifier failed, the tail of its output would have gone into the next
session's prompt, and the supervisor would have started that session.

`atrox goal new` without options asks for what is missing when run in a terminal;
`--start` starts the goal right away.

## The goal file

`atrox goal new` writes `.agent/goals/<id>/goal.md` (and `verify.sh` next to it):

```markdown
---
id: goal_01M8MAXS6VMX5PMYJSWCRNFRZK
title: Make tests/test_calc.py pass by fixing calc.py.
created: 2026-11-29T19:00:58Z
status: draft
verify: verify.sh
verify_timeout: 10m
verify_network: off
budgets:
  wall_clock: 1h
  tokens: 500000
  max_sessions: 3
  session_steps: 60
  no_progress_sessions: 3
---

# Objective

Make tests/test_calc.py pass by fixing calc.py.

# Success criteria

- python3 tests/test_calc.py prints ok
```

`status` mirrors the supervisor's state; editing it changes nothing. An optional
`permission_mode: default | accept-edits | plan` line makes the goal's sessions
stricter than your mode (never looser; see [Safety](#safety)). The goal files
are protected like memory files: read-only in the container, and the supervisor uses
its own approved copy under `~/.atrox/goals/`, restoring the workspace copy if it
changes. To change a goal: `atrox goal pause ID`, edit the files, then
`atrox goal approve ID` (shows the diff and asks).

## Budgets

| Option | Default | Meaning |
|---|---|---|
| `--wall-clock DUR` | `1d` | from start to deadline (`8h`, `2d`, `1h30m`); paused or blocked time is added back |
| `--tokens N` | `5M` | every model response of the goal's sessions |
| `--max-sessions N` | 20 | work sessions started |
| `--session-steps N` | 60 | model requests per session |
| `--no-progress N` | 3 | sessions in a row without progress before the goal waits for you |
| `--verify-timeout DUR` | `10m` | how long `verify.sh` may run |
| `--verify-network` | off | give the verifier's container a network |

When the model server or the sandbox is down, the supervisor waits with back-off
and health checks; that time does not use up sessions or tokens, but it does count
against the wall-clock budget. A goal that runs out of a
budget **fails**; `atrox goal extend ID --sessions 2 --tokens 1M` adds to it and makes
the goal active again, then `atrox goal resume ID` carries on.

## Lifecycle

```text
DRAFT → ACTIVE → WORKING ⇄ SLEEPING / WAITING_ON_JOB → VERIFYING → COMPLETED
                                         also BLOCKED, FAILED, CANCELLED
```

| Command | Effect |
|---|---|
| `atrox goal list` / `status [ID]` | where goals stand |
| `atrox goal watch ID` | follow the events as they happen (`--json`: raw lines) |
| `atrox goal pause ID` | the running supervisor stops its session cleanly; background jobs are stopped |
| `atrox goal resume ID [--message TEXT]` | carry on after a pause, a block, a crash or a reboot, optionally with a note for the next session |
| `atrox goal wake ID` | wake a sleeping goal, or one waiting for a job, now |
| `atrox goal cancel ID` | cancel for good |
| `atrox goal confirm ID` | complete a goal that has no verifier (`--no-verify`) |

The state is written atomically after every transition, so `atrox goal resume`
continues after a crash or a reboot. The agent ends a session with
`sleep(until | duration, reason)` or `wait_for_job(job_id)` when it has nothing to do
until a timer or a background job; the supervisor wakes it.

To take goals up again by themselves after a crash or a reboot, run
`atrox goal resume --all` at login (a systemd unit and a scheduled task are provided).
It takes up the goals of every workspace that has goals, from whatever directory it
runs; `--this-workspace` keeps it to the current one.
A model server that goes away is waited out with back-off, and optionally restarted
with a command of your own (`[watchdog]`); `atrox gc` keeps traces and logs within the
`[hygiene]` limits. See [Running for days](running-for-days.md).

## When the verifier cannot run

A `verify.sh` that runs and exits non-zero (with any status), or runs past
`verify_timeout`, is a failed verification: the next session gets the tail of its
output. A verifier that never got to run is different: Docker could not start its
container, the workspace could not be read (a `chmod 000`, or a path too deep for
Docker Desktop), or `docker run` hung. That is an **infrastructure error**. It uses
no session and does not count as a failed verification. The goal stays `verifying`,
the supervisor waits (`goal.waiting_for_infrastructure`; each such error in a row
doubles the first wait) and runs the verifier again. After
`[watchdog] max_verifier_errors` (5) in a row, the goal is **blocked** with the error:

```text
the verifier could not start 5 times in a row: <error>. No session can fix that: check
that the sandbox image exists and the workspace can be read (its permissions, and on
Docker Desktop its depth), then `atrox goal resume goal_01M8MAXS6VMX5PMYJSWCRNFRZK`
```

The count survives a restart of the supervisor; a verdict or `atrox goal resume`
resets it. The approved `verify.sh` is sent to the container on standard input, not
mounted, so nothing the script starts can rewrite it while it runs, and the script's
own standard input is empty (`/dev/null`).

## From the terminal UI

| Command | Effect |
|---|---|
| `/goal` | list the goals and where they stand |
| `/goal status ID` | one goal in detail |
| `/goal new OBJECTIVE [--verify PATH]` | define a goal (a draft) |
| `/goal start ID` | start a draft and supervise it in the TUI |
| `/goal resume ID [MESSAGE]` | carry on after a pause or a block, with a note for the next session, supervised in the TUI |
| `/goal watch ID` | follow a goal another process supervises |
| `/goal pause ID`, `/goal cancel ID` | pause or cancel (its supervisor is asked) |
| `/goal wake ID` | wake a sleeping or waiting goal now |
| `/goal extend ID [--sessions N] [--tokens N] [--time DURATION]` | raise the budget of a goal that ran out of one |
| `/goal confirm ID` | complete a goal that has no verifier |

`/goal start` and `/goal resume` run the supervisor inside the TUI, with a live panel
above the prompt: state, sessions, tokens and time left, what a sleeping goal waits
for, the reason for a block, taint, and the last verifier verdict with the tail of
its output. Approval requests of the goal's work sessions appear as ordinary cards,
marked with the goal, so in the TUI a person *can* answer them.

**One writer per workspace.** While a goal runs, the chat is read-only: sending a
message, `/continue`, `/undo`, `/rewind`, `/compact`, `/trust` and plugin commands
are refused with a notice; commands that only read still work. Only one goal per
workspace can be active at a time. If another process (an `atrox goal resume` in
another terminal) already supervises the goal, the TUI follows it instead of
starting a second supervisor, and it picks up a goal started elsewhere on its own.
Closing the TUI pauses a goal it supervises (resume it later with `/goal resume` or
`atrox goal resume`); a goal it only follows keeps running.

## Writing a good verifier

The verifier trusts two things: the sandbox image, and the workspace contents it
reads. The workspace is what is being verified, so anything the agent controls can
make a weak verifier pass.

- Check what you care about, not what is easy: run the tests, compare outputs, check
  that nothing was deleted.
- `--pin` every file the agent must not change: tests, fixtures, `conftest.py`,
  `pytest.ini`, `pyproject.toml`. For a pinned Python file the check also fails when
  something could be loaded in its place (a same-name package, bytecode, a `.pth`
  file, `sitecustomize.py`).
- Run tests by explicit path (`python3 /workspace/tests/test_x.py`,
  `pytest /workspace/tests/test_x.py`), never by module name.
- A virtual environment inside the workspace has `.pth` files and fails a pinned
  check; put what the verifier needs into the sandbox image instead.
- Keep it deterministic and offline (`--verify-network` only if it must).

Details: [SECURITY.md](../SECURITY.md#other-limits-worth-knowing) and
[PERMISSIONS.md](../PERMISSIONS.md#goals).

## Safety

A goal's sessions are ordinary sessions with your configuration, rules, trust and
guardrails. Their permission mode is `accept-edits` unless you set one (your config,
`ATROX_PERMISSIONS__MODE`, `--permission-mode`; an explicit `default` is respected),
as for `atrox -p`. The goal file's `permission_mode` can only make it stricter, and a
project config cannot set it. `atrox goal status ID` shows the mode.

What still needs approval (pushes, host-executed files such as `.envrc` or git
hooks, outward tools, edits outside the workspace, your `ask` rules) needs you.
Supervised in the TUI, it is put to you as an approval card. Supervised from the
command line or the login service, nobody is at the keyboard: the request is denied
(approved instead with `permissions.unattended = "allow"`, except in a tainted
goal), the model is told, and when the session ends the goal is **blocked** with the
action in its reason. Allow it with a rule, or resume the goal in the TUI to be
asked. Taint is sticky for the goal:
once one of its sessions is tainted, every later session starts tainted. Do not chat
in another session of the same workspace while a supervisor works.
