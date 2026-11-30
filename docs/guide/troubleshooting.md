# Troubleshooting

## Start with `atrox doctor`

```bash
atrox doctor                       # in the project directory
atrox doctor --base-url http://localhost:8080/v1 --model qwen3.8-27b
```

It checks, in order: the configuration, the workspace, Docker and compose, the
sandbox image and this project's container, the model server and the model (profile,
loaded or not, context length), the GPU, free disk space in the ATROX home and the
workspace, memory, instruction files, skills, MCP servers, snapshots and the audit
log's hash chain. Each line is `ok`, `warn` or `fail`, with a hint for anything that
is not ok. It accepts the same configuration flags as a session, so it checks exactly
what a session with those flags would use.

## Common problems

**The model server check fails** — start the server (LM Studio: Developer tab
or `lms server start`; llama-server: see [Local models](local-models.md)) or point
ATROX at it with `--base-url` / `provider.base_url`. The URL ends in `/v1`.

**`context.window_tokens is 49152 but <model> is loaded with 8192; using 8192`** — the model was
loaded with a small context (LM Studio's default is often 4K or 8K). Reload it with
49152, or at least 32768. ATROX refuses to start if the loaded context is not larger
than `context.output_reserve`.

**The docker check fails** — start Docker Desktop (or the Docker service). To
run without Docker, `--sandbox host` is possible but gives up the isolation; read
[Sandbox](sandbox.md#the-host-backend) first.

**The first run sits at "starting the sandbox container"** — the image is being
built, once; it takes a few minutes and needs network access to Ubuntu's and
Node.js's servers. `atrox sandbox up --build` shows the build.

**"this workspace is not trusted", or skills "held back because the project is not
trusted"** — expected for every new directory. Run
`atrox trust` if it is your own project; see
[Permissions](safety.md#trusting-a-project).

**A headless run stops with `denial_limit`** — three denials in a row (or twenty in a
turn) end a turn. In `-p` mode every question is a denial. Look at the
`tool.denied` events (or the text transcript) for the rule, then add an `allow` rule,
use `--permission-mode accept-edits` for edits, or trust the project. Built-in
always-ask actions (pushes, HTTP writes, MCP tools) need a person, or a
`[[permissions.relax]]` entry in your config.

**`model server unavailable — retrying in Ns` (TUI), or `-p` ends with
`provider_unavailable` (exit code 3)** — the server stopped answering mid-turn. The
TUI waits for it (Ctrl+R checks now, Esc stops waiting, `/continue` later). `-p`
waits only if `[watchdog] interactive_wait_s` is above 0; otherwise continue with
`atrox --resume SESSION`. To have ATROX restart the server, set
`[watchdog] restart_command`. See
[Running for days](running-for-days.md#when-the-model-server-goes-away).

**Requests time out on long prompts** — prompt processing before the first token is
covered by `provider.timeouts.read_s` (300 s). On slow hardware, or a server shared
with other clients, raise it.

**`container ... is running for another workspace`** — only
when you set `sandbox.container_name` yourself. Stop the other one, or take it over
with `atrox sandbox up --replace`.

**`... is too deep for Docker Desktop` / `Input/output error` (Windows, Docker Desktop)**
— Docker Desktop cannot share a host path with more than 16 names below the drive
with a process that is not root, and the agent runs as uid 1000. ATROX refuses to
create the sandbox container for such a workspace and `atrox doctor` shows a failing
`sandbox mounts` check. With guardrails on, the read-only mounts inside the workspace
(`.git/hooks`, `.agent/notes`) lie 2 folders deeper, so the workspace may be at most
14 folders below the drive (16 without guardrails). Move the project, or clone it or
`git worktree add` it, to a shorter path such as `C:/src/<project>`; a junction or a
`subst` drive does not help. Where ATROX itself is installed, and the ATROX home, do
not matter. A verifier that cannot read the workspace is an infrastructure error;
after five in a row (`[watchdog] max_verifier_errors`) the goal is blocked with the
error. Details: [SECURITY.md](../SECURITY.md), "Docker Desktop's depth limit".

**`path length (atrox home)` warning, or `the evaluation home is too deep` (Windows)**
— Windows opens paths of at most 260 characters unless long paths are enabled for
the system, and ATROX writes files up to about 100 characters below its home. The
deepest ones (integrity blobs named by a 64-character hash) are written through
extended-length paths and work anyway, but the rest need the home to be at most 159
characters long. An evaluation's home is `<--out>/home`, by default
`~/.atrox/evals/<time>/home`. Set `paths.home` (or `ATROX_PATHS__HOME`) or `--out` to
a shorter directory, or enable long paths (`LongPathsEnabled` = 1 under
`HKLM\SYSTEM\CurrentControlSet\Control\FileSystem`).

**A goal stays `verifying`, or is blocked with `the verifier could not start N times
in a row`** — the verifier never got to run its script: Docker is not running, the
sandbox image is missing, or the workspace cannot be read (its permissions, or its
depth on Docker Desktop). This is not a failed verification and uses no session.
`atrox goal watch ID` shows each `goal.waiting_for_infrastructure` with the error.
Fix the cause, then `atrox goal resume ID`. See
[Goals](goals.md#when-the-verifier-cannot-run).

**A goal is `blocked`: `an action needs your approval and nobody could be asked`**
— its session, run from `atrox goal start`, `resume` or the login service, wanted
something that asks (the reason names the tool and the rule), and nobody can answer
there. Goals edit workspace files without asking (`accept-edits`, unless you set a
mode), but pushes, host-executed files, outward tools and edits outside the
workspace need you. Add an `allow` rule or a `[[permissions.relax]]` entry, or
resume the goal in the TUI to be asked; then `atrox goal resume ID`. If every edit
is denied, check the `mode` line of `atrox goal status ID`: your config, an
environment variable or the goal file chose `default` or `plan`; see
[Running for days](running-for-days.md#permissions-for-goals-nobody-watches).

**`atrox goal resume --all` says `no goal to take up`** — paused, blocked, draft and
finished goals are left for you, and goals another process runs are skipped. The line
says how many workspaces it looked at; with `--this-workspace` it looks only at the
current directory's and names how many goals other workspaces could run. Use
`atrox goal list`, then `atrox goal resume ID` (or `atrox goal start ID` for a
draft).

**`integrity.restored` warnings** — something changed a memory file, `AGENTS.md` or a
file the host runs without going through an approved path (a `git checkout`, a script,
a background job), and ATROX undid it. The rejected version is kept:
`atrox integrity list`, `atrox integrity show ID`, `atrox integrity restore ID`.

**The session is locked** — another `atrox` process has the same session open (a
second terminal, or a goal's supervisor). Close it, or fork the session
(`atrox sessions fork ID`).

**`context.summary_repaired`** — the compaction summary lost its last sections
(usually at the output limit); they were filled in from the previous summary or
marked as not written, and the compaction worked. If it happens often, raise
`context.summary_max_tokens` (and, if needed, `context.output_reserve`).

**Compaction failed twice** — the turn stops compacting after two failures in a row
(`context.compaction_stopped`); it still compacts when the context is really full,
and may then run out of context (`context_overflow`). A larger
`context.window_tokens` (if the model allows it) or a smaller
`context.tool_output_cap_tokens` helps; so does splitting the task, or running it as
a [goal](goals.md), whose sessions each start from a fresh context. See
[Context management](context.md).

**`context.length_exceeded` from the server** — the server counted more tokens than
ATROX estimated. ATROX compacts and retries; if it keeps happening, raise
`context.prompt_margin_fraction` or `context.slack_tokens`.

**The disk fills up with traces and logs** — `atrox gc --dry-run` shows what the
`[hygiene]` limits would remove, `atrox gc` removes it; running goal supervisors do
it every six hours. See [Running for days](running-for-days.md#disk-and-logs).

## Where to look

| What | Where |
|---|---|
| Effective configuration and its sources | `atrox config show --sources` |
| Session transcript | `atrox sessions show ID` |
| Every event of a session | `~/.atrox/traces/<session id>.jsonl` (format: [PROTOCOL.md](../PROTOCOL.md)) |
| Token, cache and timing metrics | `~/.atrox/traces/<session id>.metrics.jsonl` |
| Full output of a tool result that was cut | `.agent/logs/out/` in the project |
| Who approved what | `atrox audit verify`, `~/.atrox/audit/` |

When you report a bug, include `atrox --version`, the `atrox doctor` output and, if
you can, the trace of the session (it contains your prompts and tool output: check it
before sharing).
