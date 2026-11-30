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

**`integrity.restored` warnings** — something changed a memory file, `AGENTS.md` or a
file the host runs without going through an approved path (a `git checkout`, a script,
a background job), and ATROX undid it. The rejected version is kept:
`atrox integrity list`, `atrox integrity show ID`, `atrox integrity restore ID`.

**The session is locked** — another `atrox` process has the same session open (a
second terminal, or a goal's supervisor). Close it, or fork the session
(`atrox sessions fork ID`).

**Compaction failed twice** — the turn stops compacting after two failures in a row
(`context.compaction_stopped`), and may then run out of context. A larger
`context.window_tokens` (if the model allows it) or a smaller
`context.tool_output_cap_tokens` helps; so does splitting the task, or running it as
a [goal](goals.md), whose sessions each start from a fresh context.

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
