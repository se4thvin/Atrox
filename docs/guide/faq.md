# FAQ

**Which model should I use?**
ATROX is developed and measured with a Qwen3.x 27B model at Q4 on a 24 GB GPU; the
[eval numbers](evals.md#reference-numbers) are for that setup. Any model with
reliable native tool calls works. Smaller models work too, with lower pass rates:
run `atrox eval run --suite protocol` to see how yours does. Hosted models (Anthropic,
any OpenAI-compatible API) are supported as well.

**Does it work without a GPU?**
Yes, with a hosted model, or a local model on the CPU if you are patient. The GPU
matters only for the model server, which runs outside ATROX.

**Does it work without Docker?**
With `--sandbox host`, commands run directly on your machine and shell commands ask
before they run. That gives up the main protection against a misbehaving model; see
[Sandbox](sandbox.md#the-host-backend).

**Does it phone home?**
No. ATROX talks to the model server you configure, the MCP servers you configure,
and (when you ask) git remotes for plugins and marketplaces. There is no telemetry.
What the agent does inside the sandbox is up to the agent and the sandbox's network
setting.

**Why does it say my project is not trusted?**
Every directory starts untrusted, because a repository's config, skills, hooks and
MCP servers can change what runs on your machine. `atrox trust` marks it as yours.
See [Permissions](safety.md#trusting-a-project).

**Can I turn all the questions off?**
`--no-guardrails` (or `guardrails.mode = "off"` in your config). The sandbox,
snapshots, undo and the audit log stay on. Lighter options: `accept-edits` mode,
`allow` rules, or `[[permissions.relax]]` for a specific built-in rule.

**Why are MCP tools not in the tool list?**
They are deferred behind `tool_search` and `call_tool`, so that adding a server never
changes the prompt prefix (which would force a local server to re-read the whole
context). See [MCP](mcp.md#how-the-model-sees-mcp-tools).

**Will it run out of context on a long task?**
It can, but rarely ends a turn for that reason now. Tool output is capped and spilled
to files, old tool output is masked in batches, and near the limit the history is
replaced by a structured handoff summary with the files changed and already inspected.
No request is sent that would not fit. In the latest long-horizon run no compaction
failed and no turn ended for lack of context; the task that still fails
(`ledger-migration`) runs out of time instead, re-reading large files after each
compaction. See [Context management](context.md). For work that spans hours, use
[goals](goals.md): each session starts from a fresh context built from the goal, the
handoff and the todo list.

**Can I leave it running for days?**
That is what goals are for. A goal's supervisor waits out a model server that stops
answering (and can restart it with a command you set), continues after a crash or
a reboot when `atrox goal resume --all --all-workspaces` runs at login, and keeps
traces and logs
within limits. See [Running for days](running-for-days.md).

**Can I use my Claude Code skills, hooks and plugins?**
Mostly, yes: Agent Skills, `AGENTS.md`/`CLAUDE.md`, the hooks contract,
`.mcp.json`, and `.claude-plugin/` packages are read as they are. Project-level ones
need your approval first. Plugin subagents run only if they are read-only.

**Where is my data?**
Sessions, traces, snapshots, the audit log and settings in `~/.atrox/`; the project's
memory in its `.agent/`. ATROX itself sends your prompts and the context to the model
server, tool calls to the MCP servers you configured, and git fetches for plugins you
install. Commands the agent runs in the sandbox can reach the network too, unless you
use `sandbox.network = "allowlist"`.

**Is it safe to run on an untrusted repository?**
Safer than running an agent on your host: the sandbox keeps it away from your other
files and credentials, and taint tracking makes the outward-facing actions it
recognises ask a person. It does not stop data leaving with the default open network:
use `sandbox.network = "allowlist"`, and read [SECURITY.md](../SECURITY.md) for
what is and is not covered.

**How do I report a security problem?**
Privately, as described in [SECURITY.md](../SECURITY.md#reporting-a-vulnerability).
