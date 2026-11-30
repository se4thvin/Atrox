# ATROX

ATROX is a terminal coding agent built for local models. It drives a model on your own
GPU (through LM Studio, llama-server or any OpenAI-compatible server) or a hosted API
(Anthropic, OpenAI-compatible) through multi-step tasks in a Docker sandbox, with a
terminal UI, a headless mode for scripts, and support for MCP, Agent Skills,
AGENTS.md, hooks and Claude Code / Codex plugins.

![The ATROX terminal UI](docs/images/tui.svg)

## What it is, honestly

- **Built around one consumer GPU.** The reference setup is a Qwen3.x 27B model at Q4
  on a 24 GB card with a 49K-token context. The harness is shaped by that: history is
  append-only so the server's prompt cache stays warm, tool output is capped and
  spilled to files, old output is masked in batches, and a structured handoff
  summary replaces the history near the limit. MCP tools are found through
  `tool_search` so the prompt prefix never changes.
- **Safety in code, not in the model.** A deterministic permission engine, a hardened
  sandbox container (open network by default; an allowlist proxy is opt-in), taint
  tracking for untrusted content, snapshots before every write step with undo, and a
  hash-chained audit log. One switch turns the guardrails
  off when you want full autonomy; undo and the audit log stay on.
- **Goals.** Hand it an objective and a `verify.sh`; a supervisor runs fresh sessions,
  sleeps through long jobs, and completes the goal only when the verifier passes.
- **Measured.** The numbers below come from the eval suites in this repository, with
  their caveats.

### Measured so far

Qwen3.8 27B (abliterated, Q4) in LM Studio on one 24 GB GPU, default configuration,
Docker sandbox:

| Benchmark | Result | 95% CI (Wilson) |
|---|---|---|
| `protocol` + `coding-small` suites (15 tasks × 3 runs) | 45/45 | 92–100% |
| `long-horizon` suite (5 tasks × 2 runs, each sized past one 49K window) | 6/10 | 31–83% |
| Terminal-Bench 2.1, first 5 tasks of the weekly subset, default timeouts | 2/5 | 12–77% |

Caveats: the 45/45 combines two context sizes: 39 runs at a 32,768-token context, and
6 re-runs at 49,152 for two tasks changed after review. The first two suites pass
every time at this size, so they are a regression net, not a score. The
Terminal-Bench run had n = 5 (interval 12–77%) on a single-slot model server that was
shared with another agent's eval runs at the time; four of the five trials hit the
task's time limit at about 36 tokens/s, and one of the two passes got its reward
although it had run into the agent timeout. The long-horizon row is the run after
the context fixes of #86. An earlier run passed 8/10, which n = 10 cannot tell apart.
Since #86 none of the run's compactions failed and no turn ended for lack of
context. Details and how to reproduce:
[Evals](docs/guide/evals.md).

## Quickstart

You need Python 3.11+, Docker, git and a model server.

ATROX is not on PyPI yet. Until it is, build the wheel from a checkout and install
it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/se4thvin/Atrox.git
cd Atrox
uv build
uv tool install dist/atrox-0.1.0-py3-none-any.whl
```

Once v0.1.0 is tagged, the same wheel is attached to its
[GitHub release](https://github.com/se4thvin/Atrox/releases), and after the PyPI
release `uv tool install atrox` (or `pipx install atrox`) is enough. To run the
checkout without installing it: `uv sync`, then `uv run atrox`. See
[Install](docs/guide/install.md).

### With LM Studio

1. Load a model that is good at tool calls (a Qwen3.x model, for example) with a
   context length of **49152** (at least 32768), Flash Attention on, K/V cache
   quantisation `Q8_0`, and one parallel request.
2. Start the local server (port 1234, the default ATROX uses).
3. In a project of your own:

   ```bash
   atrox trust       # this project is yours (see "Trusted and untrusted projects" below)
   atrox doctor      # checks Docker, the sandbox image, the model server, the GPU, disk space
   atrox -p "create hello.py that prints hello, run it, and tell me the output"
   atrox             # the terminal UI
   ```

The first run builds the sandbox image (a few minutes, once).

### With llama-server

```bash
llama-server -m model.gguf --jinja -fa on -c 49152 \
  -ctk q8_0 -ctv q8_0 --parallel 1 --cache-reuse 0 -ngl 99 --port 8080
atrox --base-url http://localhost:8080/v1 doctor
atrox --base-url http://localhost:8080/v1
```

or set `base_url` once in `~/.atrox/config.toml` under `[provider]`. Why these
settings: [Local models](docs/guide/local-models.md).

### With a hosted model

```bash
export ANTHROPIC_API_KEY=...
atrox --provider anthropic --model claude-haiku-5-5
```

Any OpenAI-compatible service works with `provider.base_url`,
`provider.api_key_env` (the name of the variable holding the key) and
`provider.model`.

### Trusted and untrusted projects

ATROX treats every directory as someone else's until you run `atrox trust` in it.
In an untrusted directory the project's config, skills, hooks and MCP servers are
held back, and every session starts *tainted*: each run prints a warning, the
outward-facing actions ATROX recognises need a person's approval every time (with
`-p` they are denied), and memory writes go to `.agent/inbox/`. That is the right
setting for a repository you cloned from someone else; for your own project, run
`atrox trust` once before the first session there. See
[Permissions and guardrails](docs/guide/safety.md#trusting-a-project).

## Features

- **Terminal UI**: streaming, steer (Enter) / queue (Tab) / interrupt (Esc) while the
  agent works, approval cards showing the exact command or diff, slash commands,
  `@file` completion, resume and fork. [Guide](docs/guide/tui.md)
- **Headless**: `atrox -p TASK` with a text transcript or a versioned JSONL event
  stream, documented exit codes, resumable sessions. [Guide](docs/guide/headless.md)
- **Context management**: tier-0 output capping and spill files, batched masking,
  handoff-summary compaction, a prompt-size check before every request, cache
  metrics. [Guide](docs/guide/context.md)
- **Memory** in plain Markdown under `.agent/`: one fact per note, a generated
  index, a handoff file, an append-only action log, an inbox for notes from tainted
  sessions. [Guide](docs/guide/memory.md)
- **Ecosystem**: [MCP](docs/guide/mcp.md) client (stdio and Streamable HTTP, OAuth),
  [Agent Skills and AGENTS.md](docs/guide/skills.md), Claude Code-compatible
  [hooks](docs/guide/hooks.md), [plugins](docs/guide/plugins.md) in Agent Plugins,
  Claude Code and Codex layouts, config importers for Claude, Codex, Cursor, Goose
  and LM Studio.
- **Goals**: long-horizon objectives with budgets, sleep and background jobs, and
  verified completion. [Guide](docs/guide/goals.md)
- **Multi-day operation**: a model-server watchdog with an optional restart
  command, `atrox goal resume --all` at login (every workspace's goals; systemd and
  Task Scheduler examples),
  and `atrox gc` with disk caps. [Guide](docs/guide/running-for-days.md)
- **Evals**: `atrox eval` suites with Wilson intervals and significance tests, and a
  Terminal-Bench adapter through Harbor. [Guide](docs/guide/evals.md)

## Safety model

Assume the model can be hijacked. Only deterministic harness code grants an action.
Commands run in a hardened container (non-root, read-only root file system, no
capabilities, only the workspace mounted, no credentials inside), which limits what
the agent can do to your files and your machine. **It does not stop data from
leaving:** the sandbox network is open by default, so a hijacked agent can send the
workspace out, for example from a script or `python -c`. To contain that, use the
allowlist egress proxy (`sandbox.network = "allowlist"`). The harness's own outward
tools (MCP tools, web tools) always ask; for shell commands, a classifier asks
before the outward-facing and host-executed actions it recognises (pushes, HTTP
writes, `ssh`, writes to git hooks ...), showing the exact command. That classifier
is a tripwire: a script file or code in another language gets past it. Untrusted
content marks the session tainted, after which those actions need a person every
time; every write step is snapshotted and every decision audited. Read
[Permissions and guardrails](docs/guide/safety.md), then
[SECURITY.md](docs/SECURITY.md) for the threat model and known limits.

## Documentation

- [User guide](docs/guide/README.md): install, first run, TUI, headless, configuration
  ([reference](docs/guide/config-reference.md)), sandbox, permissions, memory, skills,
  MCP, hooks, plugins, goals, running for days, context management, evals, local
  models, troubleshooting, FAQ.
- [Design](docs/DESIGN.md) · [Architecture](docs/ARCHITECTURE.md) ·
  [Event protocol](docs/PROTOCOL.md) · [Permissions](docs/PERMISSIONS.md) ·
  [Running for days](docs/RELIABILITY.md) ·
  [Security](docs/SECURITY.md) · [Changelog](CHANGELOG.md) ·
  [Contributing](CONTRIBUTING.md)

## Project status

Alpha: **v0.1.0** is the first release. All milestones of the
[design](docs/DESIGN.md#12-milestones) through M6 are merged, and M7 (goals) is
merged in its core form, including supervising goals inside the TUI and multi-day
operation. Configuration keys and the event protocol are versioned but may still
change before 1.0; see the [changelog](CHANGELOG.md). Developed and tested on Linux
and Windows (Python 3.11 and 3.12). Progress is tracked on the [board](https://github.com/users/se4thvin/projects/2).

## License

MIT
