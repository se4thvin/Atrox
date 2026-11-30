# ATROX user guide

ATROX is a terminal coding agent that drives a language model (on your own GPU, or a
hosted API) through multi-step tasks in a sandbox. This guide covers using it. The
design and the code contract are in [DESIGN](../DESIGN.md) and
[ARCHITECTURE](../ARCHITECTURE.md).

**Getting started**

1. [Install](install.md): `uv tool install`, `pipx`, or from source.
2. [First run](getting-started.md): connect a model server, check the setup, run a task.
3. [Local models](local-models.md): LM Studio and llama-server settings that matter.

**Using ATROX**

- [The terminal UI](tui.md): keys, slash commands, approvals.
- [Headless mode](headless.md): `atrox -p`, text and JSONL output, exit codes, sessions.
- [Goals](goals.md): long-horizon work that ends only when a verifier passes.
- [Running for days](running-for-days.md): resume at login, model-server outages and
  restarts, disk clean-up, verifier errors, deep paths on Docker Desktop.
- [Context management](context.md): capping, masking and compaction, what you see,
  what to tune.
- [Command reference](commands.md): every `atrox` subcommand.

**Configuration and safety**

- [Configuration](configuration.md): files, environment variables, flags, trusting a project.
- [Configuration reference](config-reference.md): every key, generated from the code.
- [Sandbox](sandbox.md): Docker or host, GPU, the egress proxy.
- [Permissions and guardrails](safety.md): modes, rules, the master switch, untrusted projects.

**Extending ATROX**

- [Memory](memory.md): the `.agent/` directory.
- [Skills and AGENTS.md](skills.md): project instructions and Agent Skills.
- [MCP servers](mcp.md): tools from Model Context Protocol servers.
- [Hooks](hooks.md): your commands at points of a session.
- [Plugins](plugins.md): Claude Code, Codex and Agent Plugins packages.

**Measuring and fixing**

- [Evals](evals.md): `atrox eval` and Terminal-Bench.
- [Troubleshooting](troubleshooting.md): `atrox doctor` and common problems.
- [FAQ](faq.md).

Reference documents: [event protocol](../PROTOCOL.md) (the JSONL stream),
[permissions in detail](../PERMISSIONS.md), [security model](../SECURITY.md),
[the sandbox image](../../sandbox/README.md), [eval suites](../../evals/README.md).
