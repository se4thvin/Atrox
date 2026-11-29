# ATROX

A local-first agent harness for the terminal. ATROX drives a model on your own GPU — or any OpenAI-compatible or Anthropic API — through long, multi-step tasks in a sandbox, with context that doesn't run out, memory kept in plain markdown, and support for the MCP, Agent Skills, AGENTS.md, hooks and plugin ecosystems.

> **Status: under construction.** Follow progress on the [board](https://github.com/users/se4thvin/projects/2).

## Highlights (planned)

- **Built for local models.** Tuned for ~30B models on a single 24 GB GPU: append-only history that keeps llama.cpp's prompt cache warm, tool-call repair, small core toolset.
- **Context that survives.** Tool output is capped and spilled to files, old output is masked in batches, and a structured handoff summary takes over near the limit.
- **Markdown memory with guard rails.** One fact per file, a small index, an append-only action log, and an inbox for anything learned from untrusted content.
- **Standards, not lock-in.** MCP client, Agent Skills, AGENTS.md, Claude/Codex-compatible hooks and plugins.
- **Safety in code, not in the model.** Deterministic permission engine, sandboxed execution, snapshots and undo, audit log — and a single switch to turn guardrails off when you want full autonomy.
- **Goals.** Hand ATROX a long-horizon objective; it works across sessions, sleeps while jobs run, and finishes only when a verifier passes.

## Try it

Needs [uv](https://docs.astral.sh/uv/), Docker, and a model server that speaks the OpenAI Chat Completions API. The default is LM Studio on `http://localhost:1234/v1`.

```bash
uv sync
uv run atrox doctor          # checks Docker, the sandbox image, the model server, the GPU, disk space
uv run atrox -p "create hello.py that prints hello, run it, and tell me the output"
```

The first run builds the sandbox image (a few minutes, once). `-p` runs one task to completion without a UI:

```bash
atrox -p "fix the failing test" --format text     # a transcript for people (the default on a terminal)
atrox -p "fix the failing test" > run.jsonl       # the event stream as JSONL (the default when piped)
atrox --continue -p "now add a test for it"       # carry on with this directory's last session
atrox --resume <session> [-p "..."]               # continue any stored session
atrox sessions list | show <id> | fork <id>       # stored sessions (~/.atrox/sessions)
atrox config show --sources                       # the effective configuration and where each value comes from
atrox sandbox up | down | status | shell          # the per-project sandbox container
atrox trust [DIR] | --list | --revoke [DIR]       # trust a project's .atrox/config.toml (and its skills)
atrox undo | rewind N                             # take back the agent's last (N) write steps
atrox snapshots list | diff <id> [<id>]           # the snapshots taken before each write step
atrox audit verify                                # check the hash chain of ~/.atrox/audit
atrox mcp list [--probe] | import <tool> | trust [NAME] | login NAME   # MCP servers (~/.atrox/mcp.json)
atrox memory show | garden [--apply]              # the workspace's memory in .agent/
atrox skills list                                 # Agent Skills a session here would have
```

Sessions use memory (`.agent/`), the project's `AGENTS.md`, Agent Skills (`~/.atrox/skills`, `~/.agents/skills`, `~/.claude/skills`; a project's own only once it is trusted), and the MCP servers of `~/.atrox/mcp.json` (a project's `.mcp.json` servers only after `atrox mcp trust` approves their exact definition). MCP tools are found with `tool_search` and run through `call_tool`, so the tool list never changes during a session.

Useful options: `--model`, `--base-url`, `--provider chat_completions|anthropic`, `--sandbox docker|host`, `--workspace DIR`, `--max-steps N`, and `--no-guardrails`. Exit codes of `-p`: `0` done, `1` failed, `2` usage or startup error, `3` stopped at a limit (resumable), `130` interrupted. Ctrl+C once stops the turn cleanly; twice quits. Either way the session can be resumed.

Settings live in `~/.atrox/config.toml` and `<project>/.atrox/config.toml`, can be overridden with `ATROX_<SECTION>__<KEY>` environment variables, and then by flags. A project file is not trusted by default: settings that could weaken safety or redirect traffic are ignored (and reported) until you run `atrox trust` in the project (remembered under `~/.atrox/trust`, and asked for again when the file changes) or pass `--trust-project` for a single run. ATROX never trusts a project on its own. The events of `--format jsonl` are documented in [docs/PROTOCOL.md](docs/PROTOCOL.md).

The interactive terminal UI is not there yet.

## Docs

- [Design](docs/DESIGN.md) · [Architecture](docs/ARCHITECTURE.md) · [Permissions](docs/PERMISSIONS.md) · [Contributing](CONTRIBUTING.md)

## License

MIT
