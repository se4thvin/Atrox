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

## Docs

- [Design](docs/DESIGN.md) · [Architecture](docs/ARCHITECTURE.md) · [Research](docs/research/) · [Contributing](CONTRIBUTING.md)

## License

MIT
