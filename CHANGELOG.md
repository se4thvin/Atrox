# Changelog

All notable changes to ATROX are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor
versions may change configuration keys and the event protocol; such changes are
listed here.

## [0.1.0] - Unreleased

The first release: the agent loop, the sandbox, context management, memory, the
safety layer, the extension ecosystem, the terminal UI, evals and goals.

### Added

**Core and protocol**

- Immutable, validated configuration from defaults, `~/.atrox/config.toml`, the
  project's `.atrox/config.toml`, `ATROX_<SECTION>__<KEY>` variables and flags, with
  per-key sources (`atrox config show --sources`) and a trust rule for project files
  (#34).
- A versioned JSONL event protocol, an event bus and a run tracer with token, cache
  and timing metrics (#35), documented in `docs/PROTOCOL.md`.

**Models**

- OpenAI Chat Completions client with model profiles (a tuned Qwen3.x profile and a
  generic one), tool-call repair for calls leaked into text or reasoning in Qwen XML,
  Hermes and JSON forms, retries and a scripted fake provider for tests (#36).
- Anthropic Messages client with prompt caching (#42).
- A bound on runaway reasoning in a single response: a token and time budget, then
  a retry with thinking off (#84).

**Agent loop and tools**

- The agent loop as an explicit state machine, tool dispatch, a loop guard against
  repeated calls and errors, step/token/time caps, and an append-only session store
  with resume and fork (#43).
- Core tools: `bash` (with `pipefail` and background jobs), `read` (paged, sized to
  the output cap), `edit`, `write`, `grep`, `glob`, `todo` (#41, #57, #80).
- A read-only `explore` subagent with a fresh context (#69).

**Sandbox**

- Docker and host execution backends behind one interface; a hardened sandbox image
  shipped in the package: non-root user, read-only root file system, no capabilities,
  process, memory and CPU limits, one container per workspace (#38).
- Opt-in GPU access and an allowlist egress proxy that logs every request and refuses
  private and cloud-metadata addresses (#38).
- Read-only mounts for host-executed files while guardrails are on, and a
  documented hardening verification (#64).

**Context**

- Tier 0: every tool result is cleaned, capped and its full output spilled to
  `.agent/logs/out/` (#40).
- Tier 1 batched masking and tier 2 handoff-summary compaction, a context budget and
  prompt-cache metrics (#47).

**Memory**

- The `.agent/` layout: one fact per note with provenance, a generated index, a
  handoff file (`progress.md`), an append-only action log, memory tools and
  `atrox memory show | garden` (#49).

**Extensions**

- MCP client (stdio and Streamable HTTP, OAuth), a connection state machine,
  Claude-compatible `mcpServers` config with importers for Claude, Codex, Cursor,
  Goose and LM Studio, and approval of project servers pinned by fingerprint (#45).
- Agent Skills and AGENTS.md (with CLAUDE.md and GEMINI.md fallbacks); project skills
  load only for trusted projects (#51).
- A tool catalogue with `tool_search` and `call_tool`, so deferred tools never change
  the request's tool list (#53, #54).
- Lifecycle hooks with the Claude Code / Codex contract, with approval of project
  hooks pinned to their definition and scripts (#61).
- A plugin loader for Agent Plugins 1.0, Claude Code and Codex layouts, and
  marketplaces; installs show every component and ask, and plugins are pinned by
  hash (#71).
- Read-only plugin agents, plugin slash commands in the TUI, and bounded git
  clones (#78).

**Safety**

- Shadow-git snapshots before every write step, `atrox undo | rewind`, and a
  hash-chained audit log with `atrox audit verify` (#44).
- A deterministic policy engine with deny/ask/allow rules, built-in always-ask rules
  for outward-facing and host-executed actions, permission modes, the approval flow,
  and the guardrails master switch (#50).
- Taint tracking for untrusted content, with stricter approvals in tainted sessions
  and a memory inbox (#62).
- Integrity checks for memory, instruction and host-executed files after every step,
  with a quarantine and `atrox integrity list | show | restore` (#70).

**Front ends**

- The `atrox` command, headless `-p` mode with text or JSONL output and documented
  exit codes, `atrox doctor`, `atrox trust` and the session and sandbox commands
  (#48).
- Sessions wired with memory, skills, MCP, snapshots and audit (#59).
- A Textual terminal UI over the event bus: streaming, steer/queue/interrupt,
  approval cards, resume and fork (#60), and slash commands wired to the session
  controls with an engine-owned queue (#68).

**Evals**

- An eval runner with `protocol` and `coding-small` suites, Wilson intervals, Fisher
  and sign tests, and `atrox eval run | report | compare`; CI replays two protocol
  tasks without a model or Docker (#55).
- A `long-horizon` suite that forces compaction, and stronger spill tasks (#66).
- A Terminal-Bench adapter through Harbor (`atrox eval tbench`, the optional
  `tbench` extra) with a deterministic weekly subset (#76).

**Goals**

- Goal files, a supervisor state machine, budgets and verified completion: a goal
  completes only when its approved `verify.sh` passes in a fresh container, with
  `--pin` hash checks for files the agent must not change (#72).
- Background jobs, `sleep` and `wait_for_job`, and waking (#77).
- Goals supervised inside the TUI: `/goal start | resume` with a live status panel,
  approval cards from the goal's sessions, `/goal watch` and `/goal extend`, one
  writer and one active goal per workspace (#88).

**Packaging and docs**

- Project scaffold, tooling and CI: ruff, mypy --strict, import-linter layer
  contracts, pytest on Linux and Windows (#33).
- A user guide (`docs/guide/`) with a configuration reference generated from the
  configuration models, a release workflow that builds the sdist and wheel and
  publishes through PyPI Trusted Publishing, and this changelog (#32).

### Fixed

- Flaky CI jobs traced to their root causes (#75, #87).
- `read_page_tokens` is validated against the tier-0 output cap (#80).

### Known issues

- Compaction summaries can be cut at the output cap and rejected; fixes from the
  long-horizon evals are in progress (#81).
- After masking or a compaction, the agent can re-read every file it had read
  before and run out of time (`ledger-migration` in the long-horizon suite) (#82).
- Inline programs in shell commands (`python3 - <<'EOF' ... EOF`) can be denied in
  unattended runs, because the heredoc body is read as a path argument (#86).
- Multi-day operation (model-server watchdog and restart, crash resume, log
  rotation) is in progress (#31).
- On Docker Desktop for Windows, a very long ATROX home path (around 190
  characters) makes the goal verifier's single-file bind mount fail with
  `Input/output error`. The default `~/.atrox` is not affected (#92).

[0.1.0]: https://github.com/se4thvin/Atrox/releases/tag/v0.1.0
