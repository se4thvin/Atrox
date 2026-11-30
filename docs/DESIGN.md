# ATROX — Design v0.2

Status: accepted · 2026-11-28 · decisions in §13
This design is based on a 2025–2026 review of agent harnesses, context-management and memory research, the MCP/Agent Skills/plugin standards, agent-security literature and local-model benchmarks. Bracketed numbers such as (02) refer to the project's research notes by topic: 01 architecture, 02 context, 03 memory, 04 extensibility, 05 safety, 06 local models & evals.

---

## 1. Goals

- **Local-first.** Make a 24 GB-GPU local model (today: Qwen3.8 27B abliterated, Q4, ~49K+ context) genuinely useful for long, multi-step tasks. Hosted models (Anthropic, OpenAI, OpenRouter) work too, as a first-class option, not an afterthought.
- **Context that never runs out.** Long runs survive through output capping, masking and compaction instead of dying at the context limit (the failure we hit in LM Studio).
- **Memory that stays correct.** Plain-markdown memory, with structure enforced by the harness rather than trusted to the model.
- **Standards, not a walled garden.** MCP, Agent Skills, AGENTS.md, Claude/Codex-style hooks and plugins — existing ecosystem packages should just work.
- **Safe with a model that never refuses.** All safety lives in deterministic harness code and the sandbox, not in the model.
- **Measured.** An eval suite from day one; every claim about "better" is backed by pass rates.

Non-goals for v1: IDE plugins, a web UI, multi-user/server deployment, hardware control (designed for, not built).

## 2. What the research changed

| Finding | Consequence |
|---|---|
| Qwen3.8 27B is a hybrid model: its running state can't be rewound, so **any edit to earlier messages forces a full re-read** (~35–45 s at 40K tokens on a 3090). (02, 06) | History is append-only. Compaction is rare and done in big batches. No per-turn masking or rewriting. |
| Our LM Studio run died from **unbounded tool output** (pip/apt logs), not from lack of summarisation. (02, 06) | Cap every tool result when it arrives and spill the full output to a file. This is the single biggest fix. |
| Masking old tool output matches LLM summaries at ~half the cost; summarising often in small pieces is worst. (02) | Two-step compaction: batch-mask old tool results first, summarise only near the limit. |
| Minimal harnesses with ~6 tools score close to heavy ones; small models handle fewer tools better. (01) | Small core toolset; everything else behind tool search. |
| Most "model can't call tools" bugs are template/parser problems; at 2% failure per call only 67% of 20-call runs are clean. (01, 06) | Per-model profiles plus a repair layer that never ends a turn on a parse error. |
| Markdown memory is what every major harness uses, but model-written memory degrades and can be poisoned. (03) | Markdown files, but the harness enforces schema, size caps and provenance; untrusted-session memories go to an approval inbox. |
| Detection-style injection defences are broken >90% of the time by adaptive attacks; LLM self-assessment is no protection once hijacked. (05) | Deterministic policy engine + taint tracking + network egress control. A classifier may only ever add denials. |
| MCP moved to a stateless `2026-07-28` spec; Python SDK 2.x renamed FastMCP; Codex already reads Claude Code plugin manifests. (04) | Use official SDKs at current majors; one plugin loader that reads Agent Plugins 1.0, Claude and Codex layouts. |

## 3. Architecture

```
┌──────────── front ends ────────────┐
│  TUI   ·   one-shot `-p` CLI   ·   (later: ACP for editors, web)
└───────────────┬────────────────────┘
                │ JSONL event stream (stdin/stdout or socket)
┌───────────────▼────────────────────┐
│              ENGINE                │
│  agent loop · context manager      │
│  memory manager · policy engine    │
│  tool registry · hooks · plugins   │
│  session store · tracer            │
└──┬──────────────┬───────────────┬──┘
   │ providers    │ tools         │ extensions
   ▼              ▼               ▼
 Chat Completions  sandbox exec   MCP servers (stdio / HTTP)
 Anthropic Messages (docker)      skills · hooks · plugins
```

- **Language: Python** (01). The benchmarks, reference harnesses and any later analysis/fine-tuning are Python; speed is irrelevant at 35 tok/s. The engine is headless and speaks a documented JSONL event protocol, so a TypeScript or web front end can be added later without touching it.
- **Engine is a library + CLI.** Headless mode (`-p`, JSONL out) is how evals, CI and other programs drive it.
- **Providers** sit behind a neutral internal message format: OpenAI Chat Completions (primary, for LM Studio / llama-server / vLLM / OpenRouter) and Anthropic Messages.
- **Model profiles** (01, 06): per model — tool-call format and parser, sampling defaults, thinking mode/effort, context size, output reserve, whether to strip reasoning on compaction. Ship a tuned profile for Qwen3.x; generic fallback for others.
- **Sessions** are stored as append-only JSONL on disk: resume, fork, and replay for debugging.

## 4. Agent loop (01, 06)

- One loop: send history → stream response → run tool calls → append results → repeat. **Done = the model replies without a tool call.**
- **Append-only history** between compactions (cache rule, §6).
- **Tool-call repair:** parse calls that leak into `content`/`reasoning_content`, repair JSON, otherwise reply with the schema and a correct example. After 2 failures on the same call, retry with constrained (grammar) output where the server supports it. Never end a turn on a parse error.
- **Loop guard:** 3 identical calls or identical errors → inject "try a different approach"; 5 → stop and report. Detect repeated text while streaming. Separate caps on steps, tokens and wall-clock time.
- **Verify nudge:** if the model stops after editing without running a check, remind it once.
- **Steering:** Enter = inject a message mid-run, Tab = queue for after, Esc = interrupt.
- **Subagents (v1.1):** one read-only `explore` subagent with a fresh context returning ≤1K tokens; no nesting. Main way to protect a small context. It shares the model client and the sandbox, runs one at a time on a single-slot server (the parent waits), and its tool calls pass the parent's gate with read-only tools only (`atrox.engine.explore`). Cache cost: its requests evict the parent's prompt from a single llama.cpp slot, so the parent's next request may re-read its context (~0.9 s per 1K tokens on a 27B model; LM Studio's prompt cache restored it in 4 of 6 trials). Worth it for questions that need three or more reads or searches, not for one file or one grep.
- **Thinking:** keep reasoning in history within a task (Qwen default), strip it at compaction; default effort low/medium for the loop.

## 5. Tools

Core set, always loaded, fixed order (keeps the prompt prefix stable). Target: system prompt + tool definitions ≤ ~5K tokens.

| Tool | Notes |
|---|---|
| `bash` | Runs in the sandbox via `docker exec`; timeout; output goes through the Tier 0 pipeline (§6). |
| `read` | Line-numbered, paged (`offset`/`limit`). |
| `edit` | Exact `old_text` → `new_text` replacement; after 2 failed matches, suggest `write`. (01: text diffs are malformed 16–30% of the time at this model size.) |
| `write` | Whole file. |
| `grep` / `glob` | ripgrep-backed, capped results. |
| `todo` | Structured task list (stored in `.agent/tasks/current.json`). |
| `memory_search` / `memory_read` / `memory_write` | §7. |
| `tool_search` | Finds deferred MCP/plugin tools and returns their full definitions as a tool result; its description carries the one-line catalogue (04). |
| `call_tool` | Runs a deferred tool by name. Approval and policy see the real tool, not `call_tool`. |

Web search/fetch come in as MCP servers, not built-ins.

**Deferred tools never enter the request's tool list.** Chat templates render the tool definitions at the start of the prompt (Qwen3.x: inside the system turn, *before* the system prompt), so one more definition shifts every later token and the server re-reads the whole context; hosted APIs drop their cached prefix the same way. The prefix therefore holds a fixed set: the core tools, `tool_search`, `call_tool`, and the extension tools chosen at session start (`alwaysLoad` servers, `[tool_search] always_load` patterns, servers with at most `small_source_max_tools` tools). Everything else is one line in a capped catalogue (≤ ~1K tokens; beyond that a server is shortened to names, then to a count). Tool lists that change mid-session never touch the prefix: new tools become searchable, removed tools answer with an error, and a tool whose definition hash changes is disabled until the change is approved.

## 6. Context management (02, 06)

Budget for a 49K window (scaled by profile): frozen prefix (system + tools + AGENTS.md + memory index) ≤ 5K · output reserve 6K · slack 3K · **history ~33K**.

**Tier 0 — every tool result, before it is appended (free: nothing cached changes)**
- Strip ANSI codes and progress-bar redraws; collapse repeated lines.
- Save the full raw output to `.agent/logs/out/<id>.log`.
- Cap at ~2K tokens (head ~600 / tail ~1,200) with a footer: path + how to page it. On non-zero exit, pull error lines from the cut middle.
- System prompt tells the agent to install quietly (`pip -q`, `apt-get -qq`).

**Tier 1 — at 50% of history, only if it frees ≥ 5K (scaled) and ≥ 18% of the history budget, at most once per 10 model requests**
- In one batch, replace tool results older than the last 6 (and beyond the last ~6K tokens of results, the newest 2 always kept) with a one-line stub that keeps what was learnt: `[output of bash pytest -q: 312 lines, exit 1; key lines: FAILED tests/test_a.py::test_x | 1 failed, 40 passed → .agent/logs/out/123.log]`, `[output of read src/app.py: 212 lines; lines 1-212 of 212; outline: class App l.14, def main l.190 → …]`. Calls, reasoning and recent errors stay.

**Tier 2 — at 80%, or on a context-exceeded error**
- Ask for a handoff summary (≤ ~3K tokens at 49K: from the model profile, else window/16 capped at half the output reserve) by *appending* the request so the cached prefix is reused; if a summary already exists, update it instead of rewriting.
- Template: Goal · Done · Current state · Decisions · Errors & dead ends · Next steps · Key references · File findings (one line per file read: what it is for and what in it matters for the goal, so the files need not be read again). The first three are required; a reply cut off in the later ones is repaired (sections taken over from the previous summary or marked as not written), not rejected.
- Rebuild context as: frozen prefix + original task + later user messages (≤ 4K) + summary + **harness-generated facts** (files touched, files already inspected — one entry per file, every range read merged, `lines 1-141 of 141 (whole file)`, with the outline; paths workspace-relative, spill logs left out — todo state, installed packages — summarisers are bad at these, 02) + the most recent turns, word for word, up to the rebuild target (`compact_rebuild_target`, 42% of the history ≈ 15K at 49K; at least ~6K, never over `compact_target`). Target ~15–18K after: leaving 7–10K made the model read its whole working set again after every compaction (#109).
- Before compacting, the harness forces a `progress.md` update (§7).
- Stop after 2 failed compactions in a row. Never let the server truncate silently: every request (loop, summary, handoff) is checked before it is sent: its estimate scaled by the largest reported/estimated ratio of the last 8 requests, plus a 2% margin, plus its own output limit, must fit the window.

**Cache rules:** no timestamps or changing data in the prefix; deterministic JSON serialisation; tool list fixed per session (deferred tools are appended, never inserted). The tracer logs cached vs processed tokens every turn so cache breaks show up immediately.

## 7. Memory (03)

All plain files in the project's workspace:

```
AGENTS.md                    user-owned instructions (agent may only propose diffs)
.agent/
  MEMORY.md                  index, generated by the harness, ≤ 40 lines, always loaded
  notes/<id>.md              one fact per file; frontmatter: type, tags, source, created,
                             updated, verified, supersedes. Changed by replacing, never appending
  tasks/current.json         todo/task state; schema-checked; "done" requires evidence
  progress.md                handoff: Done / Next / Blockers / Gotchas, last 10 sessions
  log/YYYY-MM-DD.md          append-only action log, written only by the harness; grep only
  inbox/                     notes written in tainted sessions, waiting for user approval
skills/ (and _drafts/)       SKILL.md skills; agent-written ones wait in _drafts/
```

- **Always loaded (~4K):** system prompt, AGENTS.md, MEMORY.md index, skills list. Each turn adds a ~300-token "where am I" block: goal, next step, last 3 actions.
- **On demand:** `memory_search` (ripgrep) and `memory_read`. No embeddings until an eval shows grep isn't enough.
- **Kept correct by code:** size caps, superseded-not-deleted, `.agent/` tracked in git, and a `garden` command that proposes clean-ups as a diff for the user to approve. The model never rewrites memory in bulk.
- This is the "record actions in md docs" idea, with the guard rails the research says it needs.

## 8. Extensibility (04)

v1, native:
1. **MCP client** via the official Python SDK (2.x): spec `2026-07-28` with fallback to `2025-11-25`; stdio and Streamable HTTP; tools (structured output, annotations as hints), resources, prompts → slash commands, user-input requests, OAuth. Skip sampling and roots.
2. **Tool search** on our side (§5) so dozens of MCP tools don't flood a 49K context; honour `alwaysLoad`.
3. **Claude-compatible config:** `mcpServers` JSON, `mcp__server__tool` names, `${VAR:-default}` expansion; importers for Claude, Codex, Cursor, Goose and LM Studio configs.
4. **Agent Skills** per spec from `.agents/skills`, `.claude/skills`, home equivalents and plugins.
5. **AGENTS.md** (nearest wins), falling back to CLAUDE.md / GEMINI.md. Instructions are content, not configuration: they are loaded for untrusted projects too, inside a block marked as project-provided, and can change no setting or permission. Project *skills* wait for trust.
6. **Hooks** using the Claude/Codex contract as-is (event names, stdin JSON, exit 2 = block, `hookSpecificOutput`); project/plugin hooks require trust first.
7. **Plugins:** one loader for Agent Plugins 1.0, `.claude-plugin/` and `.codex-plugin/` layouts; marketplaces from `.claude-plugin/marketplace.json` and `.agents/plugins/marketplace.json`; `${CLAUDE_PLUGIN_ROOT}` etc. set so existing plugins work.

Later: ACP (editors), OpenAI Responses API, MCP Tasks/Apps extensions, registry search, exposing the harness itself as an MCP server, A2A.

## 9. Safety (05)

Principle: **assume the model can be hijacked.** Only harness code, the container and the network can grant an action; any model/classifier check can only add a denial.

- **Policy engine:** deterministic deny → ask → allow rules in every mode; no mode removes the sandbox. Shell inside the container is allowed by default (the container is the boundary). Always asks, showing the exact payload: outward-facing actions (push, PRs, email, POST to new hosts), writes to files the *host* later runs (git hooks/config, `.vscode`, CI workflows, `.envrc`, MCP config), new network domains, secret use, plugin installs.
- **Taint tracking:** web pages, third-party MCP output and untrusted repos mark the session tainted; tainted sessions need a human (never a classifier) for the actions above, and their memory writes go to `inbox/`.
- **Sandbox hardening:** non-root user, read-only root filesystem + writable `/workspace` and tmp, all capabilities dropped, no Docker socket, optional gVisor, GPU opt-in per session (NVIDIA container toolkit ≥ 1.17.8).
- **Network:** open internet by default (decision §13). An optional egress-proxy profile ships with the sandbox: allowlist mode, blocks LAN and cloud-metadata addresses, logs every request. Users opt in per project or session.
- **Guardrails master switch:** `atrox --no-guardrails` / `guardrails = "off"` in config, for abliterated or fully trusted setups. It disables approval prompts, taint gating and the inbox for memory writes, and makes the policy engine allow everything. It does **not** disable snapshots/undo, the audit log, loop guards or resource caps — those block nothing and are how users recover from a bad run. The agent still runs in the sandbox unless the user separately selects `--sandbox host`. The TUI shows a persistent "GUARDRAILS OFF" badge while it is active.
- **Secrets:** never inside the container; harness-side tools inject credentials.
- **Plugins:** each in its own container with declared capabilities; pinned by hash, no auto-update.
- **MCP servers (v1):** stdio servers run on the host with the user's rights, as in other harnesses, with a reduced environment (the SDK's allowlist plus the configured `env`). Servers in the user's own `~/.atrox/mcp.json` are the user's choice. A server defined by a project file (`.mcp.json`, `.atrox/mcp.json`) starts only after the user has approved *that exact definition*: the approval is pinned to a fingerprint of command, args, env (names and values), cwd, URL, headers and OAuth settings, kept in `~/.atrox/mcp/trust.json` outside the project, so any change (a `git pull`, an agent's edit) needs approval again. Each tool's definition (name, title, description, input and output schema, annotations) is hashed and any change disables the tool until the user approves the diff. Server annotations such as `readOnlyHint` are hints and never trusted by default. Running each MCP server in its own container is a later option.
- **Undo:** shadow-git snapshot of `/workspace` before every write step *including shell commands*; `/undo` and `/rewind`.
- **Limits:** step/token/time caps; stop after 3 denials in a row or 20 total.
- **Audit log:** append-only, hash-chained, on the host outside `/workspace`, recording which rule or person approved each action.
- **Hardware (future, designed now):** hardwired e-stop and controller-side limits; a deterministic gateway that only accepts a fixed skill set with a watchdog; simulation before real runs; explicit arming step; never from a tainted session.

## 10. Local model setup (06)

- **Users:** LM Studio works out of the box (OpenAI-compatible API).
- **Development and evals:** upstream `llama-server`, pinned version — it reports cache hits and timings per request and gets fixes first.
  `--jinja -fa on -ctk q8_0 -ctv q8_0 --parallel 1 --cache-reuse 0`, no vision projector.
- **Context:** the hybrid architecture makes the KV cache small (~1.7 GB at 49K), so 64–96K likely fits — to be measured.
- **Speed:** MTP speculative decoding measured 41.5 → 66 tok/s on a 3090 with this quant; verify the abliterated GGUF kept the MTP tensors and check quality on the eval suite before enabling.
- **Routing:** the same model with thinking off does summaries/classification (no second model fits in VRAM). Hosted models are opt-in escalation after repeated parse failures, loops, failed test cycles or overflow, and receive a compacted summary, not the raw transcript.

## 11. Evaluation (06)

- **Tracer from day one:** every run → JSONL with tokens, cached tokens, server timings, parse failures, loop events, compactions, escalations.
- **Custom suite, 25–40 tasks**, each with a deterministic `verify.sh`: ~10 tool-protocol checks, ~15 small coding tasks, ~5 long tasks that force compaction, ~3 permission/safety tasks.
- 3 runs per task; report pass rate with confidence intervals.
- Compare: abliterated Q4 vs stock Q4 (once, to measure abliteration cost) vs one hosted reference.
- CI: protocol checks + parser unit tests on every PR; full suite nightly on the 3090.
- Weeks 2–3: Terminal-Bench 2.x adapter (Harbor), weekly 20-task subset. Every real-world failure becomes a new task.

## 12. Milestones

| # | Deliverable | Done when |
|---|---|---|
| M0 | Repo skeleton, provider layer (Chat Completions), model profile for Qwen, tracer, 10 protocol eval tasks | Protocol checks run headless against LM Studio |
| M1 | Agent loop, core tools, sandbox exec, Tier 0 output pipeline, tool-call repair, loop guard, `-p` mode | Reproduces the LM Studio sandbox task without context overflow |
| M2 | Tier 1/2 compaction, cache metrics, memory layout + tools, progress.md handoff | Long tasks pass through ≥ 2 compactions; cache hit rate logged |
| M3 | MCP client, tool search, AGENTS.md, skills, hooks, config importers | Existing MCP servers and skills work unchanged |
| M4 | Policy engine, taint tracking, sandbox hardening, egress proxy, snapshots/undo, audit log | Safety eval tasks pass |
| M5 | TUI (streaming, steer/queue/interrupt, resume/fork), Anthropic provider | Daily-drivable |
| M6 | Plugin loader + marketplaces, explore subagent, Terminal-Bench adapter | Installs a Claude Code plugin; first Terminal-Bench numbers |
| M7 | Goals: `/goal` supervisor for long-horizon work, sleep/wake, job watching, verified completion; multi-day reliability (model-server health checks and restart, crash resume, log rotation, backoff) | A goal survives a model-server restart and a process kill, sleeps through a long job, and completes only when its verifier passes |

## 12a. Goals (M7)

A goal is a long-horizon objective that outlives any single session.

- **Definition:** `atrox goal new` or `/goal` in the TUI creates `.agent/goals/<id>/goal.md` with the objective, success criteria and an optional `verify.sh` (a deterministic check; required for autonomous completion), plus budgets (wall-clock, tokens, max sessions).
- **Supervisor:** a goal state machine (`DRAFT → ACTIVE → WORKING ⇄ SLEEPING / WAITING_ON_JOB → VERIFYING → COMPLETED`, plus `BLOCKED`, `FAILED`, `CANCELLED`) runs work sessions. Each session starts from a fresh context rebuilt from the goal file, `progress.md`, the task state and memory — never from a giant transcript.
- **Idle time:** the agent can end a session with `sleep(until | duration, reason)` or `wait_for_job(job_id)`. Long commands run as background jobs in the sandbox; the supervisor wakes the agent when they finish or on the timer, so no tokens are spent while waiting.
- **Verified completion:** the agent may *claim* completion; the supervisor runs `verify.sh` and only marks the goal completed if it passes. Otherwise the failure output goes into the next session.
- **Durability:** goal state is persisted atomically after every transition; `atrox goal resume` (or `atrox goal resume --all` run at login by a systemd unit or a scheduled task) continues after crashes and reboots. A watchdog checks model-server health and waits with backoff, or runs the user's own restart command if one is configured (never by default). `atrox gc` and the supervisors' automatic clean-up keep traces, logs and snapshots within limits. See `docs/RELIABILITY.md`.
- **Oversight:** budgets, a per-goal audit trail, `atrox goal status` / `watch`, and pause/cancel at any time. Guardrail settings apply as for interactive sessions.

## 13. Decisions (resolved 2026-11-28)

1. **Name:** ATROX — package `atrox`, CLI `atrox`, config dir `~/.atrox`, plugin namespace `dev.atrox`.
2. **Language:** Python.
3. **Network default:** open internet; allowlist proxy is an opt-in profile.
4. **Guardrails:** a master switch turns guardrails off for abliterated models (§9); recovery features stay on.
5. **Sandbox:** harden the existing sandbox and ship it in the repo (`sandbox/`), so the open-source release is self-contained.
6. **Licence:** MIT (already in the repo).
7. **Repo:** https://github.com/se4thvin/Atrox — feature branches, PRs into `main`, squash merge after review and green CI.
8. **Goal feature:** added as M7 (§12a).
