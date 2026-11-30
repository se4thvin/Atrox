# Changelog

All notable changes to ATROX are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor
versions may change configuration keys and the event protocol; such changes are
listed here.

## [Unreleased]

## [0.1.0] - 2026-11-30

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

**Multi-day operation**

- A model-server watchdog: outages are waited out with back-off and health checks
  (`GET /models`), at no session or token cost to a goal. An optional
  `[watchdog] restart_command` (never run by default, settable only from your own
  config) brings the server back, at most `max_restarts` times per outage and once
  per `restart_cooldown_s` for the whole ATROX home, with every run audited (#85).
- `atrox goal resume --all [--this-workspace] [--rescan DUR]` takes up every goal
  that can run and nobody runs, in every workspace that has goals (from any
  directory; `--this-workspace` keeps to the current one), one per workspace at a
  time, for a login service. `--all-workspaces`, needed before #117, is still
  accepted.
  Example services: a systemd user unit and a Windows Task Scheduler task with a
  restart loop (`docs/service/`) (#85).
- `atrox gc [--dry-run] [--json]` and an automatic clean-up by running supervisors
  keep traces, sessions, spilled output, goal logs, snapshots and quarantined
  versions within the new `[hygiene]` limits; goal event streams are rotated, and
  the audit log is archived, never deleted (#85).
- A soak harness (`evals/soak/soak.py`) that runs goals for hours against a fake
  model server while it injects faults (#85).
- The terminal UI waits for a model server that stops answering, at startup and
  mid-turn: a countdown in the status line, Ctrl+R to check now, Esc to stop, and
  the turn carries on by itself; capped by `[watchdog] tui_wait_s` (#97).
- `atrox -p` waits for the model server when `[watchdog] interactive_wait_s` is
  above 0 (default 0: it ends the turn with exit code 3 as before). A turn's outages
  share one back-off and one wait cap, and the turn keeps its remaining step, token
  and time budgets (#85, #101).
- The sandbox refuses to create a container whose bind mounts are too deep for
  Docker Desktop on Windows (more than 16 names below the drive: a workspace at most
  14 folders deep with guardrails on), with an error that names each mount, and
  `atrox doctor` reports a failing `sandbox mounts` check (#104).
- User guide pages [Running for days](docs/guide/running-for-days.md) and
  [Context management](docs/guide/context.md) (#32).

### Changed

- Context tiers retuned from the long-horizon evals (#86): masking starts at 50 % of
  the history budget (was 60 %) and needs to free max(5K scaled, 18 %) (was max(8K,
  25 %)); the most recent results it keeps are bounded by the recent-turns budget.
  Mask stubs keep an outline of a `read` and the key lines of a command, and the
  handoff after a compaction lists the files already inspected.
- `context.summary_max_tokens` is now optional: unset, the summary size comes from
  the model profile (3,000 for Qwen3.x) or from the window (#86).
- New `context.prompt_margin_fraction` (2 % of the window): every request (the
  turn's, the summary request and the handoff update) is checked against the window
  before it is sent, with a calibration that uses the largest recent
  reported/estimated ratio (#86).
- Inline programs (`python3 - <<'EOF'`, `python -c`, `node -e`, ...) are ordinary
  in-container commands; the process APIs, HTTP writes and mail/SSH/git-push
  libraries they name are classified like commands of their own (#86).
- The goal verifier receives `verify.sh` on standard input instead of a bind mount
  of a file in the ATROX home; any exit status of the script is a verdict (#98).
- A verifier that could not run (Docker, a mount, an unreadable workspace, a hung
  `docker run`) is an infrastructure error, not a failed verification; each one in a
  row doubles the wait, and after `[watchdog] max_verifier_errors` (5) the goal is
  blocked with the error (#98).

**Packaging and docs**

- Project scaffold, tooling and CI: ruff, mypy --strict, import-linter layer
  contracts, pytest on Linux and Windows (#33).
- A user guide (`docs/guide/`) with a configuration reference generated from the
  configuration models, a release workflow that builds the sdist and wheel and
  publishes through PyPI Trusted Publishing, and this changelog (#32).

### Fixed

- Flaky CI jobs traced to their root causes (#75, #87, #96, #106).
- `read_page_tokens` is validated against the tier-0 output cap (#80).
- A model request that never reached the server (connection refused, name not
  resolved) no longer charges a goal an estimated prompt (#85).
- Compaction summaries cut at the output limit are repaired instead of rejected
  (`context.summary_repaired`), and the summary and handoff requests can no longer
  exceed the window (#86, #82).
- Heredoc bodies and quoted regular expressions are no longer read as shell globs
  naming protected paths, which denied them in unattended runs (#86).
- A witnessed write (memory, index, action log, handoff, goal files) and its
  integrity record are now one unit relative to every check, across processes, so
  another session's check can no longer undo it as tampering (#95).
- On Docker Desktop for Windows, a deep ATROX home path no longer makes the goal
  verifier fail and start session after session (#98).
- `-p` stops at its wait cap even when the remaining time rounds to a sliver (#106).
- Goals' work sessions use `accept-edits` unless the user chose a mode, like `-p`,
  so a goal started by the login service can edit workspace files; a goal file's
  `permission_mode` can only make it stricter, `atrox goal status` shows the mode,
  and an unattended request that needs a person blocks the goal, naming the
  action (#112).
- Fewer re-reads after a compaction: the handoff keeps one merged entry per file
  read, with every range and the file's length (#109, #113).
- On Windows without long paths enabled, a deep ATROX home no longer makes every
  eval run fail on a 260-character integrity blob path. The blobs and long atomic
  writes use extended-length paths, temporary file names no longer repeat a long
  name, `atrox doctor` warns about a home too deep for the limit, and `atrox eval
  run` refuses such an evaluation home up front with the fix. This also covers
  `atrox goal new` under a home close to the limit (#121).
- A goal's background job no longer dies when the session that started it ends.
  The supervisor's job checks only attach to the running sandbox container and
  never recreate it. A goal's work session may keep a container whose only change
  is new protected paths (for example, the first handoff added
  `.agent/progress.md`) while the job the goal waits for runs, for at most
  `sandbox.stale_keep_max_s` (default 2 hours), with a `goal.sandbox_kept`
  warning, an audit record and a `sandbox` line in `atrox goal status`. Any other
  change recreates it, and the goal is told the job was lost. A job whose
  processes cannot be identified is no longer promised to survive (#116).
- `atrox goal resume --all`, the command the README and the login services run,
  takes up the goals of every workspace that has goals, not only the current
  directory's. It names the workspaces first and, run by hand at a terminal, asks
  before taking up goals of other workspaces (`--yes` skips the question; services
  and `--rescan` do not ask) (#117).
- `atrox goal start` no longer prints its earlier lines a second time when the
  goal ends; a session cut off by a crash shows the tokens it was charged (and
  "steps unknown") in `atrox goal status`; and the first session after
  `atrox goal new` no longer reports `.git/config` and other files as changed
  since a session that never ran (#119).
- After Esc, the next message no longer makes the model redo the cancelled
  request. A `[system note]` before the user's next message says that the previous
  turn was interrupted and its request is cancelled (also after `--resume`), notes
  from the terminal such as `/undo`'s go out before the message they preceded, and
  the "where you are" note no longer repeats the session's first request as `Goal:`
  next to every new message (#128).
- "hello" gets a direct answer: the default system prompt tells the model to
  answer greetings, thanks and questions it can answer without tools, and to treat
  the last handoff and the other harness notes as background, not requests. A
  session that made no tool call writes no handoff, so it no longer spends a
  model request at its end. "hello" went from 1–3 steps and 7–17 s to 1 step and
  about 3 s (#129).

### Known issues

- On Docker Desktop for Windows a workspace more than 14 folders below the drive (16
  with guardrails off) cannot be used with the Docker sandbox; ATROX refuses it
  with a hint to move it (#104).
- While a goal runs inside the TUI, a few durable writes per goal session (the
  handoff and token accounting) still flush on the event loop, so a very slow disk
  can pause the UI briefly (about 0.2 s per goal run when each flush takes 50 ms;
  #107/#108 moved the rest off the loop).
- Long-running operation has been tested with a 2-hour fault-injection soak run
  against a fake model server and with real-model goal runs of a few minutes; no
  multi-day run against a real model has been recorded yet.
- Tested on Windows 11 with Docker Desktop and on Linux in CI; the first-run
  sandbox image build and macOS have not been exercised end to end.

[Unreleased]: https://github.com/se4thvin/Atrox/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/se4thvin/Atrox/releases/tag/v0.1.0
