# ATROX Architecture

This is the binding technical contract for the codebase. `docs/DESIGN.md` says *what* ATROX does and why; this file says *how the code is organised*. CI enforces the parts marked **(enforced)**. Changing this file requires a PR that touches nothing else.

## 1. Package layout

Single Python package, `src/` layout, distribution name `atrox`, import name `atrox`, Python ≥ 3.11 (developed on 3.12).

```
src/atrox/
  core/          L0  pure types and primitives: messages, tool specs, ids, errors,
                     results, Clock protocol, StateMachine, immutable config models
  events/        L1  the JSONL event protocol (event dataclasses + codec)
  tracing/       L1b run tracer: writes events + metrics to JSONL (may import events)
  providers/     L2  model clients (chat_completions, anthropic), model profiles,
                     tool-call parsing/repair, token accounting
  sandbox/       L2  exec backends (docker, host) behind one ExecBackend protocol
  safety/        L3  policy engine, taint tracking, snapshots, audit log
  tools/         L3  built-in tools (bash, read, edit, write, grep, glob, todo)
  context/       L3  context budget, output pipeline (tier 0), masking (tier 1),
                     compaction (tier 2)
  memory/        L3  .agent/ file layout, memory tools, progress/log writers
  extensions/    L3  mcp client, tool catalogue + tool_search, skills, AGENTS.md,
                     hooks, plugins, config importers
  engine/        L4  agent loop state machine, tool dispatch, subagents
  goals/         L5  goal supervisor (long-horizon runs, sleep/wake, verification)
  app/           L6  composition root: builds a Session from config, wires layers
  evals/         L6b evaluation runner: task format, fresh-workspace runs through
                     `app`, results, summary and comparison (may import app)
  tui/           L7  terminal UI (Textual)
  cli/           L7  `atrox` entry point, headless `-p` mode, subcommands
```

## 2. Dependency rules (enforced)

1. **Layers only import downward.** A module in layer *N* may import from layers < *N*, never from ≥ *N* except its own package. Packages that share a layer label never import each other. `tracing` (L1b) sits one step above `events` (L1): it may import `events`, and `events` may not import it. Likewise `evals` (L6b) sits one step above `app` (L6): it builds its sessions through `app`, and `app` may not import it; the front ends (L7) may import `evals`. `import-linter` `layers` contract.
2. **Peers in L3 are independent.** `safety`, `tools`, `context`, `memory`, `extensions` never import each other. They talk through protocols in `core` and are composed by `engine`/`app`. `import-linter` `independence` contract.
3. **No import cycles** anywhere, including inside a package. `import-linter` `acyclic_siblings` contract + a module-graph cycle test (`tests/test_import_graph.py`) that also catches a package `__init__` ↔ child-module cycle.
4. **`core` imports nothing from `atrox`** and only the standard library + pydantic. Checked by `tests/test_import_graph.py`.
5. **Only `app` constructs concrete implementations of cross-layer dependencies.** Everything else receives them through constructor parameters typed as protocols. No service locators, no module-level singletons. (`evals` obtains its sessions from `app.build_session`; its replay mode passes the test fakes of `app.testing` as `Wiring`, as the tests do. `evals.tbench` likewise builds its own `ExecBackend`, `TaskContainerBackend` on a Terminal-Bench task's container, and an approval responder, and hands them to `app.build_session` through `Wiring` and `responder=`: the container belongs to Harbor, not to the configuration.)
6. **Third-party SDKs stay at the edge:** `httpx` only in `providers`; `mcp` only in `extensions/mcp`; `docker`/subprocess only in `sandbox`; `textual` only in `tui`; `harbor` (the optional `tbench` extra) only in `evals.tbench.agent`, which subclasses Harbor's agent; `evals.tbench.job` imports it lazily inside the functions that run Harbor. `import-linter` `forbidden` contracts for `httpx`, `mcp` (package level: `extensions`), `textual` and `harbor`.

## 3. State

- **No module-level mutable state.** Module globals are constants only (`Final`). (Reviewed; lint where possible.)
- **Config is immutable** (frozen pydantic models), loaded once in `app`, passed down.
- **Every multi-step lifecycle is an explicit state machine**, built on `core.statemachine.StateMachine`:
  - states are an `enum.Enum`;
  - legal transitions are a literal table (`dict[State, frozenset[State]]`) next to the enum;
  - `transition(to)` raises `IllegalTransition` for anything not in the table and emits a `StateChanged` event;
  - no boolean flags that stand in for a state (`self._running`, `self._compacting` … are not allowed);
  - every machine has a test that walks every legal transition and asserts every illegal one raises.
  Required machines: agent loop (engine), compaction (context), tool call lifecycle (engine), MCP server connection (extensions), goal (goals), sandbox container (sandbox).

  **Machines that emit no `StateChanged` events.** Some machines do not publish their transitions, on purpose. Their transition table and transition test are required all the same. A machine may stay silent when it has no event bus (the integrity manifest's `session_lease`), when it is local to a consumer of events rather than a publisher (the TUI's `tui` machine and its approval and trust cards, the text renderer's `text_stream` and `text_outage`), or when its events would land in an event log that is persisted and read back (the goal supervisor's `goal_control` machine: `state.changed` events on the goal's stream would change `<home>/goals/.../events.jsonl`, which `atrox goal watch`, the TUI and the tests read), or when every move it makes is announced by an event of its own already (the context manager's `compaction_gate`, whose move to `stopped` is the `context.compaction_stopped` error, and a turn's `turn_compaction` retries, each failure being a `compaction.failed` event with the count in a row; `state.changed` events for them would add lines to the session's trace and to the evals' recorded event streams). Adding events to such a machine is a protocol change: update `docs/PROTOCOL.md` and the readers of that log first. The decision for each machine is recorded in the state-machine audit (#91).
- **Persistent state lives on disk** in documented formats (session JSONL, `.agent/` files, goal files), written atomically (write temp → fsync → rename) so a crash never leaves a half-written file.
- **Durable writes never block the event loop.** `fsync` can take a second on a slow disk. Async code calls blocking durable I/O through `core.run_blocking`: the caller still awaits the write before it acts on it (persist before act), the loop keeps serving the UI meanwhile, and a cancellation waits for the write to finish. What each store guarantees:

  | Store | Write | On disk (`fsync`) when the call returns | A power cut can lose |
  | --- | --- | --- | --- |
  | Atomic files (`core.atomic_write_bytes`) | temp → fsync → rename (+ directory fsync on POSIX) | yes | nothing; `sync=False` (only for the files below) keeps atomicity, not durability |
  | Session log (`engine.sessions`) | line appends, flushed to the OS | at turn end and on close (`SessionLog.commit` / `aclose`, in a worker thread); taint records at once | the current turn |
  | Trace (`tracing`) | batched appends | per `FsyncPolicy` (default: turn end, fatal error, close), in a worker thread | the current turn |
  | Goal state file (`goals.keeper`) | atomic | every `move` / `persist` (awaited) | nothing |
  | Goal events (`events.jsonl`) | line appends, flushed to the OS | once per transition and when the keeper's owner is done (group commit) | events since the last transition (a view; the state file is the record) |
  | `goal.md` mirror, goal definitions, verifier logs, `workspace.json` | atomic (witnessed in the workspace) | yes | nothing |
  | `run.owner`, active-goal mark | atomic, `sync=False` | no | only a note that means nothing once the lock is gone |
  | Integrity manifest + blobs, intents (`safety.integrity`) | atomic; intent saved before the write, record after | yes, both saves | nothing |
  | Integrity high-water mark (`generation`) | atomic, `sync=False` | no | a value `manifest.json` (flushed next) also carries |
  | Action log (`memory.actionlog`, witnessed) | appends, written once per step after the step's calls ran, in a worker thread | through the manifest's saves | the current step's lines |
  | Memory notes, `progress.md` (witnessed) | atomic / in place | yes | nothing |
  | Audit log (`safety.audit`) | line fsync, then head file atomic | yes (from async code in a worker thread) | nothing |
  | Goal job registry (`goals.jobs`) | atomic, from a worker thread | yes | nothing |

## 4. Concurrency

- `asyncio` throughout. No threads except where a library forces it (wrap with `asyncio.to_thread`) and for blocking durable file I/O (`core.run_blocking`, section 3).
- Cancellation is the interruption mechanism: Esc in the TUI cancels the current task; every await point must be cancellation-safe (clean up in `finally`).
- Timeouts on every external call (model, sandbox exec, MCP, hooks), from config, never infinite.
- One `Clock` protocol (in `core`) for time and sleep, so goal/retry logic is testable with a fake clock.

## 5. Event protocol

- The engine never prints. It emits typed events (`events/`), and front ends render them. Headless mode writes them as JSONL to stdout; the TUI subscribes in-process.
- Every event has `type`, `session_id`, `seq` (monotonic), `ts`. Schemas are versioned (`protocol_version`) and documented in `docs/PROTOCOL.md`.
- The tracer is just another subscriber.

## 6. Local-LLM rules (must hold for every change)

These come from research reports 02 and 06 and protect the llama.cpp prompt cache on hybrid models, where any change to earlier tokens forces a full re-read.

1. **History is append-only** between compactions. Never edit, reorder or re-serialise earlier messages.
2. **The prompt prefix is frozen per session:** system prompt, tool definitions (fixed order), AGENTS.md and memory index. No timestamps or changing values in it. The request's tool list never changes during a session: deferred tools are found with `tool_search` (definitions come back as a tool result) and invoked through the always-loaded `call_tool` router, because chat templates render tool definitions at the start of the prompt.
3. **Deterministic serialisation:** stable key order, no floats with varying precision, same whitespace every time.
4. **Every tool result passes through the tier-0 output pipeline** before it reaches history (cap + spill to file).
5. **Never depend on hosted-only features** (server-side tool search, prompt-caching headers, Responses API) for core behaviour; they may be optional optimisations.
6. **Tool calls are parsed defensively:** native `tool_calls`, plus calls leaked into `content`/`reasoning_content` in Qwen XML, Hermes and JSON forms. A parse failure is fed back to the model, never raised to the user.

## 7. Errors

- Library code raises typed exceptions from `core.errors` (all subclass `AtroxError`). No bare `except:`; `except Exception` only at process/task boundaries, and it must log and emit an `Error` event.
- Expected failures that the model should see (tool errors, policy denials, parse failures) are **values** (`ToolResult(is_error=True, …)`), not exceptions.

## 8. Testing

- `pytest` + `pytest-asyncio`. Unit tests never touch the network, Docker or a real model: use `providers.fake.ScriptedProvider`, `sandbox.fake.FakeBackend` and the fake `Clock`.
- Integration tests are marked `@pytest.mark.docker` / `@pytest.mark.llm` and skipped unless enabled.
- Evals live in `evals/tasks/<suite>/<task-id>/` (`task.md`, `verify.sh`, optional `fixture/`, `verify/`, `meta.toml`, `replay.json`; see `evals/README.md`) and run through `atrox eval run|report|compare`, implemented in `atrox.evals`. A run the infrastructure kept from being judged is an `infra_error`, never a failed attempt. Their fixtures are data and are excluded from `ruff`. CI replays two protocol tasks with `ScriptedProvider` + `FakeBackend` (`atrox eval run --replay`) on every PR, so the runner itself stays tested without a model or Docker.
- New behaviour comes with tests; bug fixes come with a regression test.

## 9. Tooling (enforced in CI)

`uv` for environments · `ruff check` + `ruff format --check` · `mypy --strict src` · `lint-imports` · `pytest` · coverage report (target ≥ 85% for `core`, `engine`, `context`, `safety`).
