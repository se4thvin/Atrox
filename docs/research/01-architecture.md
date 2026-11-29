# 01 — Core Harness Architecture and the Agent Loop

Researcher scope: agent loop, tool design, edit formats, subagents/todos/background tasks, error recovery, small-model specifics, UX. Date of research: 2026-11-28.

**Legend:** **[M]** = measured evidence (benchmark, controlled study, logged data). **[O]** = opinion / design rationale / vendor claim. **[U]** = could not verify against a primary source.

Target: Qwen3.8 27B dense, Q4 GGUF, RTX 3090, ~49K context, ~35 tok/s, LM Studio (llama.cpp) OpenAI-compatible API; tools run via `docker exec` in an existing sandbox. Note: I found no public model card or benchmarks for a "Qwen3.8 27B" **[U]**. The closest documented model is Qwen3.6-27B, which I use as a proxy below.

---

## 1. Agent loop design

### 1.1 The industry has converged on one plain ReAct-style tool loop
- **Codex CLI** (OpenAI, Jan 2026): send prompt + tools → the model returns either tool calls or an assistant message → run the tools, append their outputs, repeat. A *turn* ends when the model emits an assistant message without tool calls, and control goes back to the user. The full history is resent on every request (stateless, no `previous_response_id`), so each request is an exact prefix extension of the previous one and the prompt cache stays warm. Things that cause a cache miss: changing tools mid-conversation, switching models, changing the sandbox/approval mode or cwd. Codex appends new developer messages rather than editing earlier ones. https://openai.com/index/unrolling-the-codex-agent-loop **[O, primary design doc]**
- **mini-swe-agent** (Princeton/Stanford SWE-agent team): about 100 lines for the agent class. It is bash-only, keeps a strictly linear history (the trajectory is the prompt), and runs each action as an independent `subprocess.run`, which can be swapped for `docker exec`. It claims >74% on SWE-bench Verified. It is the reference scaffold for the official SWE-bench "bash-only" leaderboard. https://github.com/SWE-agent/mini-swe-agent , https://www.swebench.com/bash-only.html **[M for leaderboard scores, O for design claims]**
- **Terminus 2** (Terminal-Bench's neutral reference agent): its only tool is a tmux pane driven by keystrokes. It uses no structured-output enforcement, and invalid JSON is retried with a warning. Terminus 2 runs are at the top of the archived TB2 leaderboard (e.g. GPT 5.5 + Terminus 2 at 73.2%, June 2026). https://harborframework.com/docs/terminus-2 , https://www.vals.ai/benchmarks/terminal-bench-2 **[M]**
- **pi** (Mario Zechner, TypeScript): four tools (read/write/edit/bash). The system prompt plus tool definitions come to under 1,000 tokens. It has no plan mode, no todo tool and no subagents, and it was run on Terminal-Bench 2.0 as evidence that minimal designs stay competitive. https://mariozechner.at/posts/2025-11-30-pi-coding-agent/ **[O + M (TB2 run, numbers shown only as images)]**

**Takeaway [M+O]:** minimal single-loop scaffolds (mini-swe-agent, Terminus 2, pi) score close to heavyweight harnesses on SWE-bench and Terminal-Bench with frontier models. Planner/executor splits are not needed for good results. Aider's "architect" mode (a reasoning model plans, an editor model writes the edits) is the main exception where a two-model split measurably helped. On the Aider leaderboard, QwQ-32B + Qwen2.5-Coder in architect mode reached 26.2% vs 20.9% for QwQ-32B alone. https://aider.chat/docs/leaderboards/ **[M]**

### 1.2 Termination ("done") detection
- Codex / Claude Code: the turn is done when the model returns an assistant message with no tool calls **[O]**.
- Terminus 2 / SWE-agent-style: an explicit `mark_task_complete` / `submit` tool. In a third-party Qwen3.6-27B TB2 reproduction, failed runs often called `mark_task_complete` even though the verifier failed, and Qwen runs often stopped around 25–27 steps, well under the 100-step cap. https://huggingface.co/zhiyuanhusf/tb2-eval-progress **[M, small n, k=1]**
- Small-model failure: a tool call emitted in the wrong channel (in `content` instead of `tool_calls`) looks like a final answer, so the loop ends early. https://dev.to/eryk_kubiak_c9663554a1ff4/local-coding-agent-weak-model-no-bad-plumbing-1l3j **[O, practitioner]**
- Anthropic's long-running harness work found that agents "declare victory too early". The fix was an explicit JSON feature list (models overwrite JSON less often than Markdown), one feature per session, mandatory end-to-end self-tests, and git commits plus a progress file between sessions. https://www.anthropic.com/engineering/effective-harnesses-for-long-running-agents **[O, qualitative observations]**

### 1.3 Max steps
Common practice is a hard step cap plus a token/cost cap. SWE-bench and TB runs typically use 100–250 steps. OpenHands and mini-swe-agent expose these as config **[O]**. For a 35 tok/s local model, a wall-clock budget matters as much as a step budget.

### 1.4 Interruption and steering
- **Codex CLI (2026):** pressing Enter while the agent works *steers*: the message is injected into the running turn and the model sees it at the next model call. Tab *queues* the message for the next turn. Steer mode became the default in about v0.98 (Feb 2026). Reported mainly in secondary sources: https://codex.danielvaughan.com/2026/03/29/codex-cli-mid-turn-steering/ , https://developers.openai.com/codex/cli/slash-commands **[O; exact versions U]**
- **Claude Code:** Esc interrupts. Typed messages are queued and injected. `<system-reminder>` blocks are attached to tool results and user messages to carry harness state (todos, file changes). https://code.claude.com/docs/en/agent-sdk/todo-tracking **[O]**
- **pi:** message queuing while the agent works. Aborting a request keeps the partial results. **[O]**

Implementation pattern: inject steering messages only at tool-result boundaries, appended as a user message after the pending tool results. Do not cancel an in-flight `docker exec` unless the user asks for a hard stop. This keeps the message sequence valid for both OpenAI and Anthropic APIs.

---

## 2. Tool design

### 2.1 Built-in tool sets (current)
| Harness | Lang | Core tools |
|---|---|---|
| Claude Code | TS | Read, Write, Edit (exact string replace), Glob, Grep, Bash (with background), WebFetch, WebSearch, Task tools (todo; replaced TodoWrite by default in 2026), Agent (subagents), Skill, AskUser |
| Codex CLI | Rust | shell, apply_patch, update_plan, web search (Responses), MCP |
| opencode | TS | read, glob, grep, edit, write, patch (*only for GPT models*), shell (timeout/background), webfetch, websearch, question, skill, subagent, code-mode `execute` — https://opencode.ai/docs/tools/ |
| pi | TS | read, write, edit, bash (+ optional grep/find/ls) |
| mini-swe-agent | Py | bash only |
| Terminus 2 | Py | tmux keystrokes only |
| Aider | Py | no tool calling; edits are parsed from text (whole / diff / udiff / architect) |

Observation **[O]**: harnesses that support many models, like opencode, hand out edit tools per model family: `apply_patch` for GPT models, which were trained on it, and exact-string `edit` + `write` for everyone else. This is the strongest available signal on what non-OpenAI models handle reliably.

### 2.2 Edit formats: evidence
- **Aider leaderboard [M]** (https://aider.chat/docs/leaderboards/): *percent well-formed edits* for mid-size open models using the `diff` (SEARCH/REPLACE) format: Qwen3-32B 83.6%, gpt-oss-120b 79.1%, QwQ-32B 67.6%, Qwen2.5-Coder-32B (via Hyperbolic) 71.6%. With the `whole` format, models in the same class reach 95–100% well-formed. This is a ~15–30% malformed-edit rate for 30B-class models on text-parsed diffs.
- Aider defaults to `whole` for lesser-known models because it is the easiest format for an LLM. https://aider.chat/docs/more/edit-formats.html **[O]**
- **Diff-XYZ (arXiv 2510.12487) [M]:** search/replace is best for larger models. Its v1 reports that modified udiff variants do best for smaller models, and small open models stay weak whatever the format. https://arxiv.org/html/2510.12487v2
- **Multi-turn study (arXiv 2510.13859) [M]:** whole-file output is the most stable across single- and multi-turn tasks. Diff formats reduce "lazy" edits. https://arxiv.org/pdf/2510.13859
- **Flutter/Dart study (arXiv 2609.05779) [M, cited summary]:** diff formats save tokens but produce more edits that cannot be applied, and the effect is stronger for weaker models.
- Historical result: unified diff raised GPT-4 Turbo from 20% to 61% on a laziness benchmark (Aider, 2023) **[M, old/frontier only]**.

**Conclusion:** for a 27B local model, use an exact-string `edit(path, old_string, new_string, replace_all?)` *tool call*, the Claude Code / pi / opencode style, with good errors (see §4). Keep `write` for new files and small files. Using the tool channel avoids Aider's text-parsing failures. Qwen models are heavily trained on this schema family **[O]**. Offer a whole-file rewrite fallback once an edit has failed twice on the same file. Skip `apply_patch` unless the model is trained on it (V4A grammar `*** Begin Patch ... *** End Patch`).

### 2.3 Tool descriptions
Anthropic's guidance (https://www.anthropic.com/engineering/writing-tools-for-agents) **[O, with some M]**:
- Use a few consolidated, non-overlapping tools aimed at high-impact workflows. Do not wrap every API endpoint.
- Use unambiguous parameter names, and include examples in descriptions when invalid-parameter errors show up in transcripts.
- Truncate or paginate output with sensible defaults, and tell the model how to narrow the request. Claude Code caps tool output at 25K tokens. **That is half of our context, so the cap here must be much smaller (see §7).**
- Make errors actionable and include an example of correct input.
- Measured: refining tool descriptions contributed to SOTA SWE-bench Verified results with Sonnet 3.5. A "concise" response format used about one-third of the tokens of the detailed one.

### 2.4 Parallel tool calls
- llama.cpp supports parallel tool calls for some templates but **disables them by default**. Enable with `"parallel_tool_calls": true`. https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md **[O, docs]**
- The LM Studio docs neither confirm nor deny parallel calls. Their example loops over multiple `tool_calls`. https://lmstudio.ai/docs/developer/openai-compat/tools
- Recommendation: support N tool calls per response (needed for frontier APIs). Run read-only calls concurrently and mutating calls sequentially. Do not rely on parallelism with the local model.

---

## 3. Subagents, todo/plan tracking, background tasks

- **Claude Code subagents** (https://code.claude.com/docs/en/sub-agents) **[O, docs]**: each subagent gets its own context window, system prompt and tool allowlist. It sees only the delegation message, not the parent's history. Only its final report goes back to the parent. Subagents can run in the background (with a completion notification) and be resumed by ID. Nesting goes up to 3 levels by default. Built-in types: Explore (read-only), Plan (read-only), general-purpose. Subagents are defined as Markdown files with YAML frontmatter.
- **pi** rejects subagents and todo tools: hidden subagents are a black box, and models get confused tracking state. It uses TODO.md/PLAN.md files and runs itself via bash or tmux. **[O]**
- **Measured delegation to small workers** (arXiv 2610.34241, Jul–Oct 2026): with a frontier parent delegating to a quantized Qwen3-Coder-30B-A3B worker, the worker passed 12/15 and 14/15 vs 15/15 for direct coding. Nemotron Cascade 2 passed 12/45 vs 45/45. Direct frontier coding was *cheaper per verified success*. Cold-prefix TTFT had a median of 69.4 s vs 2.8 s with cache reuse. https://arxiv.org/abs/2610.34241 **[M, case study, not pooled]**
- **Context isolation helps small models in particular [inference]:** with 49K tokens, a read-only "explore" subagent that returns a short summary is the main lever for keeping the parent context clean. The costs are a cold prefill (a new system prompt means a cache miss) and lossy summaries.
- **Todos:** Claude Code (TodoWrite, now Task tools) and Codex (`update_plan`) both ship a plan tool whose state the harness re-injects as reminders. Reported pain point: todo state disappearing (https://github.com/anthropics/claude-code/issues/7856). **[O]**
- **Background tasks:** Claude Code and opencode let shell commands run in the background and be polled later. pi uses tmux instead. For a Docker sandbox: `docker exec -d` plus a log file, with `bash_output(id)` and `kill(id)` tools.

---

## 4. Error recovery

### 4.1 Malformed tool calls (the #1 local-model failure)
- LM Studio: if model output doesn't parse into a tool call, it lands in `message.content`. "Smaller or untrained models often produce malformed calls." https://lmstudio.ai/docs/developer/openai-compat/tools **[O, docs]**
- Qwen format split: Qwen3-Instruct uses JSON inside `<tool_call>`, while Qwen3-Coder uses an XML `<function=..><parameter=..>` format. llama.cpp-family servers have mishandled the XML at times, dumping whole calls into content. A generalized XML parser landed upstream (llama.cpp PR #16932). The behaviour depends on version. https://github.com/ggml-org/llama.cpp/issues/15012 , https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/discussions/45 **[O, community; current status U]**
- llama.cpp tool calling requires `--jinja` and a tool-aware template. Unknown templates fall back to a "Generic" handler, which is less efficient. Aggressive KV-cache quantization (`-ctk q4_0`) "can significantly reduce tool-calling accuracy". https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md **[O, docs]**
- Grammar-constrained ("lazy grammar") decoding of tool calls in llama.cpp, triggered when the tool-call opener appears, is referenced in llama.cpp commits. The current function-calling doc does not describe it, and LM Studio does not document whether it constrains tool calls. **[U]**
- Quantization impact on tool calling is small [M, one author, tiny Qwen3 models, BFCL]: schema validity 0.877→0.873 and argument correctness 0.605→0.575 from full precision to Q4_K_M. https://dev.to/eryk_kubiak_c9663554a1ff4/local-coding-agent-weak-model-no-bad-plumbing-1l3j
- Arithmetic worth designing around **[O]**: a 2% per-call failure rate leaves only about 67% of 20-call runs error-free. Recovery has to be automatic.

**Harness-side recovery ladder (recommended):**
1. Tolerant parsing: if `tool_calls` is empty but `content` contains `<tool_call>`, `<function=`, a fenced JSON with `name`/`arguments`, or similar, parse it locally (Qwen JSON, Qwen XML, Hermes formats).
2. JSON repair (trailing commas, unescaped newlines in strings, single quotes), then JSON-schema validation.
3. On failure, return a tool-error message that names the expected schema and includes a minimal valid example. Do not end the turn.
4. After 2 consecutive failures, retry the request with `tool_choice: "required"` and/or a json_schema `response_format` (constrained decoding through LM Studio's structured-output path), and lower temperature.
5. Count these failures in telemetry for each model profile.

### 4.2 Loop / repetition detection
- **OpenHands StuckDetector** (on by default) detects: the same action and observation ≥4 times; the same action producing errors ≥3 times; ≥3 consecutive monologue messages; A/B ping-pong for ≥6 cycles; repeated context-window errors. It can halt or take corrective action. https://docs.openhands.dev/sdk/guides/agent-stuck-detector **[O, docs]**
- **Gemini CLI** is reported to inject a "take a step back" message after 5 identical consecutive tool calls (`TOOL_CALL_LOOP_THRESHOLD`). Source is a third-party re-implementation: https://docs.rs/koda-core/0.3.2/src/koda_core/loop_guard.rs.html **[U]**
- Small local models also loop at the *token* level, repeating text until max_tokens. Runtime fixes for looping went into llama.cpp in Feb 2026 for Qwen3-Coder-Next **[O]**. The harness needs a per-response `max_tokens`, n-gram repetition detection while streaming, and abort-and-retry.

### 4.3 Retries
Use exponential backoff on HTTP 5xx and timeouts. On a context-overflow error, compact and retry once. Never silently drop history: Ollama's silent 4K truncation is a known failure **[O]**.

---

## 5. What specifically helps 20–35B local models

**Measured**
- Qwen3.6-27B model card (via mirrors; upstream card not retrieved **[U]**): SWE-bench Verified 77.2 (internal bash+edit scaffold, **200K context**), Terminal-Bench 2.0 59.3 (Terminus 2, 256K ctx, 80K max_tokens, 3h timeout, 5-run average). https://huggingface.co/edsonts/Qwen3.6-27B **[M, vendor]**
- Third-party TB2 reproduction of Qwen3.6-27B under *native* task limits: ~45.5% vs the card's 59.5%. With generous 12× timeouts it got close to the card. https://huggingface.co/zhiyuanhusf/tb2-eval-progress **[M, k=1]**
- **Implication:** vendor numbers assume 200–256K context and long timeouts. At 49K context and 35 tok/s, expect clearly lower results. The harness's context economy is the main lever.
- Aider polyglot: Qwen3-32B reaches 40.0% (diff, 83.6% well-formed). gemma-3-27b reaches 4.9% (whole). Huge variance by model family **[M]**.
- "How much do structural tools help small coding agents?" (arXiv 2610.33958, 9 models, 170K episodes, pre-registered): adding embedding search to grep gave +0.06–0.10 Acc@10 for Qwen3 ≤14B but only +0.03 for Qwen3-32B. The gain comes from *exposing* relevant code, not from the tools existing. Random tool output *hurt* small models. Small models act on an answer shown to them less often: 0.09 / 0.24 / 0.40 conversion at 1.7B / 4B / 32B. https://arxiv.org/abs/2610.33958 **[M]**
- "The Complexity Trap" (arXiv 2508.21433): simple **observation masking** (replacing old tool outputs with placeholders) roughly halves cost and matches LLM summarization's solve rate on SWE-bench Verified. https://arxiv.org/abs/2508.21433 **[M]**
- OpenHands LLMSummarizingCondenser: up to 2× lower per-turn cost at equal or better solve rate (vendor, subset). https://openhands.dev/blog/openhands-context-condensensation-for-more-efficient-ai-agents **[M, vendor]**
- Prefix-cache reuse: median TTFT 69.4 s cold vs 2.8 s warm (arXiv 2610.34241) **[M, observational]**. At ~500 tok/s prefill, a 15K-token re-prefill costs ~30 s **[O]**.

**Opinion / practitioner consensus**
- Keep the system prompt plus tool schemas small (pi: <1K tokens). Cline ships a compact prompt for local models. Continue's agent mode uses fewer tools and shorter horizons. https://www.promptquorum.com/power-local-llm/autonomous-local-agents-actually-work **[O]**
- Most "the model can't do tools" reports turn out to be plumbing problems: wrong endpoint type, missing `--jinja`, a mismatched parser, silent context truncation, cache-busting prompt changes, or excessive thinking tokens. https://dev.to/eryk_kubiak_c9663554a1ff4/local-coding-agent-weak-model-no-bad-plumbing-1l3j **[O]**
- Validate tool-call format and turn control per model, not just per endpoint (arXiv 2610.34241) **[O from M]**.
- Thinking tokens: at 35 tok/s, 3K thinking tokens per turn add ~85 s. Make reasoning effort configurable and default it low or adaptive for routine tool steps **[O, arithmetic]**.

---

## 6. UX patterns people love

- **TUI in the terminal** is the dominant form factor: Claude Code, Codex, opencode, pi, Gemini/Qwen Code. pi's TUI appends to native scrollback with differential rendering, keeping native scroll/search and avoiding flicker **[O]**.
- **Streaming everything:** tokens, tool-call arguments (accumulated by index, as LM Studio requires), and live tool output.
- **Steer vs queue** (Codex Enter/Tab), Esc to interrupt, `/btw`-style side questions **[O]**.
- **Sessions:** continue, resume, branch/fork (`/fork` in Codex, branching in pi), stored as an append-only JSONL log. Export to HTML/Markdown.
- **Headless mode:** `-p`/`exec` one-shot with JSON-lines event output, plus an RPC/stdin mode (pi, Claude Agent SDK, Codex exec). This is required for evals (Harbor/Terminal-Bench, SWE-bench) and CI.
- **Project instructions:** AGENTS.md hierarchy (Codex caps it at 32 KiB, which is too large for 49K context).
- **Cost and token meter** in a status line. For local models, show context fill % and tok/s instead of dollars.
- **Permission modes:** pi is "YOLO by default" and argues that guardrails don't help once code can run. Since our tools already run in a Docker sandbox, default to auto-approve inside the container and prompt only for actions that leave the sandbox.

---

## 7. Recommendations for this harness

1. **One ReAct tool loop, append-only history, stateless requests.** Done = assistant message with no tool calls. Never edit earlier messages; put state changes in appended messages so llama.cpp's prefix cache stays warm (Codex design; 69 s vs 3 s TTFT evidence).
2. **Six core tools:** `bash` (via `docker exec`, with timeout and a background flag), `read` (line ranges, default ≤400 lines), `edit` (exact-string replace, unique-match required), `write`, `grep`, `glob`. Add `todo` and `task` (subagent) as optional flags. Keep the system prompt plus schemas ≤1.5K tokens. Do not ship MCP or web tools by default; make them opt-in profiles.
3. **Edit tool = exact `old_string`/`new_string` tool call, not text-parsed diffs.** Matching rules: strict match first; if no strict match, a whitespace-normalized match; if multiple matches, return an error listing the candidate line numbers. After 2 failures on one file, suggest `write` (whole file) for files under ~300 lines. Use `apply_patch` only in a GPT model profile.
4. **Model profiles** (YAML): tool-call dialect (OpenAI native / Qwen JSON / Qwen XML / Hermes), whether to parse calls from content, temperature/top_p/top_k, thinking on/off, parallel calls, context size, max output, edit tool variant. Ship a tested Qwen profile and per-provider adapters for OpenAI Chat Completions, OpenAI Responses and Anthropic Messages.
5. **Malformed-call recovery ladder** (§4.1): tolerant parse from content → JSON repair → schema-validated error with an example → constrained retry (`tool_choice: required` / json_schema) → telemetry. Never let a parse failure end the turn.
6. **Aggressive context economy for 49K:** cap tool output at ~4K tokens, keeping the head and tail and saving the full output to a file in the sandbox that the model can `read` or `grep`. Use observation masking of old tool outputs first (Complexity Trap evidence) and an LLM summary only as a fallback at ~80% fill. Cap AGENTS.md at ~4 KB. Show context % in the UI.
7. **Loop guard:** hash (tool, args). On 3 identical calls or 3 identical errors, inject a "step back, try a different approach" message. On 5, stop and ask the user. While streaming, abort on n-gram repetition and enforce a per-response `max_tokens`. Set step cap, token cap and wall-clock cap separately.
8. **A verification-before-done nudge:** when the model ends a turn after edits without having run any test, build or lint command, inject one reminder ("run the relevant tests or explain why not"), at most once per turn. This targets the premature `mark_task_complete` behaviour seen in Qwen TB2 runs. Keep plans in a visible PLAN.md / todo file rather than hidden state.
9. **Subagents as an opt-in read-only `explore` tool** with its own fresh context that returns a summary of ≤1K tokens, run sequentially (one GPU). This is the main way to keep the parent's 49K clean. Avoid deep nesting (depth 1). Note the cold-prefill cost.
10. **Steering and resume:** Enter steers (the message is injected at the next tool boundary), Tab queues, Esc interrupts while keeping partial output. Sessions are stored as JSONL, with `--continue`, `--resume` and `fork`.
11. **Headless first:** a core engine that emits a typed event stream (JSONL), with the TUI and `-p` one-shot mode as thin clients on top. Add a Harbor/Terminal-Bench and mini-SWE-bench adapter early, so every prompt/tool change is measured on your own model at 49K context (k≥3 runs; single runs are too noisy per the TB2 reproduction).

### Python vs TypeScript
**Recommendation: Python** (3.12+, asyncio, `httpx` + official `openai`/`anthropic` SDKs, Textual or prompt_toolkit + Rich for the TUI).

Why Python:
- The eval and research ecosystem you will iterate against is Python: SWE-bench, mini-swe-agent, Harbor/Terminal-Bench, OpenHands, Aider.
- Trajectory analysis and fine-tuning (if you ever train the local model on your own traces) are Python too.
- Performance is a non-issue at 35 tok/s.
- `docker exec` via subprocess or docker-py is trivial.

Counter-argument: the most polished TUIs (Claude Code, opencode, pi, Gemini/Qwen Code) are TypeScript (Ink or custom renderers), and `npx` distribution is easy. The TS side also has pi-ai, a mature multi-provider abstraction. If a best-in-class TUI is the top priority, choose TS and pi's architecture as a reference.

Mitigation for Python: keep the engine headless behind a JSONL event/RPC protocol (recommendation 11), so a TS or web front end can be added later without touching the loop.
