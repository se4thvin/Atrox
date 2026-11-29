# 02 — Context management and compaction

Research date: 2026-11-28. Target: Qwen3.8 27B (4-bit GGUF) on one RTX 3090, ~49K context, ~35 tok/s decode, LM Studio OpenAI-compatible API (llama.cpp backend), Docker sandbox. Hosted APIs must also work.

Motivating failure: in a plain chat UI, ~12 sandbox commands' pip/apt logs filled a 32K window in about six minutes and the run died. **That failure was caused by tool output entering the context unbounded, not by a missing summariser.** Most of the design below follows from that.

Legend: **[measured]** = numbers from a benchmark or log; **[doc]** = official docs or source code; **[reverse-eng]** = community reconstruction of closed source; **[opinion]** = guidance or argument; **[unverified]** = I could not confirm it against a primary source; **[estimate]** = my own arithmetic.

---

## 1. How existing harnesses handle context

| Harness | Trigger | What stays verbatim | Tool-output handling | Summary style | Manual |
|---|---|---|---|---|---|
| **Claude Code** | Auto near the limit. Community reports put the default around 83% of a 200K window, and say `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` can only *lower* it [unverified, [issue #31806](https://claudeissues.com/issue/31806-claude-autocompact-pct-override-cannot-raise-threshold-above-default-83)] | Recent messages under partial compaction. After compaction it re-reads "the five most recently accessed files" [doc, [Anthropic](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)]. CLAUDE.md is reloaded | Since v2.1.2, large outputs go to disk and the model gets a ~2KB preview plus a path [reverse-eng/issue, [#17944](https://claudeissues.com/issue/17944-bug-bash-max-output-length-ignored-after-v2-1-2-large-outputs-persisted-to-disk)]. Older builds cut at 30K chars. There is a "microcompact" layer that stubs stale tool results and unchanged re-reads [reverse-eng, [inspect](https://claude-code-inspect.pages.dev/context-engine/compression)] | 9 sections: primary request and intent, key technical concepts, files and code, errors and fixes, problem solving, **all user messages**, pending tasks, current work, optional next step. Written as `<analysis>` then `<summary>`, and the analysis is stripped [reverse-eng, [prompt.ts dump](https://tangled.org/nonbinary.computer/claude-code/blob/main/services/compact/prompt.ts)] | `/compact <focus>`, plus a "Compact Instructions" section in CLAUDE.md [doc, [how it works](https://code.claude.com/docs/en/how-claude-code-works)]. It stops after a few attempts when a single output refills context ("thrashing error") [doc] |
| **Codex CLI** | Token threshold `model_auto_compact_token_limit`, reportedly capped at 90% of the window [unverified, [gist](https://gist.github.com/sam-saffron-jarvis/30403c1bc5682bf9f69fa00933aad815)]. `effective_context_window_percent` = 95% [reverse-eng, [research notes](https://lin-guanguo.github.io/llm-memory-research/codex-context.research/)] | **Recent user messages, newest first, up to `COMPACT_USER_MESSAGE_MAX_TOKENS = 20_000`**, plus the summary. Assistant and tool turns are dropped [doc, [compact.rs](https://raw.githubusercontent.com/openai/codex/main/codex-rs/core/src/compact.rs)] | Each item is truncated when recorded, default 10,000 bytes, **before** it enters history [reverse-eng] | "CONTEXT CHECKPOINT COMPACTION … handoff summary for another LLM that will resume the task": progress and decisions, constraints and preferences, remaining work, critical data. OpenAI models use server-side `/responses/compact` (opaque encrypted item) | `/compact`. `compact_prompt` / `experimental_compact_prompt_file` override. If the compaction itself overflows, the oldest items are removed one by one |
| **OpenHands** (SDK) | `LLMSummarizingCondenser`: condense on event count > `max_size` (class default 240; `default_condenser()` uses 80) **or** tokens > the model's input limit (hard) [doc, [source](https://raw.githubusercontent.com/OpenHands/software-agent-sdk/main/openhands-sdk/openhands/sdk/context/condenser/llm_summarizing_condenser.py)] | `keep_first` events (2, or 4 in the default) plus the system prompt are never condensed. The tail stays about `max_size/2`. It condenses at least 10% per pass | Separate condensers exist (observation masking, recent-events, amortised forgetting) [doc, [condenser docs](https://docs.openhands.dev/sdk/arch/condenser)] | Template sections: USER_CONTEXT, TASK_TRACKING (exact task IDs/statuses), COMPLETED, PENDING, CURRENT_STATE, CODE_STATE, TESTS, CHANGES, DEPS, VERSION_CONTROL_STATUS [doc, [summarizing_system.j2](https://raw.githubusercontent.com/OpenHands/software-agent-sdk/main/openhands-sdk/openhands/sdk/context/condenser/prompts/summarizing_system.j2)] | Agent can request condensation. A hard reset retries with event strings scaled ×0.8 up to 5 times |
| **opencode V2** | Window minus a buffer. Buffer default 15%, minimum 16K. On a provider "too long" error it compacts once and retries [doc, [compaction](https://opencode.ai/v2/docs/compaction)] | `compaction.keep.tokens = 15000` of recent conversation. Long tool output inside that tail is shortened | V1 pruned old tool outputs beyond the newest ~40K tokens, and only when ≥20K could be reclaimed (`PRUNE_PROTECT`/`PRUNE_MINIMUM`) [reverse-eng, [deepwiki](https://deepwiki.com/vbgate/learn-opencode/7.3-context-compaction-system)]. V2 dropped in-place pruning [doc] | Objective/requirements, decisions, completed and active work, blockers, next move, relevant files. Written "so another agent could continue" | API compact endpoint. **Background compaction** (summary pre-written before it is needed) is on by default. Separate compaction model is configurable |
| **Goose** | `min(0.8 × window, 225K)` [doc, [smart context mgmt](https://goose-docs.ai/docs/guides/sessions/smart-context-management)] | n/a | **Older tool outputs are summarised in the background while recent calls stay full** (`GOOSE_TOOL_CALL_CUTOFF`) [doc] | Templates `compaction_request.md` / `compaction.md` are user-editable | `/compact`. Fallback strategies: summarize / truncate / clear / prompt |
| **Cline** | Near the window limit (number not documented) [doc, [auto-compact](https://docs.cline.bot/features/auto-compact)] | Summary replaces history | n/a | "Comprehensive summary": technical details, code changes, decisions, files. **Notes that the summary call reuses the existing prompt cache**, because it is appended to the existing conversation | Checkpoints can roll back past a summarisation. Falls back to rule-based truncation on unsupported models |
| **Roo Code** | `autoCondenseContextPercent` slider, 5–100%. On a context-exceeded error it reportedly forces a condense at 75%, then truncates [doc + reverse-eng, [Roo docs](https://docs.roocode.com/features/intelligent-context-condensing), [deepwiki](https://deepwiki.com/RooCodeInc/Roo-Code/7.2-context-window-management)] | n/a | Sliding-window "non-destructive" truncation as fallback | Custom condense prompt; separate condensing model profile | Manual condense button |
| **Aider** | Chat-history budget ≈ window/16, clamped to 1K–8K tokens, `--max-chat-history-tokens` [unverified, [secondary](https://openoxide.pages.dev/features/context/chat-history/)] | Recent messages | Not an autonomous tool-loop agent, so this matters less | **Recursive summarisation** by the weak model, splitting and re-summarising up to depth 3 [unverified] | `/clear`, `/drop` |
| **Anthropic API** (hosted) | `clear_tool_uses_20250919`: trigger 100K input tokens, keep 3 tool uses, optional `clear_at_least`, `exclude_tools`. Server compaction (`compact-2026-09-04` on-demand; threshold variant) [doc, [context editing](https://platform.claude.com/docs/en/build-with-claude/context-editing), [compaction](https://platform.claude.com/docs/en/build-with-claude/compaction)] | Keep-recent-turns option. Background compaction | Clearing replaces results with a placeholder and keeps the tool *call* by default | Custom summarisation prompt supported | **`clear_at_least` exists because each clear invalidates the prompt cache, so clear only when the gain pays for it** [doc] |

Patterns that recur across them:
1. Everyone caps tool output **at ingestion** (Codex 10KB, Claude Code persist-to-disk with a 2KB preview). This is the cheapest and most cache-friendly lever.
2. Two tiers are standard: a cheap no-LLM layer (clear or mask old tool results) and an expensive LLM summary. Goose, opencode V1, Claude Code microcompact, Anthropic API clearing and OpenHands all do this.
3. The summary is framed as a **handoff to another agent** (Codex, opencode) with explicit sections for user intent, done vs pending, files, errors, and next step.
4. Several keep **user messages verbatim** rather than summarising them: Codex keeps up to 20K tokens of them, and Claude Code has an "all user messages" section.
5. Background or pre-emptive summarisation (opencode, Anthropic) hides the latency. That is less useful on a single local GPU, which cannot run two jobs at once without slowing both.

---

## 2. Research evidence

### 2.1 Observation masking vs LLM summarisation — measured
**Lindenbauer et al., "The Complexity Trap" (JetBrains Research and others, NeurIPS 2025 DL4Code), [arXiv 2508.21433](https://arxiv.org/abs/2508.21433).** SWE-agent on SWE-bench Verified (500 instances, 250-turn limit) [measured]:

| Model | Raw | Obs. masking (M=10) | LLM summary (N=21, tail 10) |
|---|---|---|---|
| Qwen3-32B | 17.0%, $1.12 | 15.0%, $0.55 | 16.0%, $0.50 |
| Qwen3-32B thinking | 23.0%, $0.51 | 24.6%, $0.46 | 24.8%, $0.51 |
| Qwen3-Coder 480B | 53.4%, $1.29 | **54.8%, $0.61** | 53.8%, $0.64 |
| Gemini 2.5 Flash | 32.8%, $0.41 | 35.6%, $0.18 | 36.0%, $0.24 |
| Gemini 2.5 Flash thinking | 40.4%, $0.56 | 36.4%, $0.24 | 31.4%, $0.25 |

- Masking (replacing observations older than the last M turns with a placeholder, while keeping the agent's actions and reasoning) roughly **halves cost** and matches or beats summarisation in most configurations.
- **Summaries lengthen trajectories by ~13–15%.** The authors' explanation is that a summary hides the signs that the agent is stuck, so it keeps going.
- Summary calls are 0.65–7.2% of instance cost and get little cache reuse.
- A **hybrid** (masking first, an occasional large summary with N=43) was 7% cheaper than masking and 11% cheaper than summary, with +2.6pp solve rate. The hybrid with **small, frequent** windows was *worse* "due to compounding KV-cache inefficiencies".
- The optimal masking window is scaffold-dependent: M=10 was right for SWE-agent, but OpenHands needed M=58, and reusing M=10 there "degraded performance drastically".
- Caveat: this is one benchmark and one task type, and the smallest model is 32B. The Qwen3-32B non-thinking cost numbers ignore cache pricing.

**Takeaway for us:** masking old observations is a first-class strategy and not a downgrade. Summarise rarely and in big chunks.

### 2.2 Structured summaries — measured (vendor)
**Factory, "Evaluating context compression" (Dec 2025), [factory.ai/news/evaluating-compression](https://factory.ai/news/evaluating-compression).** Covers 36K+ production messages and uses probe questions to test whether the agent can continue the task [measured, vendor self-evaluation].
- Their *anchored iterative* summary (summarise only the newly evicted span and merge it into a persistent summary, rather than regenerating everything) scored +0.35 quality over OpenAI `/responses/compact` and Anthropic SDK compaction at similar compression.
- **All methods were weak at tracking which files were created, modified or read (best 2.45/5).** File state needs to be tracked deterministically by the harness, not left to the summariser.

**ACON (Microsoft, [arXiv 2510.00615](https://arxiv.org/abs/2510.00615), ICML 2026)** [measured]:
- Optimising the *compression guideline* text against failure cases cut peak tokens by 26–54% on AppWorld, OfficeBench and multi-objective QA with performance largely kept.
- Compressors distilled into small models kept >95% of accuracy.
- **Small agent models gained up to 46%** from good compression, which bears directly on a 27B local model.

### 2.3 Context rot — measured
**Chroma, "Context Rot" (Jul 2025), [research.trychroma.com/context-rot](https://research.trychroma.com/context-rot).** 18 models, including Qwen3-32B [measured]:
- Performance degrades non-uniformly as input length grows, even on trivial tasks such as repeating words.
- It degrades faster when the needle is semantically far from the query or there are distractors.
- Caveat: longer inputs often come with harder tasks.

Anthropic frames context as "a finite resource with diminishing marginal returns" [opinion, [effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)]. For a 4-bit 27B model, assume rot sets in well before 49K [opinion, untested on Qwen3.8]. That argues for keeping the working set small (≤ ~30K), not just under the limit.

### 2.4 Context-engineering guidance (opinion, from experienced builders)
- **Anthropic** ([link](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)):
  - Find "the smallest set of high-signal tokens".
  - Tool-result clearing is "one of the safest lightest touch forms of compaction".
  - When tuning a compaction prompt, maximise recall first and then precision.
  - Use structured note-taking (NOTES.md, todo lists) outside the window.
  - Prefer **just-in-time retrieval**: keep paths and queries in context and load content via tools, rather than preloading. Claude Code is a hybrid: CLAUDE.md is preloaded, everything else is fetched.
  - Sub-agents return 1–2K-token distilled results.
- **Manus** ([link](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)):
  - **KV-cache hit rate is "the most important metric"**. Their input:output ratio is ~100:1, and cached tokens are 10× cheaper on Claude.
  - Keep the prefix stable: no timestamps in the system prompt, deterministic JSON serialisation, append-only history.
  - Don't add or remove tools mid-task; mask them instead.
  - **Use the file system as externalised, restorable memory.** Drop content but keep the path or URL so it can be re-fetched.
  - Recite goals in a todo.md at the end of context to fight lost-in-the-middle (a typical task is ~50 tool calls).
  - **Keep errors in context** so the model doesn't repeat them.

---

## 3. Local-model specifics (llama.cpp / LM Studio on a 3090)

### 3.1 How prefix reuse works and what breaks it [doc]
- llama-server's `cache_prompt` is on by default. It compares the **rendered token sequence** of the new prompt against what is in the slot's KV cache and only evaluates the suffix after the first differing token ([server README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)).
- Appending a tool result does not invalidate the prefix. **Editing anything earlier (masking an old tool output, rewriting a summary, changing the system prompt, reordering JSON keys, inserting a timestamp) invalidates everything after the edit** ([explainer](https://www.vincentschmalbach.com/why-llamacpp-reprocesses-the-whole-prompt-after-every-tool-call-and-how-to-keep-the-kv-cache-warm/)).
- `--cache-reuse N` (KV shifting of reusable chunks) defaults to 0. It is a niche option and does not fix a changed prefix.

### 3.2 Qwen3.8 27B is a hybrid model — this makes edits worse
- Qwen3.8 27B is reported as "a dense hybrid with 48 Gated DeltaNet layers and 16 full-attention layers" ([hackmd 3090 bench](https://hackmd.io/@thc1006/qwen3-8-27b-speculative-decoding-rtx-3090)) [unverified, consistent with the Qwen3.5/3.6 lineage].
- Recurrent (DeltaNet) state **cannot be rolled back to an arbitrary token**. llama.cpp keeps *context checkpoints* (`--ctx-checkpoints`, default 32 per slot) and can only resume from a checkpoint at or before the divergence point [doc].
- [llama.cpp #24055](https://github.com/ggml-org/llama.cpp/issues/24055) (Jun–Nov 2026) documents "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory)" on Qwen3.6-27B and similar models [measured, user logs]:
  - 67–71K tokens re-processed every turn, at 38–41 s per turn.
  - A one-line edit in a 5.3K system prompt led to 0 cached tokens (build b12242, Nov 2026).
  - Fixes landed piecemeal: #24176 checkpoints at each user message, #24411, and #24797 / #25592 restoring the exact recurrent position.
  - A patched build re-read a 38.5K prompt in 40.8 s cold vs 0.1–0.3 s with a checkpoint restore.
- **LM Studio bundles its own llama.cpp runtime version. Whether it includes these fixes is unknown and must be measured** [unverified].
- Implication: on this stack, even an "append-only" history can be reprocessed if checkpoints are invalidated, and any mid-history edit is close to a full re-read.

### 3.3 Cost of re-reading 40K tokens on a 3090 [estimate from measured neighbours]
Measured neighbours:
- Qwen3.6-27B Q5_K_XL on a 3090: **1,247 tok/s pp512** ([search summary of community post](https://forums.developer.nvidia.com/t/qwen3-6-27b-is-out/367503)) [measured, unverified source detail].
- ik_llama.cpp IQ4_KS on a 3090: 1,261 tok/s prefill [measured, secondary].
- On a DGX Spark, Qwen3.6-27B Q4_K_M prefill fell from 1,084 to 941 tok/s between depth 0 and 8K ([NVIDIA forum](https://forums.developer.nvidia.com/t/mtp-llama-cpp-a-look-at-qwen3-6-27b/370298)) [measured]. Attention cost grows with depth, but only 16 of 64 layers are full attention, so the slowdown is modest.
- **Assume ~900–1,200 tok/s on a 3090 averaged over a 0–40K prefill.**

| Event | Tokens processed | Time |
|---|---|---|
| Re-read 40K prompt cold | 40,000 prefill | **~35–45 s** [estimate] |
| Normal turn, cache warm, 1.5K new tool output | 1,500 prefill + 300 decode | ~1.5 s + ~9 s |
| LLM summary (1.5K tokens out) appended to warm cache | ~300 prefill + 1,500 decode | **~43 s** |
| Rebuild after compaction (sys + summary + tail ≈ 14K) | 14,000 prefill | ~12–15 s |
| Masking one old observation at depth 5K in a 40K prompt | ~35,000 prefill (everything after the edit) | ~30–40 s |

Conclusions:
- **Per-turn masking (the JetBrains rolling window) is a cost disaster locally.** Every turn moves the mask boundary and forces a 30–40 s re-read. It is only viable if masking happens **at compaction events**, not continuously.
- **Decode dominates the cost of an LLM summary** at 35 tok/s, so cap summary length (~1–1.5K tokens). One compaction costs about a minute in total.
- Do the summary call **as an append to the warm prefix** (same system prompt and history, plus a final "now write the handoff summary" user message) rather than as a fresh request with a different system prompt. Cline makes the same point. A fresh request with a new system prompt would cost an extra ~40 s re-read.

### 3.4 Chat template traps [unverified for Qwen3.8; verify with `cache_n`]
- Qwen3-family templates drop `<think>` content from assistant turns before the last user message. When a new user message arrives, the rendered history changes and the cache breaks at the first earlier assistant turn.
- Inside one autonomous tool loop (no new user message), the prefix stays stable.
- Mitigations:
  - Keep reasoning out of history yourself: store it, but never re-send it.
  - Render history identically every time.
  - Check `timings.cache_n` (llama-server) after each call to detect breaks.

### 3.5 LM Studio specifics [mostly unverified]
- LM Studio has a per-model **context overflow policy** (Stop at Limit / Rolling Window / Truncate Middle). Reports say it can silently truncate the oldest tokens or emit garbage without an error ([fast.io](https://fast.io/resources/lm-studio-context-length/), [bug #1806](https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1806)). **The harness must never let the server truncate.** Keep requests under the loaded context length with margin, and treat an unexpected `finish_reason` or a server-reported `prompt_tokens` < expected as an error.
- LM Studio can also auto-reduce the loaded context length because of memory guardrails (reported 6,144 → 4,864). Read the actual loaded context length at startup rather than trusting config.

### 3.6 Token counting
- **Ground truth = server-reported `usage.prompt_tokens` from the previous response** [doc].
  - LM Studio ≥0.3.17 includes the system prompt and tool definitions in counts. ≥0.3.18 supports `stream_options.include_usage` for streaming ([LM Studio changelog](https://www.lmstudio.ai/docs/developer/api-changelog)).
  - llama-server additionally returns `timings.cache_n` / `prompt_n` / `prompt_ms`. Log these: they are the cache-health metric.
- For the *next* request, estimate = last `prompt_tokens` + last `completion_tokens` (minus stripped reasoning) + estimate(new messages).
  - New-message estimate: use `/tokenize` when the backend is raw llama-server ([doc](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)), the HF tokenizer for the model locally, or chars/3.2 for code and logs as a conservative fallback.
  - LM Studio's OpenAI-compatible API has no documented tokenize endpoint [unverified; the lmstudio SDKs expose tokenisation].
- Hosted: Anthropic `count_tokens`, tiktoken for OpenAI, or the usage field.
- Always keep ≥10% slack for estimation error and tool-definition overhead.

---

## 4. Proposed compaction design for this harness

Design principles, in priority order:
1. **Bound tool output at ingestion.** This fixes the observed failure and costs no cache.
2. **Keep history append-only between compaction events.**
3. When compacting, do one large, batched cut so each cache break buys a lot of space.
4. Track state deterministically, not via the LLM.
5. Use the same mechanism for hosted APIs, with thresholds scaled to the window.

### 4.1 Budget (49,152-token window, local profile)

| Slice | Tokens |
|---|---|
| System prompt + tool schemas (frozen, byte-stable) | ≤ 5,000 |
| State block / pinned notes (appended, see 4.4) | ≤ 1,500 |
| Reserved for output (reasoning + answer/tool call) | 6,000 |
| Safety slack (estimation error) | 3,000 |
| **Usable history** | **~33,500** |

Thresholds are expressed as fractions of usable history so they scale to hosted windows. On hosted APIs with 200K+ windows, cap the effective window at ~100K anyway because of context rot.

- **Soft trigger, 60% of usable (~20K history):** run Tier 1, the observation mask, but only if it reclaims ≥ 8K tokens. This is the `clear_at_least` idea.
- **Hard trigger, 80% of usable (~27K history), or Tier 1 couldn't reach < 60%:** run Tier 2, the LLM summary.
- **Emergency:** a server "context exceeded" error, or estimated prompt > window − output reserve. Run Tier 2 immediately. If the summary call itself won't fit, mask everything except the last 2 turns first, then summarise. Stop after 2 consecutive failed compactions instead of looping (Claude Code's thrashing guard).
- **Post-compaction target: ≤ 35% of window (~17K total)**, so the next compaction is many turns away.
- Check thresholds between turns only, never mid-tool-call.

### 4.2 Tier 0 — ingestion limits (always on, zero cache cost)
Each tool result is processed **before** it is appended:

1. **Sanitise:**
   - Strip ANSI codes.
   - Collapse `\r` progress-bar redraws to the final state.
   - Collapse runs of identical or near-identical lines ("[… 412 similar lines: `Get:… deb.debian.org …`]").
   - Drop pip/apt download and progress noise using a known-pattern filter.
2. **Offload:** always write the full raw stdout/stderr to the sandbox at `/workspace/.harness/out/<turn>-<tool>.log` (path stable and visible to the agent).
3. **Cap:**
   - Default 2,000 tokens per result: head 600 + tail 1,200, plus a footer. Errors tend to be at the end, so the tail gets more.
   - Footer: `[output truncated: 18,431 lines, 412 KB, exit=1. Full log: /workspace/.harness/out/0007-bash.log — use grep/read_file with line ranges]`.
   - The per-tool cap is configurable: `read_file` can go to 6K with explicit line ranges, search results to 1.5K.
   - If the exit code is non-zero, extract lines matching `error|Error|ERROR|Traceback|failed|E:` (± 3 lines) from the elided middle into a ≤ 500-token "errors" excerpt.
4. **Nudge:** the system prompt tells the agent to run installs quietly (`pip -q`, `apt-get -qq -y`, `DEBIAN_FRONTEND=noninteractive`, `npm --silent`) and to redirect verbose builds to a file and `tail` them. The harness could also wrap common installers itself [opinion].
5. **Per-turn aggregate cap:** at most 6K tokens of tool output per assistant turn (for parallel calls).

With this alone, the motivating failure (12 install commands) costs ~12 × ≤2K = ≤24K worst case instead of overflowing, and typically far less after sanitisation.

### 4.3 Tier 1 — batched observation masking (no LLM call)
- Replace the **content** of tool results older than the last **K = 6 tool results** with a one-line stub. Keep the tool *call* (name and arguments) and the assistant's reasoning or text verbatim:
  `[result elided at compaction #2 — exit=0, 1,204 lines; full output: /workspace/.harness/out/0007-bash.log]`
- K = 6, not JetBrains' M = 10, because our cap makes each result ≤2K. Tune it on our own eval set: JetBrains found the optimum is scaffold-specific.
- Never mask:
  - results from `read_state`/notes tools (like `exclude_tools`);
  - the most recent result of any file currently being edited;
  - error outputs from the last 3 failures. Errors are signal, per Manus.
- This is the first cache break. Do it all at once, and only if ≥8K is reclaimed.

### 4.4 Tier 2 — LLM handoff summary (rare, big chunk)
- **What is summarised:** everything between the frozen prefix and the verbatim tail.
- **What stays verbatim:**
  - the frozen system prompt and tools;
  - the **original task message** (first user message), always;
  - **all later user messages**, up to 4K tokens total; beyond that, the oldest are summarised. This follows Codex and the Claude Code "all user messages" section;
  - the last **~6K tokens** of turns, cut at a turn boundary that never splits a tool call from its result. This is about 3–5 turns, scaled down from opencode's 15K for our smaller window.
- **How:**
  - Append a final user message containing the summary template to the **current, warm** conversation. Same model, same system prompt: no prefix re-read. Tier-1 masking is applied first so the summariser sees less noise; the hybrid paper had summaries see unmasked context, but locally we can't afford the re-read [opinion/tradeoff].
  - Limit `max_tokens` to 1,500 for the summary. Disable thinking for this call if the template allows it (Qwen `/no_think` or `enable_thinking=false`).
  - **Anchored iteration (Factory):** if a previous summary exists, the prompt says "update the existing summary with the new events". It does not regenerate from scratch.
- **Summary template** (handoff framing, sections chosen from Claude Code, Codex, OpenHands and Factory):

```
You are writing a HANDOFF NOTE so another instance of you can continue this task with no other memory.
Be specific: exact file paths, commands, error messages, versions, IDs. No narrative. Max ~1,200 tokens.
If a <previous_summary> exists, update it: keep still-true facts, mark finished items done, add new ones.

## Goal
User's objective and acceptance criteria, in their words where possible. Constraints/preferences the user stated.
## Progress (done)
Bullet list of completed steps with outcomes (what worked, verified how).
## Current state
What is in progress right now; last command run and its result; environment state (installed packages, running services, env vars, cwd).
## Decisions & rationale
Choices made and why; approaches rejected and why (so they are not retried).
## Errors & dead ends
Errors hit, root cause if known, fix applied or still open. Commands that FAILED and must not be repeated as-is.
## Pending / next steps
Ordered list. First item = the very next action.
## Key references
Paths of important logs in /workspace/.harness/out/, URLs, line numbers. (File modification list is supplied by the harness separately — don't reconstruct it.)
```

- **After the summary, the harness rebuilds the request in this order:**
  1. frozen system prompt + tools (byte-identical; this prefix stays cached on servers that keep the slot or checkpoints);
  2. original task;
  3. `[COMPACTION #n]` summary message;
  4. **harness-generated state block** (deterministic, not LLM). It contains:
     - files created/modified/read, with sizes and mtimes (fixing the weakness Factory measured);
     - the todo list;
     - packages installed (parsed from the commands run);
     - background processes;
     - cumulative tokens, turns and compaction count;
  5. later user messages;
  6. verbatim tail.

  Total ≈ 5K + 1K + 1.5K + 1K + ≤4K + 6K ≈ **~15–18K**.
- **Re-read cost:** ~12–15 s for the ~10K that differs from the cached prefix. **Total compaction cost ≈ 1 minute**, and at the proposed thresholds it happens roughly every 15–30 tool calls rather than every turn.
- Persist every summary and the full transcript to `/workspace/.harness/history/` so the agent can grep its own past ("restorable compression"). Expose it as a read-only `recall` capability via ordinary file tools.

### 4.5 Cache-friendliness rules (local and hosted)
- The system prompt and tool list are frozen for the session: no dates, no cwd, no token counters in them. Dynamic info goes in appended messages.
- Serialise JSON deterministically (sorted keys, fixed float formatting). Never re-render old messages differently.
- Never re-send reasoning content from earlier turns. Store it in logs only. This keeps the rendered history identical whether or not the template would strip it.
- Between compaction events, history is strictly append-only. Tier 0 runs before append; Tiers 1 and 2 only run at events.
- Recite the todo list as an appended short message every ~10 turns, Manus-style. Do not edit a pinned block in place, because editing breaks the cache.
- Log `timings.cache_n` / `prompt_n` / `prompt_ms` per request (llama-server) or `cached_tokens` (hosted). Alert when a non-compaction turn re-processes > 2× its new tokens; that means a hidden prefix break or a hybrid-checkpoint bug (#24055).
- Recommended llama-server flags when not using LM Studio: `--ctx-checkpoints 64`, `--cache-ram` sized to RAM, `--parallel 1` (so requests can't land on another slot), `-ub 1024–2048` for faster prefill. Test the build against #24055.
- Hosted Anthropic: Tier 1 maps to `clear_tool_uses` with `clear_at_least`; Tier 2 can use server compaction with our template as the custom instructions. Hosted OpenAI: optionally use `/responses/compact`. Keep our own state block in all cases.

### 4.6 Things to measure before freezing numbers
1. Actual 3090 prefill tok/s for Qwen3.8 27B Q4 at depths 0/16K/32K/48K, using `llama-bench -p 2048 -d 0,16384,32768`.
2. Whether LM Studio's runtime reuses the cache across tool turns for this hybrid model (`cache_n`), and its overflow-policy behaviour.
3. Template behaviour when a new user message arrives: does the cache break?
4. Masking window K (4/6/10) and tail size (4K/6K/10K) on a small internal task suite of install, debug and edit tasks. Measure success rate, total wall-clock and total tokens, not compression ratio (Factory's point).

---

## 5. Source quality notes
- Primary and official: JetBrains/arXiv paper, Anthropic engineering post and API docs, OpenHands SDK source, Codex `compact.rs`, opencode V2 docs, Goose docs, Cline docs, llama.cpp README and issue #24055, LM Studio changelog, ACON paper, Chroma report.
- Vendor self-evaluation: Factory.
- Reverse-engineered or community: Claude Code internals (thresholds, prompt sections, microcompact), Codex thresholds, opencode V1 pruning constants, Aider budgets, Roo forced-condense at 75%, LM Studio overflow behaviour, all 3090 prefill numbers (no direct Qwen3.8 27B Q4 pp benchmark found).
