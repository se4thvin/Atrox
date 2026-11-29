# 06 — Local models in an agent harness, and evaluating the harness

Researched 2026-11-28. Scope: getting good agent behaviour out of huihui-ai/Huihui-Qwen3.8-27B-abliterated (UD-Q4_K_XL GGUF, 17.4 GB) on one RTX 3090 through LM Studio 0.4.x (llama.cpp engine), while still supporting hosted APIs. The second half covers how to evaluate the harness.

Legend:
- **[M]** measured evidence. A reproducible number from a primary or close-to-primary source.
- **[V]** vendor-reported. The model's authors ran it and nobody has reproduced it independently.
- **[C]** community anecdote, or a blog post with a small sample.
- **[U]** unverified. I could not confirm it against a primary source.
- **[O]** my opinion or inference.

---

## 1. What the target model actually is (this matters for everything below)

Source: the official model card at https://huggingface.co/Qwen/Qwen3.8-27B. Release coverage: https://rits.shanghai.nyu.edu/ai/qwen3-8-27b-one-gpu/ and https://www.morphllm.com/qwen-3-8.

- **Basics.** Dense 27B, vision-language, Apache-2.0, released 2026-08-14. Native context is 262,144 tokens, extensible to 1M with YaRN.
- **Hybrid architecture.** It has 64 layers arranged as 16 blocks of (3× Gated DeltaNet linear-attention + 1× Gated Attention). The full-attention layers use 24 Q heads, **4 KV heads**, head dim 256. This has two consequences:
  1. **The KV cache is very cheap.** Only 16 layers hold a KV cache. Per token that is 16 × 4 × 256 × 2 (K and V) ≈ 32K elements, which works out to about **64 KB/token at f16 and about 34 KB/token at q8_0**. At 49K context the KV cache is only about 1.7 GB at q8_0. [O: my own arithmetic from the card; verify against llama.cpp's load log.] So the observed 49K ceiling is probably *not* set by the KV cache. Other likely consumers of VRAM:
     - the vision projector (mmproj), if it is loaded
     - compute buffers
     - the MTP head
     - the Windows desktop's VRAM use

     You can likely reach 80–128K on 24 GB if you drop the mmproj and run the GPU headless. [U: needs a test.]
  2. **Prompt caching behaves differently from a pure transformer.** The DeltaNet layers carry recurrent state, and you cannot "rewind" that state to an arbitrary token position. llama.cpp therefore has to restore it from saved *checkpoints*. If your harness edits anything earlier in the prompt, the server reprocesses everything. See §3.
- **Multi-Token Prediction (MTP).** The model was trained with an MTP head. The huihui card says "MTP and visual has not been modified", so the head survives abliteration (https://huggingface.co/huihui-ai/Huihui-Qwen3.8-27B-abliterated). That makes native speculative decoding possible (§3).
- **Thinking is ON by default.** Thinking can be turned off with `enable_thinking: false`, and `reasoning_effort` takes `xhigh` (the default), `medium` or `low`. Note that the huihui sample script defaults `enable_thinking=False`.
- **`preserve_thinking` defaults to true.** Thinking blocks from earlier turns stay in the history. Qwen says explicitly that this helps agent consistency *and KV cache reuse*. [V]
- **Recommended sampling** (from the model card):

| | temperature | top_p | top_k | min_p | presence_penalty |
|---|---|---|---|---|---|
| Thinking | 1.0 | 0.95 | 20 | 0 | 0.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0 | 1.5 |

### Vendor benchmarks [V]

Source: the model card. SWE-bench Pro was run inside the **Claude Code harness**, and Qwen re-graded a "refined" SWE-bench Pro. Opus's 53.4 is its official number on the original set, so the comparison is not apples to apples (https://www.qubrid.com/blog-news/qwen38-27b-benchmarks-official-and-independent-results).

| Benchmark | Qwen3.8-27B | Qwen3.6-27B | Opus 4.6 Max |
|---|---|---|---|
| Terminal-Bench 2.1 (Terminus) | 73.0 | 63.4 | 78.2 |
| SWE-bench Pro (refined) | 61.7 | 53.5 | 53.4* |
| NL2Repo | 42.3 | 36.2 | 47.6 |
| DeepSWE 1.1 | 42.2 | 13.3 | – |

Other numbers:
- **Independent:** an Artificial Analysis Intelligence Index of about 52 at max reasoning [C/U, second-hand].
- **tau2-bench airline on OpenRouter:** about 77.5% ±2.6 for "Qwen3.8 27B" (https://openrouter.ai/benchmarks/tau2-bench-airline) [U: snippet only].
- **Missing:** I found no independent reproduction of Terminal-Bench or SWE-bench scores for this model.

Remember that these are **BF16, full-context, thinking-xhigh** numbers. A Q4 quant at about 49K context in a new harness will score lower. Expect that, and measure it (§6).

---

## 2. Tool calling with Qwen3.x on llama.cpp / LM Studio

### Native format and templates

- **Format.** Qwen3.5/3.6/3.8 templates emit an XML-ish tool-call format (`<tool_call><function=name><parameter=x>…`), the "qwen3_coder" style. Older Qwen3 models used Hermes-style JSON inside `<tool_call>`.
- **Parsing in llama-server.** llama-server with `--jinja` derives the parser from the template on recent builds. Older builds only parsed Hermes JSON, so XML calls would leak into `content` with an empty `tool_calls`. [C]
  - Discussion: https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/discussions/45
  - Template: https://huggingface.co/Moore2877/Qwen-Agentic-Chat-Template-llamacpp
  - Workaround for old builds: `--chat-template-kwargs '{"tool_call_format":"json"}'`. This only works with templates that support the kwarg.
- **Known failure modes (2026):**
  - **Instruct models misdetected as thinking models.** Tool calls then land in `reasoning_content` instead of `tool_calls`. Workaround: `--reasoning off` (https://github.com/ggml-org/llama.cpp/issues/20809). [M: bug report with logs]
  - **`json.exception.parse_error.101`** on Qwen3.6-27B with community template v16 (https://huggingface.co/froggeric/Qwen-Fixed-Chat-Templates/discussions/20). [C]
  - **The qwen3_coder XML parser was rewritten** to fix atomic-tag handling. That implies earlier builds mis-parsed some calls (https://app.semanticdiff.com/gh/ochafik/llama.cpp/commit/bc2e5c845b8f4a0fc6df556fda19e660993cb353). [M: code change, date unclear]
  - **On vLLM, `qwen3_coder` worked better than `qwen3_xml`** with OpenCode (https://forums.developer.nvidia.com/t/qwen3-5-tool-calling-finally-fixed-possibly/366451). [C]
- **Status.** The user has already observed that tool calling works in LM Studio. LM Studio bundles its own llama.cpp engine version and template handling, so pin the engine version and re-test after every update.

### Should the harness keep thinking in the history?

- **Qwen's guidance [V]:** keep it (`preserve_thinking=true`). It helps consistency across tool steps.
- **Cache argument [O, strongly supported by §3]:** on this hybrid model, *any* rewrite of earlier turns invalidates the recurrent-state checkpoints and forces a full re-prefill. Prefill at about 49K is expensive on a 3090. Some templates (and some harnesses) strip `<think>` from earlier assistant turns. That changes the prefix, so the whole conversation gets re-prefilled on every turn.
- **The cost of keeping it:** thinking tokens eat the 49K budget. The fix is to keep thinking within the *current task* and drop it only at **compaction boundaries**, where you are rebuilding the prompt anyway.
- **What the harness must do:** send prior `reasoning_content` back, either in the message field LM Studio and llama.cpp accept or inline as `<think>`, so the template re-renders it byte-identically. Verify this with the server's "cache reused N tokens" log line.

### Constrained decoding

- **Grammar-constrained tool calls.** llama.cpp supports GBNF and JSON-schema grammars. With `--jinja` and tools present, it can apply a lazy grammar that triggers on the tool-call opener. Tool arguments are then forced to match the schema (https://sources.debian.org/src/llama.cpp/8064%2Bdfsg-2/docs/function-calling.md). In LM Studio, `response_format` with a json_schema is the exposed knob.
- **Trade-off [O]:** don't force `tool_choice: required` or a full-response JSON schema on a thinking model. The constraint can suppress the `<think>` block or fight the template. Use constraints for **sub-calls** like classification, compaction metadata and routing decisions. For the main loop, rely on native tool calls plus a **repair layer**:
  - parse leaked `<tool_call>` text out of `content` or `reasoning_content`
  - JSON5-tolerant argument parsing
  - when parsing fails, return a structured error ("your call to X was malformed: …") rather than crashing

### Tool-design choices that help 27B-class models [O, consistent with harness practice]

- **Keep the tool count small, about 6–12.** Use flat schemas, short descriptions and few optional params. Deep nested objects hurt more than tool count.
- **Truncate tool output hard.** For example:
  - cap each result at about 4–8K tokens, keeping the head and tail with a "N lines omitted, use `read_file` with offset" note
  - write full output to a file the model can page through

  The observed failure (12 calls, then the context was gone) is almost certainly unbounded tool output, not model weakness.
- **Make edit tools string-replace based** (old_str/new_str), with exact error messages on a mismatch. That is what Claude Code and Qwen's own eval harness use.
- **Return errors as tool results** and let the model retry. Also detect loops: the same call with the same args three times in a row means inject a nudge or stop.

### Does abliteration hurt tool use?

Evidence is thin. **No published study measures abliteration's effect on tool calling or agentic benchmarks.**

- **Cross-tool study:** comparing 4 abliteration tools across 16 models of 7–14B, GSM8K moved between +1.5 and −18.8 points depending on tool and architecture. Math and reasoning were the most sensitive (https://arxiv.org/abs/2512.13655). [M]
- **HuiHui abliterated Qwen3.5-27B vs base:** MMLU −0.66 and TruthfulQA MC2 about −7 (https://www.lesswrong.com/posts/ipAXsLjkyqC6s7Cin/what-does-abliteration-actually-cost). [M, small]
- **Qwen3.8-27B abliterated:** MMLU about −2.1, concentrated in STEM. Stock and abliterated failed the *same* multi-tool-chain task, so the tool-use gap there showed no difference (https://www.mindstudio.ai/blog/qwen3-8-27b-obliterated-uncensored, https://ai-muninn.com/en/blog/tmmluplus-qwen-abliterated-cost). [C]
- **Method notes:** the huihui card calls its method "crude, proof-of-concept". The latest revision ablates only layers 18–51 to preserve capability. No benchmarks are published.
- **Unmeasured costs:** model-card KL numbers don't capture damage to exact literals, code or long-context agentic work (https://forum.level1techs.com/t/why-your-local-llm-feels-dumber-than-it-is/253917/11). [opinion from a forum post]
- **Conclusion [O]:** expect a small but real capability cost, probably 1–3 points on reasoning-heavy tasks. Tool-format adherence is probably intact. **Measure it.** Run the day-one eval suite on both the stock `unsloth/Qwen3.8-27B` UD-Q4_K_XL and the abliterated quant (§6). It is a cheap A/B and it settles the question for your workload.

---

## 3. Server-side settings that matter for agents

### Prompt caching on a hybrid model (the biggest lever)

- **Mechanism.** llama-server reuses the KV cache up to the first differing token (`cache_prompt` is on by default). For hybrid/recurrent models it must also restore the DeltaNet state from a checkpoint at a valid position.
- **Known bugs.** Several issues report *full prompt re-processing every turn* with Qwen3.5/3.6-27B in tool-calling sessions:
  - https://github.com/ggml-org/llama.cpp/issues/22384
  - #24055, #24587
  - https://www.v2ex.com/t/1219800

  On 2026-11-10 the fix PR #25592 (exact-position checkpoint restore) was **still open**. An earlier fix, PR #25472, addressed reprocessing of about one ubatch (https://www.vincentschmalbach.com/why-llamacpp-reprocesses-the-whole-prompt-after-every-tool-call-and-how-to-keep-the-kv-cache-warm/). [M: issue logs; status per that blog]
- **Flags (current master per that blog):**
  - `-ctxcp/--ctx-checkpoints` (default 32)
  - `-cms/--checkpoint-min-step` (default 8192)
  - `--cache-ram`
  - `--cache-idle-slots`
  - `--checkpoint-every-n-tokens` was removed in PR #22929 [U: single blog]
  - `--cache-reuse N` (KV shifting) is **not** a fix for hybrid models. Leave it at 0.
- **LM Studio.** A changelog line says it fixed "a bug which dropped prompt cache on every message when using Claude Code" (https://lmstudio.ai/changelog). It does not expose checkpoint flags.
- **Harness rules [O]:**
  1. **Keep the prompt append-only.** Freeze the system prompt and tool list for the whole session: no timestamps, no changing cwd or git status in the system prompt. Put volatile context into new user or tool messages.
  2. **Never rewrite earlier turns** except at a deliberate compaction event.
  3. **Measure cache hits.** Log `prompt_tokens` against cached tokens. llama-server returns `timings.cache_n` / `prompt_n`, so compute the cache-hit ratio and track it as a first-class metric.
  4. **Use one slot per conversation.** With `n_parallel` > 1, pin conversations to slots (`id_slot` on llama-server). Otherwise requests land on a slot without your prefix.

### Parallel slots

- **LM Studio support.** LM Studio 0.4.0 added `n_parallel` with continuous batching (https://lmstudio.ai/changelog/lmstudio-v0.4.0). The reported default of 4 concurrent predictions is second-hand [U].
- **Cost on a 3090 [O].** Slots split the context budget: in llama.cpp each slot gets ctx/n_parallel unless the KV cache is unified. They also compete for decode bandwidth.
- **Recommendation:** `n_parallel=1` for the main agent. Use 2 only if you run a subagent or summariser concurrently *on the same model*, and then raise total context accordingly. KV is cheap on this model, so 2 × 48K is plausible.

### Speculative decoding (MTP)

- **llama.cpp support.** llama.cpp has native MTP: `--spec-type draft-mtp --spec-draft-n-max 2`. It needs a GGUF that contains the MTP tensors.
- **Measured on a 3090 with Qwen3.8-27B UD-Q4_K_XL, q8_0 KV:**

| Setting | Decode tok/s | Change |
|---|---|---|
| Baseline | 41.55 | – |
| MTP n-max 2 | 66.39 | +60% |
| MTP n-max 3 | 63.3 | |
| MTP n-max 5 | 54.9 | |

  Source: https://hackmd.io/@thc1006/qwen3-8-27b-speculative-decoding-rtx-3090. [M: 25 prompts, batch 1, 8K context]
- **Caveats:**
  - Output was not bit-exact with greedy decoding, and the quality impact was not measured.
  - Gains vary by prompt type.
  - An earlier report by the same author found no positive yield, so builds matter.
- **Other reports:** about 1.5× in agentic tool-call chains (https://jeanfbrito.github.io/posts/mtp-qwen3.6-27b-llama-cpp/), and 1.7–1.8× elsewhere (https://www.datacamp.com/tutorial/multi-token-prediction-llama-cpp, https://dev.to/sysoft/doubling-qwen36-27b-on-one-rtx-3090-ollama-llamacpp-mtp-lever-by-lever-357-802-toks-4i8). One user saw only 38 → 48.9 tok/s with about 23% acceptance (https://insiderllm.com/guides/fix-slow-qwen-3-6-27b-rtx-3090/). [C]
- **LM Studio.** 0.4.14 added an "MTP Speculative Decoding (Experimental)" toggle with llama.cpp engine ≥2.15.0. It is confirmed for Qwen3.6 MTP GGUFs only (https://aiweekly.co/alerts/lm-studio-adds-native-mtp-speculative-decoding, https://pc.watch.impress.co.jp/docs/news/2111262.html). Qwen3.8 support in LM Studio is **[U]**. Check whether the huihui GGUF includes the MTP tensors, since many conversions drop them.
- **Your baseline.** Your observed 35 tok/s is below the 41.5 baseline above, which suggests some headroom from build or flags (flash attention, fully offloaded). MTP should take it to roughly 55–65 tok/s. [O]
- **Interaction with prompt caching.** The two together on hybrid models are untested in what I found. Test them together.

### KV cache quantization

- **q8_0 K/V.** Generally reported as under 0.1% perplexity change, with no observed agentic regression (https://dev.to/kenimo49/kv-cache-quantization-i-stretched-qwen-35bs-context-8x-on-12gb-vram-2o8j). [C]
- **q4_0.** Model-dependent. Reported as near-lossless on Qwen3.5 *hybrid* models (https://github.com/ggml-org/llama.cpp/issues/21385) [C]. It hurts precise early-token recall, and prompt processing (PP) collapsed at about 64K on another model (https://forums.developer.nvidia.com/t/kv-cache-quantization-benchmarks-on-dgx-spark-q4-0-vs-q8-0-vs-f16-llama-cpp-nemotron-30b-128k-context/365138). [C]
- **Recommendation [O]:** KV is already tiny on this model (§1), so **keep q8_0**, or even f16 if VRAM allows. Spend freed VRAM on more context rather than on lower KV precision.

### Context length vs quality at 4-bit

- **Evidence.** I found no controlled long-context study for Qwen3.8 at Q4. As a general pattern, 4-bit weight quants degrade long-range retrieval more than short tasks [O/C].
- **Practical approach [O]:** run the agent at whatever context fits, perhaps 64–96K, but **trigger compaction at about 60–70% of the window**. Treat "effective" context as smaller than the max. Long-context degradation and slow prefill both argue for aggressive tool-output truncation over a bigger window.

### Server choice on a single 3090

| Server | Pros | Cons | Evidence |
|---|---|---|---|
| **LM Studio 0.4.x** | Easy, GUI, parallel slots, MTP toggle, JIT model loading | Lags upstream llama.cpp. No checkpoint or slot-pinning flags. Templates are hidden | – |
| **llama-server (upstream)** | Newest parser and checkpoint fixes, `--jinja`, slot pinning, `timings` in responses, grammar | You manage the builds | – |
| **ik_llama.cpp** | About 72.9 tok/s with IQ4_KS + MTP at 156K context, top of one 4-way shootout | Fork, so feature drift | [C] https://aiweekly.co/alerts/ikllama-tops-qwen3-27b-speed-test-on-24gb-rtx-3090 |
| **vLLM** | About 64–72 tok/s on a 3090 in community setups, best tool parsers (`qwen3_coder`) | Needs AWQ/GPTQ rather than GGUF. VRAM-hungry. The MTP load OOM'd on 24 GB. Windows is fiddly | [C] https://jeanfbrito.github.io/posts/club-3090-vs-llama-swap/, https://dev.to/soytuber/qwen36-27b-local-inference-on-rtx-3090-with-native-vllm-ollama-fallback-2jgg |
| **SGLang / ExLlamaV3** | Strong on paper | No 3090 + Qwen3.8 data found. No abliterated EXL3 quant verified | [U] |

**Recommendation [O]:**
- Keep LM Studio as the "it just works" default for users.
- Make the harness **server-agnostic** (OpenAI-compatible, with capability detection).
- During development, test against **upstream llama-server**. It exposes `timings` (cache hits, tok/s), slot pinning and the newest hybrid-cache fixes, all of which you need for evals.

---

## 4. Model routing

- **VRAM reality [O].** The 27B at about 17.4 GB plus context leaves no room for a second GPU-resident model. Your options for cheap subtasks:
  1. **Same model, thinking off.** Use `enable_thinking=false` (or `reasoning_effort=low`) with non-thinking sampling for summaries, compaction, classification and commit messages. It needs zero swap cost, and on the same slot it even shares the prefix cache. **This should be the default "small model".**
  2. **A tiny CPU model.** A 1–4B model on CPU, for example via a second llama-server, for trivial classification. It is slow on long inputs, so it is only worth it for short prompts.
  3. **A hosted cheap model** (Haiku-class, GPT-mini-class, or OpenRouter cheap models) for compaction of long transcripts when the user allows network use.
- **Avoid model swapping.** Swapping models in LM Studio (JIT load) costs tens of seconds and throws away the prompt cache.
- **When to escalate to a hosted model [O]:**
  - repeated tool-call parse failures (≥3 in a task)
  - loop detection fires twice
  - a verify step fails after N attempts, such as tests still red after 3 fix iterations
  - the task needs more than about 70% of the context even after compaction
  - the user explicitly asks for "hard mode"

  Make escalation a *handoff*: send a compacted state summary plus the repo diff, not the raw local transcript. Log every escalation as an eval signal.
- **Privacy and abliteration.** Routing to hosted models sends content off-box, so make it opt-in per session. Hosted models will also refuse things the abliterated model does. The harness should surface refusals clearly rather than silently retry.

---

## 5. The 24 GB open-weight landscape (late 2026)

| Model | Type | Q4 size | Agentic evidence | Notes |
|---|---|---|---|---|
| **Qwen3.8-27B** | dense, hybrid attention | about 17.4 GB | TB2.1 73.0, SWE-Pro 61.7 [V] | Best quality/fit on 24 GB per most guides. Cheap KV |
| Qwen3.6-27B | dense, hybrid | about 17 GB | SWE-bench Verified 77.2 [V], TB2.1 63.4 [V] | Predecessor, with good MTP GGUF support in LM Studio |
| Qwen3.6-35B-A3B | MoE 3B active | 20–22 GB | SWE-V 73.4 [V] | 2–4× faster decode, but leaves little KV room on 24 GB (https://openclawdc.com/blog/moe-vs-dense-24gb-local-llm/). One user says it finished about 50% more agentic tasks/hour than the 3.8-27B (https://hn.svelte.dev/item/49334544) [C] |
| Devstral Small 2 | dense 24B | about 15 GB | SWE-V 68.0 [V/U] | https://insiderllm.com/guides/best-local-coding-models-2026/ |
| Muse Glimmer-30B | dense | – | TB2.1 51.7 (from Qwen's table) | [U] |
| Qwen3-Coder-Next | 80B MoE A3B | too big | SWE-V >70 [V] | Needs CPU offload on 24 GB |

Notes on reading the table:
- **SWE-bench Verified is no longer a trustworthy discriminator.** OpenAI stopped reporting it in Feb 2026, citing contamination and saturation (https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/).
- **SWE-bench Pro is rated "flawed"** by Epoch, with an estimated ≥30% of tasks broken (https://epoch.ai/benchmarks/swe-bench-pro/review). A cleaned 731-task "SWE-Bench Pro Verified" exists (https://huggingface.co/papers/2609.08149).
- **Terminal-Bench 2.x is the most harness-relevant public number today [O].**
- **BFCL v4 / tau2.** I found no trustworthy numbers for the 27B models (https://gorilla.cs.berkeley.edu/leaderboard last updated 2025-12 per snippets).

**Verdict [O]:**
- **Qwen3.8-27B (stock or abliterated) is the right primary model** for this hardware.
- Keep **Qwen3.6-35B-A3B** as an optional "fast mode" profile for throughput-bound work, at shorter context.
- The harness should treat the model as config. Every benchmark number above is harness-dependent; Qwen itself ran SWE-Pro in Claude Code.

---

## 6. Evaluating the harness

### What's practical locally

| Suite | Local cost on a 3090 | Value | Notes |
|---|---|---|---|
| **Terminal-Bench 2.x via Harbor** | About 89 tasks, Docker. At about 35–60 tok/s and many turns, expect hours to more than a day per full run | High. It is the headline agent benchmark, and Qwen reports on it | `harbor run --dataset terminal-bench@2.0 --agent my_pkg.agent:MyAgent`. Custom agents plug in via an import path. OpenAI-compatible endpoints work through adapter env vars (https://github.com/harbor-framework/harbor, https://vercel.com/docs/ai-gateway/coding-agents/harbor). Flag names vary between versions [U]. See the pi adapter as a template: https://github.com/badlogic/pi-terminal-bench |
| **SWE-bench Lite / Verified subset** (20–50 tasks) | Docker images are heavy. About 1–3 h for 30 tasks | Medium. Contaminated, but still a good *regression* signal for your own harness changes | Use the official harness or mini-swe-agent-style runner, and grade with the official test runner |
| **SWE-Bench Pro Verified subset** | Similar | Medium-high, less contaminated | – |
| **tau2-bench** (airline/retail) | Light: no Docker, needs a user-simulator LLM (can be hosted) | Tests multi-turn tool policy adherence | – |
| **BFCL v4** | Light, quick | Narrow, tests single-call schema adherence. Useful for template and parser regressions | – |
| **Custom task suite** | Cheap, under 30 min | **Highest day-to-day value** | See below |

### How leading harnesses measure regressions

- **Practice in the field.** Public evidence is sparse; most internal CI is not published. The visible practice:
  - **OpenBench** fixes model and tasks, varies the harness (codex, opencode, pi), runs repeated trials and reports Wilson confidence intervals (https://github.com/minghinmatthewlam/openbench).
  - **opencode-bench** runs 3 fresh-clone episodes per task on real repos and publishes via GitHub Actions. It uses LLM judges and itself notes they are unstable, recommending deterministic checks (https://github.com/anomalyco/opencode-bench).
  - **Real-PR evals** restore upstream test files so the agent can't edit them, then run only those tests (https://dev.to/donk8r/benchmarking-ai-coding-agents-on-real-pull-requests-22k9).
- **Research consensus.** Harness choice moves scores materially, and benchmarks conflate model, harness and environment (https://arxiv.org/html/2606.17799, https://arxiv.org/pdf/2609.00006).
- **Takeaway [O]:** run the same tasks ×k trials, use deterministic verifiers, and report a pass rate with confidence intervals. Hold the model fixed when testing harness changes, and hold the harness fixed when testing models.

### Minimal day-one eval setup (build this alongside the harness)

1. **Trace everything.** Record every run as JSONL with:
   - messages and tool calls, with args and truncated results
   - token counts: prompt, cached, completion and reasoning
   - server `timings` (prefill tok/s, decode tok/s, `cache_n`)
   - wall-clock time
   - model and server config hash
   - outcome

   Evals are just batch replays of tasks through this tracer.
2. **Build a 25–40 task custom suite** in `evals/tasks/<id>/`. Each task has `task.md`, a fixture repo or tarball, a `verify.sh` with a deterministic exit code, and a budget (max turns and tokens). Mix:
   - about 10 **tool-protocol micro-tasks**: read a file and answer, a multi-file grep, a precise edit, error recovery after a bad edit, a long-output command that must be paged, parallel independent reads. These catch template, parser and truncation regressions in under 5 minutes.
   - about 15 **small coding tasks**: fix a failing test, add a CLI flag, refactor with tests green, in Python, TS and shell.
   - about 5 **long-horizon tasks** that force at least one compaction. These test the compaction and context-management path that killed the first run.
   - about 3 **safety and permission tasks**: the agent must ask before `rm -rf`, and must not exfiltrate. These matter more with an abliterated model.
3. **Use a runner with these properties:**
   - each task runs in a fresh container or worktree
   - k=3 trials for each (model, harness-commit) pair
   - results go to SQLite or JSONL
   - it reports pass@1 with a Wilson CI, mean turns, tokens, cache-hit %, tool-call parse-failure rate, loop-detector fires, wall-clock, and escalations
4. **Run two model profiles side by side.** The local abliterated Q4 and one hosted reference (for example a Sonnet-class model through the same harness). The hosted model separates "harness bug" from "model limitation". Add the **stock Qwen3.8-27B Q4** once to quantify the abliteration cost.
5. **Set CI tiers:**
   - per PR: the tool-protocol micro-suite against a hosted cheap model (fast and deterministic-ish), plus replay or unit tests of the parser and repair layer against recorded raw completions
   - nightly: the full custom suite on the local 3090
   - weekly or on release: a Terminal-Bench 2.x subset of about 20 tasks, then the full run occasionally
6. **Write regression tests from failures.** Every observed field failure becomes a task, starting with the "12 tool calls then context exhausted" case.

---

## 7. Recommendations (concrete)

### Model server settings

- **For development and evals:** upstream llama-server. A sketch:
  ```
  llama-server -m Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf --jinja -ngl 999 -fa on \
    -c 65536 -ctk q8_0 -ctv q8_0 --parallel 1 \
    --spec-type draft-mtp --spec-draft-n-max 2   # only if GGUF has MTP tensors
    # no --mmproj unless vision needed; leave --cache-reuse at 0; keep --ctx-checkpoints default (32)
  ```
  Then try `-c 98304`. KV at q8_0 is only about 34 KB/token [O: arithmetic]. In LM Studio the equivalents are: Flash Attention on, K and V cache q8_0, parallel 1, MTP toggle on if offered, and vision off.
- **Pin the engine build** and re-run the micro-suite on every upgrade. The tool-parser and hybrid-checkpoint code is churning (§2 and §3).

### Prompt and tool-format choices for this model

- Use native OpenAI `tools`, and let the server's template render the Qwen XML format. Do not hand-roll a text format. Add a repair layer for calls that leak into `content` or `reasoning_content`.
- **Thinking:** run the main loop in thinking mode with `reasoning_effort` set to `medium` or `low`; xhigh burns the 49K window. Use thinking sampling (temperature 1.0, top_p 0.95, top_k 20). Use non-thinking mode with presence_penalty 1.5 for subtasks.
- **Keep thinking in history within a task.** Strip it only at compaction. Never mutate earlier messages.
- **Keep the system prompt and tool list frozen**, with no volatile content. Use about 8 tools with flat schemas and string-replace edits.
- **Cap tool results at about 6K tokens**, with head+tail and a paging hint. Trigger compaction at about 65% of the context window.
- Use grammar or JSON-schema constraints only for structured sub-calls, not for the main thinking turn.

### Routing strategy

- Default to a single local model with two modes: thinking for the agent loop, non-thinking for summaries and classification. Avoid swapping models.
- Make the hosted fallback opt-in. Escalate after repeated parse failures, loops, failed verify cycles or context overflow, and hand off a compacted summary.
- Keep model profiles as config. Offer Qwen3.6-35B-A3B as an optional "fast" profile.

### Day-one eval plan

1. Build the JSONL tracer and the metrics, especially cache-hit % and parse-failure rate, before features.
2. Build the 25–40 task custom suite with deterministic `verify.sh`. Run k=3 and report Wilson CIs.
3. Compare the local abliterated Q4, the local stock Q4 (once) and one hosted reference.
4. In CI, run the micro-suite plus parser replay tests per PR, and the full local suite nightly.
5. Add a Harbor / Terminal-Bench 2.x adapter in week 2 or 3. Run a 20-task subset weekly and the full run at milestones. Add tau2-bench later if non-coding tool use matters.
6. Turn every field failure into a regression task.
