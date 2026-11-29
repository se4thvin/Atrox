# Local models

ATROX is built for a local model on one consumer GPU. Its reference setup is a Qwen3.x
27B model at Q4 on a 24 GB card with a 49,152-token context, which decodes at about
36–38 tokens/s there. Most of the harness's design (append-only history, rare batched
compaction, deferred tools) exists to keep the model server's prompt cache warm, so
a few server settings matter a lot.

## What ATROX needs from the server

- **One slot.** ATROX sends one request at a time and relies on the server reusing
  the cached prompt from the previous request. With several parallel slots, llama.cpp
  splits the context between them and requests can land in a cold slot.
- **A context of 32K tokens or more**, 49K recommended. ATROX reads the loaded
  context from the server where it can and lowers its budget to it (with a warning);
  it never raises it on its own. If you load the model with more, set
  `context.window_tokens` to match:

  ```toml
  [context]
  window_tokens = 65536
  ```

- **Quantised KV cache (q8_0)**: halves the cache's memory at a negligible quality
  cost, so a larger context fits next to the weights.
- **The model stays loaded.** A goal can sleep for hours; a server that unloads idle
  models makes the next request reload it (or fail).
- **Native tool calls.** The server must apply the model's chat template with tools
  (llama-server `--jinja`; LM Studio does this by itself). Calls that leak into the
  text or the reasoning anyway are parsed and repaired by ATROX.

## LM Studio

In the model's load settings:

| Setting | Value | Why |
|---|---|---|
| Context Length | 49152 (at least 32768) | the budget ATROX plans for |
| GPU Offload | all layers | speed |
| Flash Attention | on | needed for a quantised V cache |
| K Cache Quantization Type / V Cache Quantization Type | `Q8_0` | memory for context |
| Parallel requests (*Max Concurrent Predictions* in recent versions) | 1 | one warm slot |

and in the server settings, either load the model yourself rather than on first
request, or turn off *Auto unload unused JIT loaded models* (or raise its idle TTL),
so the model is not unloaded while a goal sleeps. From the command line:

```bash
lms load <model> --context-length 49152 --gpu max
lms server start
```

LM Studio reports no cached-token counts, so ATROX's cache figures read 0 there; to
measure prompt-cache reuse, use llama-server.

## llama-server

```bash
llama-server -m model.gguf --jinja -fa on -c 49152 \
  -ctk q8_0 -ctv q8_0 --parallel 1 --cache-reuse 0 -ngl 99 --port 8080
```

| Flag | Why |
|---|---|
| `--jinja` | use the model's own chat template, which renders the tool definitions |
| `-fa on` | flash attention; required for the quantised V cache |
| `-c 49152` | the context (with one slot, all of it is that slot's) |
| `-ctk q8_0 -ctv q8_0` | quantised KV cache |
| `--parallel 1` | one slot, so every request reuses the previous prompt |
| `--cache-reuse 0` | plain prefix reuse only, which is what an append-only history needs |
| `-ngl 99` | all layers on the GPU |

Then `base_url = "http://localhost:8080/v1"` in `[provider]`. llama-server reports
cached tokens and timings per request; ATROX's tracer records them, and the TUI's
status line shows the cache figures.

## Model profiles

`provider.profile = "auto"` picks a profile from the model id. The `qwen3` profile
(any id matching `qwen3`, `qwen-3`, `qwen3.8` ...) sets the model card's sampling,
keeps reasoning in history within a task, parses calls leaked in Qwen XML, Hermes or
JSON form, and bounds runaway reasoning in a single response (an `8192`-token or
300-second budget, then a retry with thinking off). Claude models get one of the
`claude` profiles (chosen by model generation). Every other model gets the generic
profile: server-default sampling and reasoning stripped from history. `/model` in the
TUI shows the active profile.

Thinking effort for the loop is `engine.thinking` (`low` by default; `off`,
`medium`, `high`, or `default` for the server's own). Lower effort is faster; on the
reference model about half the output tokens are reasoning even at `low`.

## Settings worth knowing

| Setting | Default | When to change it |
|---|---|---|
| `context.window_tokens` | 49152 | match the loaded context |
| `context.tool_output_cap_tokens` | 2000 | larger windows can afford more per tool result |
| `provider.timeouts.read_s` | 300 | raise on slow hardware: it covers prompt processing before the first token |
| `engine.max_steps` | 100 | model requests per turn |
| `engine.reasoning_budget_tokens` | from the profile | lower to stop long deliberation sooner |

All of them: [configuration reference](config-reference.md).

## Hosted models

Hosted models are a first-class option, not a fallback:

```bash
atrox --provider anthropic --model claude-haiku-5-5        # needs ANTHROPIC_API_KEY
```

```toml
[provider]                              # any OpenAI-compatible service
base_url = "https://api.openai.com/v1"
api_key_env = "OPENAI_API_KEY"          # the variable's name, never the key
model = "<model id>"
```

The Anthropic provider uses prompt caching (`provider.prompt_caching`). ATROX's
tuning and measurements are done on local models; on other OpenAI-compatible
services, tool calling depends on the service's implementation.
