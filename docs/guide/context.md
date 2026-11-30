# Context management

A local model has a small context window (49,152 tokens by default), and a long task
fills it. ATROX keeps a turn going in three tiers, cheapest first. Each tier is
designed to change as little of the prompt as it can, because every change makes a
local server read the whole prompt again. The design and its numbers are in
[DESIGN.md section 6](../DESIGN.md#6-context-management-02-06); this page covers
what you see and what you can tune.

## What happens

1. **Every tool result is capped** before it enters the history: ANSI codes and
   progress-bar redraws are stripped, and output over `context.tool_output_cap_tokens`
   (2,000) keeps its head and tail plus a footer saying where the full output is
   saved (`.agent/logs/out/` in the project) and how to page through it.
2. **Old tool results are masked** in one batch when the history reaches
   `context.mask_threshold` (half of its budget), but only if that frees enough to be
   worth a prompt re-read, and never within `mask_min_interval_requests` (10)
   requests of the last masking or compaction. A masked result becomes a one-line
   stub that keeps the gist: for a `read`, the lines shown and an outline (classes,
   functions, headings with line numbers); for a command, its exit code and key lines
   (failed tests, the test summary, error lines), and the path of the saved output.
   The most recent results are never masked.
3. **The history is compacted** when it reaches `context.compact_threshold` (80 %),
   when you type `/compact`, or when the server says the prompt is too long. The model
   writes a handoff summary, and the history is rebuilt from:
   - the original task and your later messages (up to `user_messages_max_tokens`);
   - the summary, under fixed headings: Goal, Done, Current state, Decisions,
     Errors & dead ends, Next steps, Key references, File findings (one line per file
     read: what it is for and what in it matters, so it need not be read again);
   - facts the harness tracks itself, because summaries lose them: files changed,
     files already inspected (one entry per file with every range seen and an
     outline, so the model can read only the lines it still needs), packages
     installed, the todo list, and saved outputs;
   - the most recent turns, word for word, until the history reaches
     `compact_rebuild_target` (42 % of the history budget, about 15K tokens of a 49K
     window), and at least `compact_keep_recent_tokens`.

   Before compacting, the memory handoff `.agent/progress.md` is updated
   ([Memory](memory.md)). A later compaction asks the model to update the summary
   rather than write a new one.

**No request is sent that does not fit.** Before every request (the turn's own, the
summary request, the handoff update) ATROX checks that the prompt, its output limit
and a small margin (`context.prompt_margin_fraction`, 2 % of the window) fit the
window. ATROX has no tokenizer, so the prompt size is an estimate. It is scaled by
how far recent estimates fell short of the server's own counts. If the summary
request would not fit, the model is shown a reduced history to summarise (old
results masked and, if needed, the oldest turns left out).

## What you see

| Where | Masking | Compaction |
|---|---|---|
| Terminal UI | a notice: `masked 12 old tool results: 31.2k → 19.8k tokens` | `compacting the conversation (...)`, updated while the summary is written, then `compacted: 38.1k → 14.6k tokens in 52.0s`, or `compaction failed: ...` |
| `atrox -p --format text` | - | `compacting the context (38,100 tokens)` and `compacted: 38,100 -> 14,600 tokens` on standard error |
| Events ([PROTOCOL.md](../PROTOCOL.md)) | `context.mask_applied` | `context.compaction_started`, `context.compaction_progress`, `context.compaction_completed`, `context.compaction_failed` |

The TUI's status line shows how full the context is (`ctx` and a gauge with the
compaction mark; it turns to the warning colour near the mark). `/model` shows the
window and the threshold at which compaction starts.

Warnings and errors worth knowing:

- `context.summary_repaired` (warning): the summary lost one or more of its last,
  optional sections, usually because it hit the output limit. They were taken over
  from the previous summary or marked as not written, and the compaction succeeded.
  A summary that misses Goal, Done or Current state, or a section in the middle,
  still fails.
- `context.length_exceeded` (error): the server refused the prompt as too long, or
  ATROX refused to send a history over the limit. ATROX compacts and tries again. If
  that is impossible, the turn ends with `context_overflow`.
- `context.compaction_stopped` (error): two compactions failed in a row. ATROX stops
  compacting on its own, except when the context is really full, and the turn may
  then run out of context. See [troubleshooting](troubleshooting.md#common-problems).

## Tuning

The defaults are tuned for a 27B model with a 49K window. Most of them are fractions
of the history budget or scale with the window, so on another window size the one key
to set is usually `context.window_tokens`, which must match the context the model is
loaded with ([Local models](local-models.md)). If the model is loaded with less, ATROX
uses the loaded size and says so (`context.window_lowered`).

| Key | Default | Change it when |
|---|---|---|
| `context.window_tokens` | 49152 | always set it to the loaded context |
| `context.output_reserve` | 6000 | the model's answers (with reasoning) need more room |
| `context.tool_output_cap_tokens` | 2000 | a larger window can afford more per tool result |
| `context.mask_threshold`, `context.compact_threshold` | 0.5, 0.8 | you want masking or compaction earlier or later |
| `context.mask_min_interval_requests` | 10 | masking happens too often for your server's prompt reads |
| `context.compact_rebuild_target` | 0.42 | a compaction should leave more (fewer re-reads) or less (fewer compactions) of the recent work |
| `context.compact_keep_recent_tokens` | 6000 | the least of the recent work that must survive a compaction word for word |
| `context.summary_max_tokens` | unset | summaries are cut short: unset, it comes from the model profile (3,000 for Qwen3.x) or from the window |
| `context.prompt_margin_fraction` | 0.02 | the server still refuses prompts as too long |

Every key, with its limits, is in the
[configuration reference](config-reference.md#context). These are ordinary settings,
so a project's `.atrox/config.toml` can set them too.

For work that spans hours, a [goal](goals.md) avoids the problem: each of its
sessions starts from a fresh context built from the goal, the handoff and the todo
list.
