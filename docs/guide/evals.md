# Evals

ATROX ships its own evaluation suites and an adapter for Terminal-Bench, so a change
to the prompt, the tools or the loop can be measured instead of guessed. The suites,
the task format and how to write a task are in
[evals/README.md](../../evals/README.md); this page is how to run them.

Evals run from a checkout (the tasks live in `evals/tasks/`), need Docker, and run
against the configured model.

## `atrox eval`

```bash
uv run atrox eval run --suite protocol --repeat 3          # one suite, three runs per task
uv run atrox eval run --tasks grep-glob,coding-small/add-cli-flag --out results/try-1
uv run atrox eval report results/try-1                     # the summary table again (--json)
uv run atrox eval compare results/before results/after     # task by task
uv run atrox eval run --out results/try-1 --resume         # make the missing runs
uv run atrox eval run --replay --suite protocol            # no model, no Docker: tests the runner
```

Each run gets a fresh workspace and its own sandbox container, both removed
afterwards. Runs use an **empty ATROX home** under `--out`, so your config, skills,
MCP servers and memory do not affect the results; settings come from flags and
`ATROX_*` variables. `--eval-home DIR` evaluates a prepared setup instead. Keep
`--parallel 1` (the default) against a model server with one slot.

The summary gives, per task, suite and overall: passes over judged runs, the pass
rate with a Wilson 95% interval, and medians of steps, tokens and time. A run the
infrastructure kept from being judged (the model server went away, the sandbox
broke) is an `infra_error`: it is not an attempt and is left out of every rate.
`eval compare` uses Fisher's exact test per task and a sign test over tasks, and says
`insufficient samples` when the counts cannot show a difference (3 runs against 3
never can: use at least 4, better 10).

Exit code of `eval run`: 0 if every run passed, 1 otherwise, 2 for a usage error;
`--no-fail` makes failed runs not count.

### Suites

| Suite | Tasks | What it checks |
|---|---|---|
| `protocol` | 10 | each tool and failure path once |
| `coding-small` | 5 | small fixes and features in tiny Python and Node.js projects, judged by hidden tests |
| `long-horizon` | 5 | work sized to exceed one 49K window: compaction, masking, retention of facts (10 to 45 minutes per task on a local 27B model) |
| `reasoning` | 1 | a task that tempts a thinking model to reason instead of act |

### Reference numbers

Measured with a Qwen3.8 27B model (abliterated, Q4) in LM Studio on a single 24 GB
GPU, default configuration (`thinking = low`), Docker sandbox, `--parallel 1`:

| Suite | Result | 95% CI (Wilson) |
|---|---|---|
| `protocol` + `coding-small`, `--repeat 3` | 45/45 | 92–100% |
| `long-horizon`, `--repeat 2` (with the context fixes of #86) | 6/10 | 31–83% |

The 45/45 combines two context sizes: 39 runs at a 32,768-token context, and 6 re-runs
at 49,152 for two tasks that were changed after review. The first two suites pass
every time at this model size, so they are a regression net, not a score.

The long-horizon suite was measured at a 49,152-token context. Two runs of
earlier code passed 8/10 and 6/10, so at n = 10 the pass rate cannot tell the
versions apart. What changed is how runs
end. Before #86, compactions failed (11 failed, 10 succeeded), the turn stopped
compacting in 4 runs and 3 runs ended with `context_overflow`. After it, none of the
11 compactions failed, 3 summaries were repaired, and no request was refused as too
long. Per task after #86: `triage-scenarios` 2/2, `weather-pipeline` 2/2,
`release-chain` 1/2, `service-audit` 1/2, and `ledger-migration` 0/2. Both
`ledger-migration` runs hit the time limit, re-reading its eight large modules after
each compaction.

## Terminal-Bench

[Terminal-Bench](https://www.tbench.ai) runs on [Harbor](https://github.com/harbor-framework/harbor);
ATROX plugs in as a Harbor agent. It needs the `tbench` extra (Python 3.12+) and
Docker:

```bash
uv sync --extra tbench                 # in a checkout; or: uv tool install 'atrox[tbench]'
uv run atrox eval tbench --list        # the weekly subset and the equivalent harbor command
uv run atrox eval tbench --subset 5    # the first 5 tasks of the weekly subset
uv run atrox eval tbench               # the weekly 20-task subset
uv run atrox eval tbench --tasks fix-git --timeout-multiplier 2
```

The default dataset is Terminal-Bench 2.1 (`terminal-bench/terminal-bench-2-1@6`);
any Harbor registry dataset works with `--dataset name@version`. The weekly subset is
a fixed, hash-ordered list of 20 task names. ATROX runs on the host and acts in each
task's container; the user config is not read. Approvals are answered by a dedicated
responder that **denies** everything a built-in always-ask rule stops (pushes, HTTP
writes, secrets ...), and nothing is installed into the task image. The result is in
Harbor's job directory, with ATROX's `summary.md`.

First measured result, same local model and server, 5-task subset, default timeouts:
**2/5 passed (40%, 95% CI 12–77%)**, no infrastructure errors. The single-slot server
was shared with another agent's eval runs during the run. Four of the five trials ran
into the task's agent timeout at about 36 tokens/s (one of the two passes got its
reward although it had run into the timeout); a local model probably
needs `--timeout-multiplier` 2–3 to be comparable with hosted runs (leaderboard
submissions must keep 1.0). Five tasks are far too few for a stable figure.
