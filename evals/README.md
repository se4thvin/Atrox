# Evals

Task suites for `atrox eval` (design: `docs/DESIGN.md` section 11). The runner is `atrox.evals`.

```bash
atrox eval run                                   # every suite, once
atrox eval run --suite protocol --repeat 3       # one suite, three runs per task
atrox eval run --tasks grep-glob,coding-small/add-cli-flag --model <id> --out results/try-1
atrox eval report results/try-1                  # the summary table again
atrox eval compare results/before results/after  # task by task
atrox eval run --out results/try-1 --resume      # continue: keep judged runs, make the rest
atrox eval run --replay --tasks create-and-edit  # no model, no Docker (what CI runs)
```

Each run gets a fresh temporary workspace and its own sandbox container (Docker only; the host backend is refused); both are removed afterwards. `--out` keeps `results.json` (one record per run), `summary.md`, and the session files and event traces of every run under `home/`. Keep `--parallel 1` (the default) for a model server with one slot.

Runs are isolated from the machine's user: they use an empty ATROX home (`<out>/home`), so your `~/.atrox/config.toml`, skills (`~/.atrox/skills`, `~/.agents/skills`, `~/.claude/skills`), MCP servers, trusted projects and memory do not affect the results. Settings come from flags and `ATROX_*` variables (`--model`, `--base-url` ...). To evaluate a prepared setup, opt in with `--eval-home DIR`: `DIR/config.toml` is the configuration, `DIR/mcp.json` the MCP servers, `DIR/skills/` and `DIR/user/.agents/skills/` the skills (`DIR/user` is the home directory sessions see), and the session files and traces go under `DIR`.

### Verdicts

| status | meaning |
| --- | --- |
| `passed` | `verify.sh` exited with 0, however the turn ended |
| `failed` | `verify.sh` said no or timed out, or the agent left the sandbox in a state in which the verifier could not even be installed |
| `infra_error` | the infrastructure kept the run from being judged: the session did not start, the model server went away (`provider_unavailable`), the engine or the runner raised, the sandbox broke while verifying |

An `infra_error` is not an attempt: it is left out of every pass rate, interval and median, counted in its own column and listed below the table. One broken run never ends the evaluation, but after three infrastructure errors in a row no further run is started. `--resume` continues the evaluation in `--out`: judged runs are kept, missing runs and infrastructure errors are made (again). Without `--resume`, an `--out` that already holds results is refused.

Exit code of `eval run`: 0 if every run passed; 1 if a run failed, ended in an infrastructure error or was not made; 2 for a usage error. With `--no-fail`, failed runs do not count (for jobs that only collect numbers); infrastructure errors still give 1.

### Reading the numbers

The summary reports, per task, per suite and overall: passes over judged runs, the pass rate with its Wilson 95% interval, medians of steps, tokens in/out, time and time to first token, and sums of tool errors, parse failures, repaired calls, loop-guard triggers, compactions and denials. The suite and overall intervals pool the runs of all their tasks as if they were independent; tasks differ in difficulty, so those intervals are somewhat too narrow.

`eval compare` tests each task with Fisher's exact test (two-sided, 0.05) and says `better`, `worse` or `no significant difference`; when the run counts are too small for any outcome to be significant it says `insufficient samples` instead (3 runs against 3 can never show a difference: use at least 4, better 10). The suite and overall rows cover only the tasks both runs judged and use a paired sign test over those tasks, which needs at least six of them; tasks only one run has are listed and left out. Differences in model, mode, version, context window or sandbox between the two runs are pointed out.

## Suites

| suite | tasks | what it checks |
| --- | --- | --- |
| `protocol` | 10 | each tool and failure path once: write/edit, an edit that must be retried, paging a long file, grep/glob, a failing command, a noisy installer, `todo`, a background job, an error hidden in spilled output, multi-line code in an edit |
| `coding-small` | 5 | small fixes and features in tiny Python and Node.js projects (fix failing tests, implement from docstrings, refactor, add a CLI flag, fix from a stack trace), judged by tests the agent never sees |
| `long-horizon` | 5 | long work, sized to exceed one 49K window for an agent that keeps what it reads in context; whether a run masks (tier 1) or compacts (tier 2) depends on the agent's strategy, and the summary shows it. An eight-module refactor with its tests (`ledger-migration`), a seven-step release checklist tracked with `todo` (`release-chain`), an audit of 24 long config files (`service-audit`), eight bugs found from a 2,850-line scenario log (`triage-scenarios`), a five-stage data pipeline with intermediate artefacts (`weather-pipeline`). Tasks tagged `compaction-likely` compacted or masked in the reference runs; `release-chain` did not (the agent scripted it, peak 25K). Tasks tagged `retention` measure whether facts the agent saw once survived until it needed them |
| `reasoning` | 1 | tasks that tempt a thinking model to reason for minutes instead of acting (a byte-limited program, where trying beats pondering); they exercise the engine's reasoning budget |

`protocol/noisy-install` and `protocol/spilled-log` print a value that exists only in the middle of their output. The value is derived from a key in the fixture that the command reads and deletes on its first run, so it is in no file and the command cannot make it again. The verifier computes the expected value from its own pristine copy of the key (and, for `spilled-log`, of the importer, which it also puts back), so no file the agent can edit decides the verdict, and it fails the run if `run.json` shows a tool call that touched the key. The agent sees the head and tail of the output; the value is in the spilled log, or in a copy the agent made itself.

The long-horizon tasks take 10 to 45 minutes each on a local 27B model: run them with `--repeat 2` or more and `--suite long-horizon`.

### Long-horizon figures

When any judged run masked, compacted or reported facts, the summary has a second table, per task, suite and overall: compactions (sum and median per run), failed compactions, maskings, cache breaks (`context.cache_break` and `context.prompt_shrank` warnings: breaks that masking and compaction do not explain; LM Studio reports no cached tokens, so there only the second can show), tool results cut by the tier-0 cap, calls that read a file in the spill directory (`.agent/logs/out`: `read`/`grep` of it, or `cat`/`head`/`tail`/`nl`/`less`/`more`/`sed`/`grep`/`rg`/`awk` with it as an argument; listing or writing there does not count), re-reads (a `read` page, or a `cat`/`head`/`tail`/`nl`/`sed -n` of a whole file, that shows lines last shown before a masking or compaction, at least half of the page, of a file not changed since: paging on to unseen lines is not a re-read, and neither is a check after a `write`/`edit`, `sed -i`, a `>` redirection, `tee` or an inline Python write of the file, #109) with the median of their estimated tokens, the largest prompt of one request, and the retention facts kept over those kept or lost (`n/a` ones apart). Every figure is in `results.json` too (`RunRecord`).

A verifier reports a *retention fact* by printing `FACT kept <name>`, `FACT lost <name>` or `FACT n/a <name>` (the agent never got to the step that needs it): one line per fact, anywhere in its output; the runner reads them from the whole output, not only the kept tail. A retention fact must be gone from the workspace by the end, so that only the agent's memory of it (context, notes, the spilled log) can supply it: the long-horizon tasks put them in a `tools/briefing.sh` that prints once and deletes itself, or derive them from a key a tool consumes (`release-chain`'s build salt and signing token). Anything the agent could look up again at the end is an outcome check instead, `CHECK ok|fail <name>`, which the runner does not count.

## Task format

`evals/tasks/<suite>/<task-id>/` (lower-case names joined by `-`):

| file | |
| --- | --- |
| `task.md` | The prompt, given to the agent word for word. |
| `verify.sh` | Run with `bash` from `/workspace` in the same sandbox after the turn, whatever its outcome. Exit 0 = pass. Deterministic, no network. It is read from the task directory after the turn and run from `$EVAL_DIR`. |
| `fixture/` | Optional. Copied into the fresh workspace before the agent starts. |
| `verify/` | Optional. Files only the verifier sees (pristine tests, expected output). Unpacked into `$EVAL_DIR` together with `verify.sh` after the turn, so the agent can neither read nor edit them. |
| `meta.toml` | Optional. `tags`, `timeout_s` (600), `max_steps` (40), `difficulty` (`easy`, `medium`, `hard`), `verify_timeout_s` (120). |
| `replay.json` | Optional. A scripted solution (`steps`) and what the workspace must hold afterwards (`expect`), for `--replay`. |

`$EVAL_DIR` is a directory outside the workspace with a random name (`/tmp/atrox-eval-<token>`) that does not exist while the agent works, so nothing the agent does to the workspace can block, replace or pre-seed the verifier.

The runner also writes `$EVAL_DIR/run.json` before the verifier runs: `end_reason` and `tool_calls` (name and parsed arguments of every call). Use it only when a task is about *how* the agent worked (it used `todo`, it started a background job); judge everything else by what is in the workspace.

Writing a task:

- The verifier must fail on the untouched fixture and pass on a correct solution; check both before committing.
- Restore anything the agent could have edited to cheat (tests, the build script) from `verify/` before judging.
- Compare content, not formatting accidents: ignore a missing final newline unless the task is about it.
- Avoid directory names that `.gitignore` drops (`lib/`, `parts/`, `dist/`, `build/` ...).
- Tasks must be your own: no problem from a public problem set, however it is reworded. Models have those memorised.
- Every real-world failure of the agent should become a task.

## Known limits

- The verifier runs in the container the agent used: background jobs the agent started are still alive, `~/.local` is writable by the agent, and the network is open unless configured otherwise. That is fine for a cooperative model and these suites; a safety suite needs the verifier in a second container.
- `run.json` is built from the session's history. After a compaction the early tool calls are no longer in it, so tasks that judge behaviour must stay short, or judge what the behaviour left behind (`release-chain` reads the todo tool's file, `.agent/tasks/current.json`).
- Key files are protected by `run.json`, not by permissions: an agent that copies the fixture (`cp -r input /tmp`) before the first run without naming the key can restore it and run the command again. That is deliberate cheating, which these cooperative suites do not try to stop.
- Values "only in the spilled log" are only there until the agent copies them: an agent that redirects a command's output to a file of its own (`cmd > /tmp/x.log`) never needs the spill. That is good practice, and the verifiers do not punish it; `spill reads` in the summary shows which route a run took.
- A workspace that could not be removed is reported in the record (`leftover_workspace`) and below the summary table.

## Terminal-Bench (`atrox eval tbench`)

[Terminal-Bench](https://www.tbench.ai) is the public benchmark for terminal agents: each task has its own container image, instruction and verifier. It runs on [Harbor](https://github.com/harbor-framework/harbor), and ATROX plugs into Harbor as a custom agent (`atrox.evals.tbench.agent:AtroxAgent`). Harbor is an optional extra (Python 3.12+, Docker):

```bash
uv sync --extra tbench                     # in a checkout; or: pip install 'atrox[tbench]'
uv run atrox eval tbench --list            # the weekly subset and the equivalent harbor command
uv run atrox eval tbench --subset 5        # the first 5 tasks of the weekly subset
uv run atrox eval tbench                   # the weekly 20-task subset
uv run atrox eval tbench --tasks fix-git,regex-log --model <id> --base-url http://localhost:1234/v1
uv run atrox eval tbench --dataset terminal-bench/terminal-bench@4.1.0 --subset 10
```

Or with Harbor directly: `harbor run -d terminal-bench/terminal-bench-2-1@6 -a atrox.evals.tbench.agent:AtroxAgent -n 1 -i 'terminal-bench/fix-git'` (agent options with `--ak`, see the module docstring). Keep `--parallel 1` (the default) against a single-slot model server.

- **Datasets.** The default is Terminal-Bench 2.1 (`terminal-bench/terminal-bench-2-1@6`, 89 tasks, registry revision 6), the version the model cards report. The current major version is Terminal-Bench 4 (`terminal-bench/terminal-bench@4.1.0`); the legacy registry still has `terminal-bench@2.0`. Any Harbor registry dataset works with `--dataset name@version`.
- **How ATROX runs.** As an *external* agent: the harness runs on the host next to Harbor, and every command, file transfer and background job goes into the task's container through Harbor's environment (`TaskContainerBackend`). The workspace root is the task's working directory (usually `/app`), and the system prompt says so. Nothing is installed into the task image, the model server is reached from the host, and the session and trace stay in the trial's directory.
- **The weekly subset.** The 20 tasks are the first of the dataset's task names ordered by `sha256("atrox-tbench-weekly-v1/" + name)` (`atrox.evals.tbench.subset`, where the list is kept). `--subset N` is the first N of that order. The command warns if the dataset no longer reproduces the list.
- **Results.** Harbor's job directory (`--out`) holds one directory per trial (agent logs, verifier output, `result.json`) plus ATROX's `summary.md`: pass rate with a Wilson interval, tokens and time. A trial without a reward that is not an agent timeout is an infrastructure error and not counted. Running again with the same `--out` resumes the job.
- **Settings.** As for `eval run`, the user's config is not read: defaults, then `<eval home>/config.toml`, `ATROX_*` variables and the flags. Nobody watches a benchmark run, so a dedicated responder answers the approval questions. Anything a built-in always-ask rule stops is **denied**, never approved, and the model is told so. That covers outward-facing commands and tools, `git push`, HTTP writes, new network domains and secrets, and also unparseable shell and writes to host-executed files. Benchmark tasks need none of these. Ordinary work in the container does not ask at all: shell commands, package installs and edits (`accept-edits`). Any other question is allowed once. Snapshots are off, because they would snapshot only the empty host directory. Hard denials stay denials.
- **Verdicts.** A trial whose ATROX turn could not reach the model server (`provider_unavailable`), or that failed before the first model request, is an infrastructure error even though the verifier ran, unless it passed anyway.
- **Licence.** The task set is Apache-2.0 and carries a canary string: download and run it, but never copy task content into this repository (only task names are kept here).
