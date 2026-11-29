# Evals

Task suites for `atrox eval` (design: `docs/DESIGN.md` section 11). The runner is `atrox.evals`.

```bash
atrox eval run                                   # every suite, once
atrox eval run --suite protocol --repeat 3       # one suite, three runs per task
atrox eval run --tasks grep-glob,coding-small/add-cli-flag --model <id> --out results/try-1
atrox eval report results/try-1                  # the summary table again
atrox eval compare results/before results/after  # task by task
atrox eval run --replay --tasks create-and-edit  # no model, no Docker (what CI runs)
```

Each run gets a fresh temporary workspace and its own sandbox container; both are removed afterwards. `--out` keeps `results.json` (one record per run), `summary.md`, and the session files and event traces of every run under `home/`. Running again with the same `--out` continues: runs that were already judged are skipped. Keep `--parallel 1` (the default) for a model server with one slot.

The summary reports, per task, per suite and overall: passes over judged runs, the pass rate with its Wilson 95% interval, medians of steps, tokens in/out, time and time to first token, and sums of tool errors, parse failures, repaired calls, loop-guard triggers, compactions and denials. A run that could not be judged (the session did not start, the sandbox broke) is an `error`, not a failed attempt.

## Suites

| suite | tasks | what it checks |
| --- | --- | --- |
| `protocol` | 10 | each tool and failure path once: write/edit, an edit that must be retried, paging a long file, grep/glob, a failing command, a noisy installer, `todo`, a background job, an error hidden in spilled output, multi-line code in an edit |
| `coding-small` | 5 | small fixes and features in tiny Python and Node.js projects, judged by tests the agent never sees |

## Task format

`evals/tasks/<suite>/<task-id>/` (lower-case names joined by `-`):

| file | |
| --- | --- |
| `task.md` | The prompt, given to the agent word for word. |
| `verify.sh` | Run with `bash` from `/workspace` in the same sandbox after the turn, whatever its outcome. Exit 0 = pass. Deterministic, no network. |
| `fixture/` | Optional. Copied into the fresh workspace before the agent starts. |
| `verify/` | Optional. Files only the verifier sees (pristine tests, expected output). Copied to `$EVAL_DIR` together with `verify.sh` after the turn, so the agent can neither read nor edit them. |
| `meta.toml` | Optional. `tags`, `timeout_s` (600), `max_steps` (40), `difficulty` (`easy`, `medium`, `hard`), `verify_timeout_s` (120). |
| `replay.json` | Optional. A scripted solution (`steps`) and what the workspace must hold afterwards (`expect`), for `--replay`. |

The runner also writes `$EVAL_DIR/run.json` before the verifier runs: `end_reason` and `tool_calls` (name and parsed arguments of every call). Use it only when a task is about *how* the agent worked (it used `todo`, it started a background job); judge everything else by what is in the workspace.

Writing a task:

- The verifier must fail on the untouched fixture and pass on a correct solution; check both before committing.
- Restore anything the agent could have edited to cheat (tests, the build script) from `verify/` before judging.
- Compare content, not formatting accidents: ignore a missing final newline unless the task is about it.
- Avoid directory names that `.gitignore` drops (`lib/`, `parts/`, `dist/`, `build/` ...).
- Every real-world failure of the agent should become a task.
