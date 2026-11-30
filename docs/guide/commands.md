# Command reference

`atrox --help` and `atrox COMMAND --help` (or `atrox COMMAND ACTION --help`) print
the authoritative list of options. Most commands accept the configuration flags
(`--workspace`, `--model`, `--provider`, `--base-url`, `--sandbox`, `--max-steps`,
`--no-guardrails`, `--permission-mode`, `--trust-project`); `atrox eval report` and
`atrox eval compare`, which only read results files, do not. Commands that act on a
project use the current directory unless `--workspace` is given.

## Running

| Command | What it does |
|---|---|
| `atrox` | open the [terminal UI](tui.md) |
| `atrox -p TASK` | run one task headless ([Headless mode](headless.md)); `-p -` reads it from stdin |
| `atrox --continue [-p TASK]` | continue this directory's most recent session |
| `atrox --resume SESSION [-p TASK]` | continue a stored session |

Options of a run: `--format jsonl|text`, `--show-reasoning`.

## Sessions and recovery

| Command | What it does |
|---|---|
| `atrox sessions list [--all] [--json]` | the sessions of this workspace (or of all) |
| `atrox sessions show SESSION [--json]` | a session's turns |
| `atrox sessions resume SESSION` | the same as `--resume` |
| `atrox sessions fork SESSION [--at N]` | copy a session (or its first N messages) into a new one |
| `atrox undo [--force]` | restore the workspace to before the agent's last write step |
| `atrox rewind N [--force]` | undo the last N write steps |
| `atrox snapshots list [--json]` | every snapshot, newest last |
| `atrox snapshots diff SNAPSHOT [SNAPSHOT]` | what changed between two snapshots (default: one and the next) |

## Setup and checks

| Command | What it does |
|---|---|
| `atrox doctor` | check Docker, the sandbox, the model server and the configuration ([Troubleshooting](troubleshooting.md)) |
| `atrox config show [--sources] [--json]` | the effective configuration ([Configuration](configuration.md)) |
| `atrox trust [DIR] \| --list [--json] \| --revoke [DIR]` | trust a project ([Permissions](safety.md#trusting-a-project)) |
| `atrox sandbox up [--build] [--replace] \| down \| status \| shell` | this project's sandbox container ([Sandbox](sandbox.md)) |
| `atrox audit verify` | check every record and the hash chain of the audit log |
| `atrox integrity list \| show ID \| restore ID` | versions of protected files the integrity check rejected |
| `atrox gc [--dry-run] [--json]` | remove old traces, sessions, spilled output, goal logs and snapshots by the `[hygiene]` limits; the audit log is archived, never deleted ([Running for days](running-for-days.md#disk-and-logs)) |

## Extensions

| Command | What it does |
|---|---|
| `atrox memory show` | the memory index, inbox and handoff ([Memory](memory.md)) |
| `atrox memory garden [--apply]` | propose (and apply) a clean-up of the notes |
| `atrox skills list [--json]` | the skills a session here would have ([Skills](skills.md)) |
| `atrox mcp list [--probe] [--json]` | the configured MCP servers ([MCP](mcp.md)) |
| `atrox mcp import SOURCE [--dry-run] [--overwrite]` | copy servers from `claude`, `codex`, `cursor`, `goose` or `lmstudio` |
| `atrox mcp trust [NAME ...] [--all] [--revoke] [--tool] [--fingerprint FP]` | approve project servers or changed tool definitions |
| `atrox mcp login NAME` | complete a server's OAuth sign-in |
| `atrox hooks list [--json]` | the configured hooks and their status ([Hooks](hooks.md)) |
| `atrox hooks trust [ID ...] [--all] [--fingerprint FP]` | approve project hooks |
| `atrox plugin install SOURCE [--set KEY=VALUE]` | install a plugin after showing what it adds ([Plugins](plugins.md)) |
| `atrox plugin list \| update \| remove \| enable \| disable` | manage installed plugins |
| `atrox plugin marketplace add \| list \| remove` | plugin catalogues |

## Goals

| Command | What it does |
|---|---|
| `atrox goal new [--objective TEXT] [--verify PATH \| --no-verify] [--pin PATH] [--start] ...` | define a goal ([Goals](goals.md)) |
| `atrox goal list` | the goals of this workspace |
| `atrox goal status [ID] [--json]` | where a goal stands |
| `atrox goal start ID` | start a draft and supervise it here until it stops |
| `atrox goal resume ID [--message TEXT]` | carry on after a pause, a block, a crash or a reboot |
| `atrox goal resume --all [--this-workspace \| --yes] [--rescan DUR]` | take up every goal that can run and nobody runs, in every workspace that has goals (one per workspace at a time; `--this-workspace`: only the current one); names the workspaces and, at a terminal, asks before other workspaces unless `--yes`; for a login service ([Running for days](running-for-days.md#resume-goals-at-login)) |
| `atrox goal watch ID [--json]` | follow a goal's events |
| `atrox goal pause ID`, `cancel ID` | pause, or cancel for good (background jobs are stopped) |
| `atrox goal wake ID` | wake a sleeping or waiting goal at once |
| `atrox goal confirm ID` | confirm completion of a goal without a verifier |
| `atrox goal extend ID [--sessions N] [--tokens N] [--wall-clock DUR]` | raise the budgets of a goal that ran out |
| `atrox goal approve ID [--yes]` | approve goal files you edited |

## Evals

| Command | What it does |
|---|---|
| `atrox eval run [--suite ...] [--tasks ...] [--repeat N] [--out DIR] [--resume] [--replay]` | run eval tasks ([Evals](evals.md)) |
| `atrox eval report RESULTS [--json]` | print a results file's summary |
| `atrox eval compare RESULTS RESULTS` | compare two runs task by task |
| `atrox eval tbench [--subset N \| --tasks ...] [--dataset NAME@VERSION] [--list]` | Terminal-Bench through Harbor |

## Exit codes

`atrox -p`: `0` done, `1` failed, `2` usage or startup error, `3` stopped at a limit
(resumable), `130` interrupted. `atrox eval run`: `0` all passed, `1` otherwise, `2`
usage. Other commands: `0` on success, `1` on a problem, `2` for a usage error.
