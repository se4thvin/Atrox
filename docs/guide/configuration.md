# Configuration

ATROX works without a config file. When you want to change something, every
setting, its type, its default and who may set it is in the
[configuration reference](config-reference.md), which is generated from the code.

## Where settings come from

Later sources win, key by key (tables are merged, not replaced):

1. the built-in defaults;
2. **your file**, `~/.atrox/config.toml`;
3. **the project's file**, `<project>/.atrox/config.toml`, with the limits below;
4. **environment variables** `ATROX_<SECTION>__<KEY>`;
5. **command-line flags** (`--model`, `--base-url`, `--sandbox` ...).

```bash
atrox config show             # the effective configuration, as TOML
atrox config show --sources   # where each value came from, and what was ignored
atrox config show --json
```

An unknown key or a value of the wrong type is an error (with the key named), so a
typo never silently means "use the default".

## A user config to start from

```toml
# ~/.atrox/config.toml

[provider]
base_url = "http://localhost:1234/v1"   # LM Studio; llama-server: http://localhost:8080/v1
# model = "qwen3.8-27b"                 # default: whatever the server has loaded

[context]
window_tokens = 49152                   # the context the model is loaded with

[permissions]
mode = "default"                        # default | accept-edits | plan
allow = ["bash(npm test:*)", "bash(uv run pytest:*)"]
deny  = ["read(**/.env)"]
```

## Environment variables

`ATROX_` plus the dotted key in capitals, with **double** underscores between the
parts (single underscores belong to the key name):

```bash
ATROX_PROVIDER__MODEL=qwen3.8-27b
ATROX_PROVIDER__TIMEOUTS__READ_S=120
ATROX_SANDBOX__GPU=true
ATROX_GUARDRAILS__MODE=off
```

Booleans accept `true`/`false` and `1`/`0`. Lists cannot be set this way. `ATROX_*`
variables without a double underscore (`ATROX_TUI_THEME`, `ATROX_RUN_DOCKER` ...)
are not configuration. A variable with one that names an unknown key is an error.

## Project files and trust

A project's `.atrox/config.toml` belongs to whoever wrote the repository, so ATROX
does not trust it by default.

- **Ordinary settings** (model, profile, context budget, tool limits ...) apply from
  any project file.
- **Security-sensitive settings** (provider address and key variable, sandbox
  image and limits, MCP, memory, skills, tracing, paths, permission rules ...) are
  **ignored and reported** until you trust the project. They are marked *trusted
  project* in the [reference](config-reference.md).
- **Some settings are yours alone** and never apply from a project file, trusted or
  not: the guardrails master switch, `sandbox.backend`, `sandbox.network`,
  `sandbox.workspace`, `sandbox.container_name`, `snapshots` and `integrity`, and
  every `[permissions]` key except the three rule lists. They decide whether
  anything stands between the model and your machine. So do `[watchdog]` (its
  restart command runs on your machine) and `[hygiene]` (what `atrox gc` deletes).
  They are marked *user only*.
- A trusted project's `permissions.deny`, `ask` and `allow` lists are **added** to
  yours, never replace them, and a project `allow` never overrides a deny, an ask or
  a built-in always-ask rule.

Trust a project:

```bash
atrox trust                 # the current directory (or: atrox trust DIR)
atrox trust --list          # every trusted project (--json)
atrox trust --revoke        # stop trusting it
atrox -p "..." --trust-project    # trust it for this one run
```

Trust is remembered under `~/.atrox/trust/` for the file **as it is now**: when the
project's `.atrox/config.toml` changes (a `git pull`, an agent's edit), ATROX asks
for trust again. ATROX never trusts a project on its own. Trusting a project also
makes its sessions start untainted and lets its skills load; see
[Permissions and guardrails](safety.md#trusting-a-project).

## The ATROX home

`paths.home` (default `~/.atrox`) holds:

| Path | What |
|---|---|
| `config.toml` | your configuration |
| `mcp.json`, `mcp/` | your MCP servers, their trust records and OAuth tokens |
| `hooks.json`, `hooks/` | your hooks and the approvals of project hooks |
| `skills/` | your Agent Skills |
| `plugins/` | installed plugins, marketplaces, plugin secrets |
| `sessions/`, `traces/` | session files and event traces |
| `snapshots/` | the shadow-git store behind undo, one per workspace |
| `audit/` | the hash-chained audit log |
| `integrity/` | manifests of protected files and the quarantine |
| `trust/` | trusted projects |
| `goals/` | the approved copies of goal definitions and verifiers, goal state and event streams |
| `watchdog/` | the lock and time stamp of the model-server restart command |
| `evals/` | default output of `atrox eval` |

Nothing here is mounted into the sandbox.
