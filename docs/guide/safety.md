# Permissions and guardrails

ATROX assumes the model can be hijacked: by a prompt injection in a file it reads,
a web page, an MCP tool's output, or simply by being wrong. Only deterministic
harness code decides what runs. The model cannot talk its way past a rule, and no
classifier can turn a "no" into a "yes". This page is the practical summary;
[PERMISSIONS.md](../PERMISSIONS.md) has every rule and edge case, and
[SECURITY.md](../SECURITY.md) the threat model.

## What actually protects you

1. **The sandbox container**: no root, no capabilities, only the workspace mounted
   ([Sandbox](sandbox.md)).
2. **No credentials inside it.** API keys stay with the harness.
3. **Read-only mounts** for files your host later runs (`.git/hooks`, `.git/config`,
   `.vscode`, CI workflows, `.envrc`, MCP config ...) while guardrails are on, and an
   integrity check that undoes changes to them nobody approved.
4. **The optional egress proxy** (`sandbox.network = "allowlist"`). Without it the
   network is open: the container limits access to your files and machine, not what
   leaves over the network.

The approval questions sit on top of that. The shell classifier that decides when a
`bash` command asks is a best-effort tripwire: it makes pushes, publishes, HTTP
writes and similar actions visible with their exact text, but a script file or code
in another language gets past it. That is acceptable only because of the list above.

## Modes

| Mode | What runs without asking |
|---|---|
| `default` | Read-only tools, and shell commands in the container. File edits ask. |
| `accept-edits` | As `default`, plus file edits inside the workspace. |
| `plan` | Read-only tools only; everything else is denied, so the model presents a plan. |

Set it with `permissions.mode` in your config, `--permission-mode MODE`, or `/mode`
in the TUI. Interactive sessions start in `default`; headless runs (`-p`) use
`accept-edits` unless you set a mode. A goal's sessions use the configured mode, so
start a goal that must edit files with `--permission-mode accept-edits`.

Whatever the mode, the **built-in always-ask rules** ask with the exact payload (for
shell commands: when the classifier recognises the action):
`git push` and other remote writes, `gh`/`glab` write commands, HTTP requests that
send data (unless to `permissions.trusted_hosts`), `ssh`/`scp`/`rsync` to a remote,
email, package publishing, deploys, writes to files the host runs (including
`AGENTS.md` and skills, which the agent may only propose), secret use, every MCP
tool, plugin installs, and shell lines the classifier does not fully understand.

## Rules

```toml
# ~/.atrox/config.toml
[permissions]
deny  = ["read(**/.env)", "mcp__*__delete_*"]
ask   = ["bash(docker:*)", "write(infra/**)"]
allow = ["bash(npm test:*)", "bash(git status)", "mcp__github__get_*"]
trusted_hosts = ["api.internal.example"]

[[permissions.relax]]                   # lift a built-in always-ask rule
rule  = "builtin.git-remote-write"
match = "bash(git push origin:*)"       # only for these calls
```

Precedence is deny, then ask, then allow. `bash(npm run:*)` matches commands that
start with those words (word by word, not as a substring); `write(src/**)` matches
paths; `mcp__server__tool` names MCP tools. Patterns are explained in
[PERMISSIONS.md](../PERMISSIONS.md#rule-patterns).

## Trusting a project

Every directory starts **untrusted**. In an untrusted workspace:

- the project's `.atrox/config.toml` cannot change security-sensitive settings
  ([Configuration](configuration.md#project-files-and-trust));
- its skills, MCP servers and hooks do not load (each also needs its own approval;
  see [MCP](mcp.md), [Hooks](hooks.md));
- the session starts **tainted** (below), because the files, `AGENTS.md` and skills
  are someone else's words. `AGENTS.md` is still loaded, as text marked as
  project-provided: it can change no setting or permission.

```bash
atrox trust            # trust the current directory
atrox trust --revoke
atrox trust --list
```

Trust is pinned to the project file's current content and asked for again when it
changes. `/trust` in the TUI does the same from the next session on.
`permissions.workspace = "trusted" | "untrusted"` in your own config overrides it
for taint.

## Tainted sessions

A session is tainted once untrusted content has entered its context: an untrusted
workspace, output of an MCP tool or web tool, a shell command that fetches from
another machine (`curl`, `git clone`, `gh` ...), a plugin command or agent, or a read
of the memory inbox. Detecting injected instructions does not work against an
adaptive attacker, so ATROX records *that* it happened and changes what may run:

- every built-in always-ask action needs **a person's** answer, every time; no rule,
  `relax` entry or earlier "allow for this session" stands in for it;
- headless runs deny those actions, even with `permissions.unattended = "allow"`;
- memory writes go to `.agent/inbox/` for your review.

Ordinary work (reads, edits in the workspace, shell commands in the container) runs
as before. Taint is never cleared within a session, not by compaction and not by
resuming; start a new session to start clean. Mark sources you trust in your config:
`permissions.trusted_sources = ["mcp__docs__*"]`.

## The guardrails master switch

For abliterated models or fully trusted setups:

```bash
atrox --no-guardrails            # one run
ATROX_GUARDRAILS__MODE=off atrox
```

or `guardrails.mode = "off"` in **your** config, or `/guardrails off confirm` in the
TUI. No
project file can set it, and the model cannot either.

With guardrails off, the policy allows every action: no prompts, no rules, no
always-ask rules, no taint gating, no memory-file protection, no read-only mounts.
What **stays on**: the sandbox (unless you also pick `--sandbox host`), snapshots and
undo, the audit log, the loop guard, and the step, token and time caps. Your
`PreToolUse` hooks still run and their denials hold. Taint is still tracked and
reported. The TUI shows a **GUARDRAILS OFF** badge the whole time.

## Undo, snapshots and the audit log

Before every write step (an edit, a write, a shell command) the workspace is
snapshotted into a git store under `~/.atrox/snapshots/`, outside the workspace and
the container, with guardrails on or off.

```bash
atrox undo                  # back to before the last write step (itself undoable)
atrox rewind 3              # the last three write steps
atrox snapshots list
atrox snapshots diff SNAPSHOT [SNAPSHOT]
atrox audit verify          # check the hash chain of ~/.atrox/audit
atrox integrity list        # rejected versions of protected files (show ID, restore ID)
```

Every decision (what ran, which rule or person allowed it, the hash of the exact
arguments) is appended to the hash-chained audit log.
