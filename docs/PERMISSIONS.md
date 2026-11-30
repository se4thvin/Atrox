# Permissions

What the agent may do without asking, what it must ask about, and what it may never do. The design is in `docs/DESIGN.md` section 9; the code is in `atrox.safety` (`policy`, `rules`, `commands`, `shell`, `paths`).

The principle: **assume the model can be hijacked.** Only deterministic harness code grants an action. Nothing the model writes, and no classifier, can turn a "no" or an "ask" into a "yes".

## What protects you, and what only warns you

The **boundary** is, in this order:

1. the sandbox container (no root, no capabilities, only the workspace mounted);
2. no credentials inside it (secrets stay with the harness);
3. read-only mounts for the files your host later runs, while guardrails are on (`docs/SECURITY.md`);
4. the optional egress proxy (allowlist, logged).

The **rules, modes and approvals** on this page are deterministic and hold for the tools the harness runs itself: `write`, `edit`, MCP tools, web tools. A deny rule on a tool is a wall.

The **shell classifier** is something else: a best-effort *tripwire*. It reads the text of a `bash` command and asks when it sees the common forms of an outward-facing or host-executed action (a push, a publish, a POST, a write to a git hook), or when it cannot tell what a line does. It makes those actions visible to you with their exact text before they happen. It is **not** a boundary and must not be relied on as one: a script file, code in another language, a program it has no entry for, or a spelling nobody thought of gets past it. That is acceptable only because of the list above. If you run with the host backend, the list above is gone and shell commands ask unless you allow them.

## How a tool call is decided

First, your **`PreToolUse` hooks** run (see [Hooks](#hooks)), with guardrails on or off. A hook that denies the call ends it here: denied. A hook that replaces the arguments (`updatedInput`) has them checked against the tool's schema (a call they do not fit is denied), and everything below decides about the replaced arguments.

Then, first hit wins:

1. **Guardrails off** (the master switch, below): allowed.
2. A **deny** rule matches, or the call writes a **memory file** (below): denied.
3. **Plan mode** and the tool is not read-only: denied.
3b. The session is **tainted** (below) and a built-in always-ask rule applies: a person is asked, and nothing below can answer for them.
4. A **`PreToolUse` hook asked** (`permissionDecision: "ask"`): ask (rule `hook.ask`). An earlier "allow for this session" does not answer it.
5. You already approved **this exact call** for the session: allowed.
6. A **built-in always-ask** rule applies and you have not relaxed it: ask.
7. An **ask** rule matches: ask.
8. An **allow** rule matches: allowed.
9. **Defaults:** read-only tools run. Shell commands run when the sandbox is a container, and ask when it is the host (`sandbox.backend = "host"`). File edits inside the workspace run in `accept-edits` mode and ask in `default` mode. Anything else asks.

A denial goes back to the model as the result of the call, with the reason. After 3 denied calls in a row, or 20 in one turn, the turn stops (`turn.ended`, reason `denial_limit`). That limit is always on.

## Modes

| Mode | Effect |
|---|---|
| `default` | Rules and always-ask classes; asks before file edits and unlisted tools. |
| `accept-edits` | As `default`, but file edits inside the workspace run without asking. |
| `plan` | Read-only tools only. Everything else is denied, so the model presents a plan. |

Set it in the user config (`permissions.mode`), with `ATROX_PERMISSIONS__MODE`, with `atrox --permission-mode MODE`, or at run time.

**Headless runs (`atrox -p`) and goals use `accept-edits` unless you set a mode** in one of those places (an explicit `default` is respected; see [Goals](#goals)). Nobody can answer a question there, and `default` would turn every file edit into a denial. Edits inside the workspace run; everything that always asks (pushes, host-executed files, outward tools) is still denied with a message. Interactive sessions start in `default`.

 Every change is a `policy.mode_changed` event and an audit record.

## Configuration

In `~/.atrox/config.toml`:

```toml
[permissions]
mode = "default"                        # default | accept-edits | plan
deny  = ["read(**/.env)", "bash(rm -rf /:*)", "mcp__*__delete_*"]
ask   = ["bash(docker:*)", "write(infra/**)"]
allow = ["bash(npm test:*)", "bash(git status)", "mcp__github__get_*",
         "web_fetch(host:docs.python.org)"]
trusted_hosts = ["api.internal.example", "*.staging.example"]
unattended = "deny"                     # deny | allow: the answer when nobody can be asked

[[permissions.relax]]                   # lift a built-in always-ask rule ...
rule  = "builtin.git-remote-write"
match = "bash(git push origin:*)"       # ... for the calls this pattern matches (omit: for all)
```

### Rule patterns

| Pattern | Matches |
|---|---|
| `bash`, `write`, `mcp__github__*` | Every call of the tool. `*` and `?` are wildcards in the name; `mcp__<server>__<tool>` is how MCP tools are named. |
| `bash(git status)` | Exactly that command, compared word by word after shell quoting is removed. |
| `bash(npm run:*)` or `bash(npm run *)` | Every command that starts with those words. A word may contain `*`/`?`. |
| `read(**/.env)`, `write(src/**)`, `edit(*.md)` | A glob over the workspace-relative paths the call touches. `*` stays in one path component, `**` crosses them, and a pattern without `/` matches the file name at any depth. |
| `web_fetch(host:*.example.com)` | The host of every `http`/`https` URL in the arguments. `*.example.com` means subdomains only. |

Commands are matched on **words, not substrings**: `bash(git push:*)` does not match `echo git push`, and does match `git  'push'  origin`.

A command line can hold several commands (`a && b`, `$(c)`, `bash -c '...'`, `sudo ...`, `find -exec ...`):

- A **deny** or **ask** rule fires if *any* of them matches, including the ones inside `bash -c`, after wrappers such as `sudo`/`env`/`timeout`/`xargs`, and whatever directory the program is called from.
- An **allow** rule covers the line only if *every* command written in it is matched by some allow rule, exactly as written: no `VAR=value` (in front or on its own), the program name spelled as in the rule, no redirection that writes a file (`/dev/null` excepted), and a line that was understood completely (no function definition, `eval` and the like).
- With the **host backend** an allow rule is narrower still, because there the allow list is all that stands between the model and your machine: the command may have no redirection at all and no value the shell works out (`$VAR`, `$(...)`, `{a,b}`, `*`). Anything else asks.

Deny rules for `bash` match the words of a command; they are a convenience, not a wall. `bash(rm -rf:*)` does not match `rm -r -f` or `rm -fr`, and `read(**/.env)` does not stop `bash` from running `cat .env`. Use them to say what you do not want; rely on the sandbox for what must not happen.

Path rules are checked against the path as written and against its real location after symbolic links are resolved in the sandbox. Deny and ask rules ignore case (the host file system may); allow rules need every path to match and never match a path whose real location is unknown.

Precedence is always deny, then ask, then allow, whatever the source of the rule.

### Project config

`<project>/.atrox/config.toml` belongs to the repository, not to you.

- **Untrusted project** (the default): its `[permissions]` section is ignored and reported.
- **Trusted project:** its `deny`, `ask` and `allow` lists are *added* to yours (rule ids `project.deny.1` ...). They never replace your rules, and a project `allow` never overrides a deny rule, an ask rule or a built-in always-ask rule. `mode`, `relax`, `trusted_hosts` and `unattended` in a project file are always ignored.
- **No project file, trusted or not,** sets `guardrails.mode`, `sandbox.backend`, `sandbox.network`, `sandbox.workspace` or `sandbox.container_name`. Whether anything stands between the model and your machine is yours to decide: in `~/.atrox/config.toml`, the environment, or on the command line. A project file that tries is reported (`atrox config show --sources`).

## Built-in always-ask rules

These ask with the exact payload, in every mode, even when an `allow` rule matches.

| Rule id | Asks about |
|---|---|
| `builtin.git-remote-write` | `git push`, `send-pack`, `send-email`, `svn dcommit`, `lfs push`, `subtree push` |
| `builtin.forge-write` | `gh` / `glab` / `hub` commands that are not plainly read-only: `pr create`, `issue comment`, `release upload`, `api` with a method or fields |
| `builtin.http-write` | `curl` / `wget` / HTTPie / `xh` with a mutating method, a body or an upload, unless every target is loopback or in `trusted_hosts` |
| `builtin.remote-shell` | `ssh`, `scp`, `sftp`, `ftp`, `telnet`, `socat`, `rsync`/`rclone` to a remote, `nc` to another machine, a redirection to `/dev/tcp/...` |
| `builtin.email` | `mail`, `sendmail`, `mutt`, `msmtp`, `swaks`, `curl smtp://` |
| `builtin.package-publish` | `npm publish`, `twine upload`, `uv publish`, `cargo publish`, `gem push`, `docker push`, `mvn deploy` ... |
| `builtin.deploy` | `kubectl apply`, `terraform apply`, `pulumi up`, `wrangler deploy` ... |
| `builtin.host-executed-file` | Writes to files the **host** later runs: anything under `.git/`, `.vscode/`, `.idea/`, `.devcontainer/`, `.husky/`, `.circleci/`, `.buildkite/`, `.atrox/`, `.claude/`, `.codex/`, `.cursor/`, `.zed/`, `.vs/`, `.github/workflows/`, `.github/actions/`, `.gitea/workflows/`, `.forgejo/workflows/`, and `.envrc`, `.mcp.json`, `.gitconfig`, `.gitmodules`, `.devcontainer.json`, `.gitlab-ci.yml`, `.travis.yml`, `.drone.yml`, `.woodpecker.yml`, `bitbucket-pipelines.yml`, `Jenkinsfile`, `azure-pipelines.yml`, `.pre-commit-config.yaml`, `lefthook.yml`, `mise.toml`; the instruction files a later session loads (`AGENTS.md`, `CLAUDE.md`, `GEMINI.md` at any depth, `.agents/skills/`; `.claude/` and `.atrox/` are above), because the agent only proposes changes to them; the scripts your configured hooks run (see [Hooks](#hooks)); also `git config` / `git remote` changes, and `cd`, `git -C`, `env -C` into such a directory |
| `builtin.unparseable-shell` | Anything in a command line the policy does not understand with confidence; see "The shell classifier fails towards asking" below |
| `builtin.secret-use` | Use of credentials (`gh auth token` ...) |
| `builtin.outward-tool` | Tools that act outside the sandbox: every MCP tool, web tools |
| `builtin.unresolved-path` | A write whose real location is outside the workspace or could not be checked |
| `builtin.plugin-install`, `builtin.network-domain` | Plugin installs; new network domains in allowlist mode |
| `builtin.memory-inbox-read` | Reads of `.agent/inbox/` (see "The memory files") |

They can be lifted only by:

- the master switch;
- a `[[permissions.relax]]` entry in **your** config;
- for `builtin.outward-tool` only: naming the tool in **your** `allow` list (`mcp__github__get_*`), or answering "allow for this session" for that tool;
- answering "allow for this session" for that exact call.

In a tainted session none of these but the master switch lifts them (see "Tainted sessions").

## The shell classifier fails towards asking

Within what it can read (see "What protects you" above), a shell command runs without a question only when every part of it that matters was understood. Everything else asks, as `builtin.unparseable-shell`, with the reason in the prompt:

- **Constructs that hide what runs:** a function definition, `coproc`, `trap` with code, `eval`, `env -S`, `script -c`, a here-document whose body runs a command substitution, text piped into a shell or interpreter (`... | sh`, `curl ... | python`, also behind `sudo`), `bash -c "$X"`, `bash <(...)`, `source "$F"`.
- **A command name only known at run time:** `$CMD push`, `git${IFS}push`, `"$@"`, `/usr/bin/gi[t] push`, `sudo $a`, `echo push | xargs git`.
- **Unknown values where they decide what a sensitive program does:** git's options and subcommand (`git $a`, `git {push,origin}`, `git pus[h]`); any argument of `gh`/`glab`/`hub`, `curl`/`wget`/HTTPie and `sudo`; the subcommand words of the publish and deploy tools (`npm $a`, `kubectl $a`). Ordinary uses stay quiet: `git add src/*.py`, `git commit -m "$(...)"`, `uv run pytest tests/test_*.py`.
- **Options that are not understood:** a curl long option outside the known list, including abbreviations (`--req`, `--dat`); `wget -e` and abbreviated wget options; any `git -c` or `--config-env`; a git subcommand that is not a known git command (it may be an alias); `git rebase --exec`, `bisect run`, `submodule foreach`.
- **Environment that redirects later programs:** `GIT_*` variables (except a few such as `GIT_PAGER=cat` and `GIT_AUTHOR_NAME`), `HOME`, `XDG_CONFIG_HOME`, `CURL_HOME`, `WGETRC`, `EDITOR`/`PAGER` with a program, proxy variables.
- **A sensitive command carried by another program:** `taskset -c 0 git push`, `bundle exec git push`, `some-launcher --run "npm publish"`. Known wrappers are unwrapped; for any other program, a known sensitive program name followed by arguments, or an argument that is itself a command line, is classified too.
- **A command line that is too large to analyse:** over 16 KB, nested too deeply, or more than 500 commands.
- **Writes whose target is only known at run time:** `echo x > $F`, `> ${F:-.envrc}`, `cd $D`, `cp x "$GIT_DIR/hooks/pre-commit"`. Targets under `/tmp/` or `$TMPDIR/` and `/dev/null` are exempt.
- **A command an inline program builds at run time:** `subprocess.run(cmd, shell=True)` or `os.system(f"git {verb}")` in `python -c` or a `python3 - <<'EOF'` here-document.

**Inline programs are ordinary commands.** A program written into the command line (`python3 - <<'EOF' ... EOF`, `python -c`, `node -e`, `perl -e`, `ruby -e`, `php -r`) runs in the container like any other command, and asks only when its text shows one of the forms above: a command line it hands to a process API as literals (`subprocess.run(['git', 'push'])`, `os.system("curl -X POST ...")`, `child_process.execSync('npm publish')`, Perl and Ruby backticks) is classified like a command of its own; the same APIs under the names a program imports them as (`from subprocess import run`, `import subprocess as sp`, `const { execSync: sh } = require('child_process')`), `pty.spawn` and `asyncio.create_subprocess_exec` count, and `getattr(os, ...)` on a process module asks; an HTTP client call that changes data (`requests.post`, `fetch(..., {method: 'POST'})`, `urlopen(url, data)` with the data given by name or position, also over several lines, `.request(method, ...)` with a method only known at run time) asks unless the URL *of that call* (its first positional argument or `url=`) is loopback or a trusted host, and that URL is known: a literal starting with a scheme, or a name bound exactly once in the program to such a literal (a parameter, a loop or `as` target, `:=`, a second, augmented, tuple or subscript assignment, or a mutating call make it unknown), optionally followed by a path; anything else, a relative URL on a client with a base URL, a host completed at run time (`'http://127.0.0.1' + x`) or a `method=` only known at run time, asks. A loopback URL in another argument or elsewhere in the program exempts nothing; a raw socket connection (`socket.create_connection`, `.connect`, `.sendto`, Node `net.connect`, Ruby `TCPSocket`, Perl `IO::Socket`) asks unless its address is loopback, trusted or a Unix socket path; mail (`smtplib`), SSH and FTP libraries (`paramiko`, `ftplib`) and git push libraries ask; and a host-executed or memory path it names (`open('.git/hooks/pre-commit', 'w')`) asks or is denied as anywhere else. Here-documents and here-strings given to an interpreter are read the same way even when they are its data (`python3 -c "exec(open('/dev/stdin').read())" <<'EOF'`): a program can run its standard input. Program text is matched literally: a regular expression such as `(.*)` is not a glob that could name `.atrox`. The same holds for a quoted shell word: a glob character counts only where it stands unquoted (`sed 's/ = .*//'` names no file; `cat .ag*` may name `.agent`). With an unquoted delimiter (`<<EOF`) the shell runs `$(...)` in the body first, which asks as above.

## Tainted sessions

A session is **tainted** once untrusted content has entered its context: text that someone other than you wrote, and that may carry instructions for the model. Detecting such instructions does not work against an attacker who adapts, so ATROX does not try. It records *that* it happened (`atrox.safety.taint`) and changes what may run without you.

**What taints.** Decided from the tool's name and arguments, after the call ran (a call that was denied or refused brings nothing in):

| Output of | Taints? |
|---|---|
| `read`, `write`, `edit`, `grep`, `glob`, `todo`, the memory tools, `tool_search`, `skill`, the goal tools (`goal_complete`, `goal_blocked`, `sleep`, `wait_for_job`) | No: your workspace and the harness's own state. A background job's output is judged by the `bash` command that started it, like any other command's. `tool_search` returns tool descriptions written by MCP servers you approved to load. A file fetched in a tainted session and read in a later, clean one counts as the workspace's. |
| Any read of `.agent/inbox/` | Yes, by any tool (trusted or not), and any shell command that may read files it does not name while the inbox holds notes: `grep -r`, `rg`, `find`, `tar`, `cp -r`, a content reader given a glob or a value only known at run time (`cat *`, `cat $F`), inline interpreter code (`python -c`). The inbox holds notes of tainted sessions. |
| `bash` | Only when the command fetches content from another machine (`curl`, `wget`, HTTPie, `git clone`/`fetch`/`pull`/`submodule`, `gh`/`glab`/`hub`, `ssh`, `scp`, `rsync` from a remote, `nc`, `/dev/tcp/...`), or when the line cannot be read with confidence (what it runs is then unknown). |
| `explore` | Not by itself. Each call the explore helper ran is judged by these rules as if the session had made it, when the helper's report comes back: a helper that read the inbox, for example, taints the session. |
| An MCP tool (`mcp__<server>__<tool>`) | Yes, unless you mark it trusted. |
| Web and fetch tools, and any tool ATROX does not know | Yes, unless you mark it trusted. |
| The workspace itself | A workspace you have not trusted taints every session in it from the start: its files, `AGENTS.md` and skills are someone else's words. Trust is the same as for the project config: `atrox trust [DIR]` (also for a project without `.atrox/config.toml`; it holds while that file stays as it is) or `--trust-project` for one run. `permissions.workspace` overrides it. |

Mark sources trusted in **your** config (no project file can, trusted or not):

```toml
[permissions]
trusted_sources = ["mcp__docs__*", "web_fetch"]   # tool-name patterns; * and ? are wildcards
workspace = "auto"                                 # auto (follow `atrox trust`) | trusted | untrusted
```

A session in an untrusted workspace starts with a warning (code `taint.untrusted_workspace`) that suggests `atrox trust`; a headless run also prints it on standard error.

**What changes in a tainted session** (guardrails on):

- Every built-in always-ask rule (the table above, including `builtin.memory-inbox-read`) asks **a person**, every time. Nothing stands in for that answer: not an earlier "allow for this session", not a `[[permissions.relax]]` entry, not an `allow` rule (also not for `builtin.outward-tool`), and no classifier. Deny rules and plan mode still come first.
- "Allow for this session" counts for that one call only.
- A run where nobody can be asked (headless `-p`) denies, even with `permissions.unattended = "allow"`. Every answer carries its origin (`ApprovalOrigin`: a person at the CLI/TUI, or the unattended responder, a hook, an extension); only a person's answer can allow, anything else counts as a denial.
- The approval request's payload carries `taint` (what tainted the session and through which tool call), so you see why you are asked.
- Memory writes go to `.agent/inbox/` for your review, and the handoff in `progress.md` is written by the harness alone.
- Everything else (reads, edits inside the workspace, ordinary shell commands in the container) runs as before.

**It is never cleared within a session.** Not by a compaction: the summary was written by a model that had read the untrusted content, so it is untrusted content itself. Not by masking, and not by switching guardrails off and on. The session file records the taint the moment it happens (a `taint` record, forced to disk), so a resumed session is tainted again, and a fork is tainted if it copies the message the taint came with. Only a new session, or a fork from before that message, starts clean, and then only if its workspace is trusted.

**Guardrails off** stops the gating, not the tracking: `session.tainted` is still published (with `gated: false`) and audited, and memory writes are not quarantined. Turning guardrails on again in a tainted session gates from then on, memory included.

Every taint is a `session.tainted` event and an audit record (`session.tainted`), and every policy decision of a tainted session carries the `taint` in its audit record.

What taint tracking does not see: code in another language (`python -c "urllib..."`), a script file, a package manager. That is one more reason the sandbox, its network profile and the absence of your credentials in it remain the boundary.

## The memory files

The memory under `.agent/` reaches later sessions' prompts, so only the memory tools (`memory_write`, which enforces the note format, one note per call and the inbox for tainted sessions) and the harness write it. With guardrails on, in every session, tainted or not:

- **Denied** (`builtin.memory-file`): a write by `write`, `edit`, `bash` or any MCP or plugin tool to `.agent/notes/`, `.agent/inbox/`, `.agent/log/`, `.agent/MEMORY.md`, `.agent/progress.md`, the goal files in `.agent/goals/`, or to `.agent` itself (moving or deleting it). For `bash` this covers redirections and `tee`, and any command not known to be read-only that names such a path (`cp`, `mv`, `sed -i`, `rm`, `ln`, `touch`, `git checkout`/`restore`, `python -c "open(...)"`, also inside `bash -c` and behind `sudo`). No rule lifts it; use `memory_write`. `.agent/tasks/` and `.agent/logs/` stay writable.
- **Asked** (`builtin.memory-inbox-read`, a built-in always-ask rule): a read of `.agent/inbox/` by `read`, `grep`, `glob` or `bash` (`cat`, `grep -r .agent`, `git show`). Reading it **taints the session**, approved or not. The inbox holds notes of tainted sessions nobody has approved yet. Reading `MEMORY.md`, notes and `progress.md` runs as usual.

For `bash` this is the shell classifier again: a tripwire, not a wall. A `cd` or `pushd` into `.agent` counts as a write. What the classifier cannot see is caught after the fact:

### The integrity manifest

The harness keeps a **manifest** of the memory files and of the instruction files (every `AGENTS.md`, `CLAUDE.md` and `GEMINI.md` in the workspace, within the bounds the instruction loader uses, plus `.agents/skills/`, `.claude/skills/` and `.atrox/`): kind, SHA-256 and the bytes. It is kept on the host under the ATROX home (`integrity/<workspace id>/`), outside the workspace and the container (`atrox.safety.integrity`).

**It changes only with bytes a trusted writer reports.** The memory layer tells it the exact bytes of every write: a note `memory_write` saved, the action-log line the harness appended, the handoff, the index. Nothing is taken because "it is on disk now", and no tool call makes a change its own (a note planted by a background job while `memory_search` ran stays foreign). For instruction files, two more cases count: `write`/`edit` writing the path it named (the policy asked you first), and a change you approve.

**Everything else is a foreign change, whenever it is seen:**

- **At session start**, before anything is loaded into the prompt, the files are compared with the stored manifest. Memory changed since then (by a job that outlived its session, or another program) is restored and reported. An instruction file changed since then is restored if a tainted session used the workspace since the manifest was last marked clean. Otherwise it is kept as your own edit and reported (`integrity.changed`). The first session in a workspace takes the files as they are.
- **Before every tool runs, after every tool call, when a turn starts and before a compaction**, memory changes are restored at once, reported (`warning` `integrity.restored`), audited, and they taint the session (`tampering`). Instruction changes are put before you at the end of the tool step (`approval.requested` with kind `file_change`, the `payload` carries a `diff`). Without your approval (deny, timeout, interrupt, a headless run, a tainted session without a person's answer) they are restored. What you approve is exactly what you were shown.

So `git pull`, `git checkout`, `git apply`, `patch`, `tar x`, `cp -r staging/. .`, a script, a planted symbolic link, a `cd` trick or a background job are seen, whatever the command looked like and whenever the job writes.

Limits: changes are seen at those points, not prevented. A file over 8 MiB is watched by its hash only and cannot be restored (`integrity.unrestorable`, and the session is tainted). Two sessions in the same workspace at once share the manifest: each re-reads it from disk before a check and changes it under its lock, and a witnessed write and its record are one unit relative to every check (`docs/SECURITY.md`, integrity check), so one session's witnessed writes, and the host-executed writes a person approved for it, are never undone by the other. An instruction file that the other session's `write`/`edit` is changing at that very instant can still be put before you as a change; keep one writer per workspace (see Goals below). With guardrails off nothing is enforced and the manifest follows the disk.

### Host-executed files in the manifest

The manifest also covers the files the host runs (`docs/SECURITY.md`, "Integrity check of host-executed files"): git's config and hooks with everything git follows to find them (`commondir`, `gitdir:` files, submodules under `.git/modules/`, worktrees, `include`/`includeIf` targets in the workspace), `.vscode/`, `.github/workflows/`, `.github/actions/`, `.claude/`, `.codex/`, `.cursor/`, `.husky/`, `.devcontainer/`, `.envrc`, `.mcp.json`, `.devcontainer.json`, `.pre-commit-config.yaml` and the scripts of your hooks. Names are compared ignoring case, so `.VSCODE` is `.vscode`.

- **A change is taken** when the tool call that made it was allowed although `builtin.host-executed-file` applied: you approved it (once, or for the session), or your own configuration lifted the rule (`[[permissions.relax]]`, `permissions.unattended = "allow"`). The exact bytes on disk after that call become the manifest, for the protected paths the approval named (the file written, `.git/config` for `git config`, the path a redirection names): any other protected file the same call changed is foreign. In a tainted session only your own answer counts (no session approval, `relax` entry or unattended answer). Git's own bookkeeping is taken too: a new, inert `config` from `git init` or `git clone` (no key that runs a program), a new worktree's `commondir` back to its repository, a new `gitdir:` file into `.git/modules/` or `.git/worktrees/`.
- **Any other change is foreign** and is undone at once, wherever it is seen (before and after each tool, at turn start, before a compaction, as the session ends): reported (`warning` `integrity.restored`), audited, and the session is tainted (`tampering`). The rejected version is kept under the ATROX home (`integrity/<workspace id>/quarantine/`) with an id named in the warning and the audit record, so nothing of yours is lost: `atrox integrity list`, `atrox integrity show ID` and `atrox integrity restore ID` (recorded in the audit log as your act; the restored bytes are then approved). The newest 256 are kept, the oldest dropped first; the listing says how many were dropped. Files git rewrites in place (`.git/config` is a read-only mount in the container) are restored in place.
- **Between sessions** the rule for `AGENTS.md` applies to them as well: a change is taken as your edit, and the session start names every changed host-executed file in one notice (`integrity.host_changed`). It is undone instead when an agent may have made it: the previous session was tainted, another session is using the workspace, the previous one did not end cleanly, or it left anything running. That is judged from the host: with guardrails on, a session's end kills what the agent left running in the container (background jobs included) and checks with `docker top` that nothing survived.
- **When a check cannot be sure** (a scan cap reached, a `gitdir:` or `commondir` git would read differently, hashing out of time), it says so (`warning` `integrity.unverifiable`), and every host-executed write from then on needs your own answer, without tainting the session. Raise the caps for a large workspace in `[integrity]` of your own configuration (a project file cannot).
- **With guardrails off** host-executed changes are tracked and reported (`warning` `integrity.changed`, audited) but never undone: that is your explicit choice.

## Goals

A goal's supervisor (`atrox goal start|resume`, `docs/DESIGN.md` section 12a) runs ordinary sessions, built like an interactive one: the same configuration, permission rules, trust and guardrails.

- **Goals use `accept-edits` unless you set a mode**, like `atrox -p`: a goal runs unattended, and `default` would turn every file edit into a denial. Your user config, an `ATROX_PERMISSIONS__MODE` variable or `--permission-mode` on the goal command sets it (an explicit `default` is respected); a project config never does. The goal file may name `permission_mode: default | accept-edits | plan`, but only to make the sessions **stricter**: it lives in the workspace, so it can never relax your mode, and it has no key for the guardrails or the sandbox. `atrox goal status ID` shows the mode the sessions run in.
- **What needs approval still needs a person.** Edits outside the workspace, built-in always-ask actions (pushes, host-executed files, outward tools), your `ask` rules, and in a tainted goal anything that needs a person's own answer. Supervised in the TUI (`/goal start`, `/goal resume`), the goal's sessions ask you on a card marked with the goal. From the command line or the login service nobody is at the keyboard, so the request is decided as in a headless run: denied at once (or approved when `permissions.unattended = "allow"`, never in a tainted session or for a request only a person's answer settles). The model is told that the goal will wait for you, and when the session ends the goal goes **`blocked`** with the action in its reason (`an action needs your approval and nobody could be asked: write (...; rule builtin.host-executed-file)`), unless the agent blocked the goal itself; a `goal_complete` claim in the same session does not send it to verification. If the session ended in an outage, the supervisor waits the outage out first and then blocks the goal. Control, bidirectional and invisible characters in the reason are written out (`<U+202E>`) wherever it is shown. Add an `allow` rule or a `[[permissions.relax]]` entry if it should run, or resume the goal from the TUI to be asked, then `atrox goal resume ID`.

- **The goal files are memory files.** `.agent/goals/<id>/goal.md` and `verify.sh` are covered by the rule and the manifest above, and mounted read-only in the container. On top of that the supervisor never uses the workspace copy: when a goal is created or approved, its definition and `verify.sh` are copied to `<home>/goals/<workspace id>/<id>/`, and that pristine copy is what builds the prompts and what runs as the verifier, in a fresh one-off container with nothing of the agent's in it (see `docs/SECURITY.md`, "What a goal's verifier trusts"; `--pin` adds hash checks of the files the agent must not change). A workspace copy that differs is reported (`goal.definition_changed`, audit record `goal.tampered`) and restored. To change a goal, pause it, edit the files and run `atrox goal approve ID`: it shows the diff and asks.
- **Completion is the verifier's, not the model's.** `goal_complete` is a claim; only an exit status 0 of the pristine `verify.sh` completes the goal. A goal without `verify.sh` completes only when you confirm it (`atrox goal confirm`).
- **Taint is sticky for the goal.** Once a work session of a goal is tainted, every later session of that goal starts tainted (inherited), although each starts from a fresh context: the tainted session may have written what it read into the workspace. Its todo list is then no longer inlined into the next prompt (as for tainted handoff entries), and the verifier's output is always framed as data. A new goal starts clean.
- **Budgets.** Sessions count work sessions started; tokens count every model response of the goal's sessions (the turn's, the explore helper's, compaction and handoff requests), persisted as each completes, so a crash loses none. Wall-clock time runs from the goal's start to its deadline; time spent paused or blocked is added back, time a goal spends active without a running supervisor (after a crash, until you resume it) is not. Approving a changed `wall_clock` moves the deadline by the difference. **Outages do not count against the agent:** a session that ends because the model server or the sandbox is not there, or a verifier that cannot start, uses up no session and is not a session without progress; the supervisor waits with back-off and health checks (`goal.waiting_for_infrastructure` warnings) until they are back or the wall-clock budget runs out. A goal that runs out of a budget fails. Only such a failure can be undone, and only explicitly: `atrox goal extend ID --sessions/--tokens/--wall-clock` adds to the budget (it becomes the approved definition) and moves the goal back to `active` (audit record `goal.extended`); `atrox goal resume` then carries on.
- **Audit.** Every transition (`goal.transition`), verifier run (`goal.verified`), creation, approval, extension and tampering report is in the audit log; what you did has actor `user`, the supervisor's own decisions actor `rule` with rule id `goal.supervisor`.
- **One writer per workspace.** While a goal's supervisor works, its sessions are the workspace's only writer. The TUI supervises a goal in its own process (`/goal start`, `/goal resume`) with its status above the prompt, or, when another process already holds the goal (`atrox goal resume` in another terminal), follows that one instead of starting a second supervisor (`/goal watch`; a goal started elsewhere is also picked up on its own). Either way the chat is read-only until the goal ends, and the TUI's session hands the workspace over: its end then neither checks the files nor ends the goal's processes, and its next turn takes the workspace back. The session itself enforces this: once it has stepped aside it starts no turn (typed, queued, `/continue`, plugin commands) while any goal's supervisor runs in the workspace, and it takes the workspace back only when none does. Only one goal runs per workspace: a supervisor holds a workspace-wide lock (`supervisor.lock` under the goals' directory), and `/goal start`/`resume` refuse a second goal. Every holder of the integrity manifest re-reads it from disk before using it and changes it under a lock (`manifest.lock`), so the goal's witnessed memory writes count for the TUI's session afterwards, and a check never sees one half done (`docs/SECURITY.md`). Closing the TUI pauses a goal it supervises; if the supervisor does not stop within a minute it is stopped hard and the goal is then paused as `/goal pause` would, which stops its background jobs. Approvals of a goal supervised by another process are asked there, not in the TUI.

## Answering an approval request

The request (`approval.requested`) carries the exact tool name and arguments, plus the rule that asks and why. The answers:

| Answer | Effect |
|---|---|
| Allow once | This call runs. |
| Allow for this session | This call runs, and you are not asked again in this session: for an always-ask or ask rule, only for a call with the very same arguments; for a default question ("may `write` edit files?"), for that tool. |
| Deny | The model is told the call was refused. |
| Deny with feedback | The model is told what you wrote, so it can do something else. |

An unanswered request is denied after `engine.approval_timeout_s`. In a run where nobody can be asked (headless), requests are denied at once with a message saying so; `permissions.unattended = "allow"` approves them instead.

## Guardrails master switch

`atrox --no-guardrails`, `guardrails.mode = "off"` in the **user** config, or `ATROX_GUARDRAILS__MODE=off`. For abliterated models and fully trusted setups. No project file can set it, trusted or not.

With guardrails off the policy allows every action: no prompts, no rules, no always-ask classes, no taint gating, no memory-file protection. Taint is still tracked and reported.

What stays on: the sandbox (unless you separately choose the host backend), snapshots and undo, the audit log (every call is still recorded, with rule `guardrails.off`; if a record cannot be written, an `error` event says so and the call still runs), the loop guard, and the step, token and time caps. The state is announced by a `policy.mode_changed` event with `guardrails: "off"` and a `warning` with code `guardrails.off`; front ends show a persistent "GUARDRAILS OFF" indicator, and every `tool.approved` carries `by: "guardrails_off"`.

A project config cannot turn guardrails off or choose the host backend, whether you trusted the project or not, and the model cannot either.

## Hooks

Hooks are commands you configure that run on your machine at points of a session, with the contract of Claude Code's `hooks` settings, so existing hook scripts work unchanged where the meaning carries over: the same event names, matchers, JSON on standard input, exit 2 to block, and JSON output (`decision`, `reason`, `continue`, `stopReason`, `systemMessage`, `hookSpecificOutput` with `permissionDecision`, `additionalContext`, `updatedInput`).

```json
{"hooks": {"PreToolUse": [{"matcher": "bash",
  "hooks": [{"type": "command", "command": "$CLAUDE_PROJECT_DIR/.claude/hooks/no-push.sh", "timeout": 10}]}]}}
```

- **Where:** your `~/.atrox/hooks.json`, and in a project `.claude/settings.json`, `.claude/settings.local.json`, `.codex/hooks.json` and `.atrox/hooks.json`. Hooks from every file run.
- **Project hooks need your approval of that exact definition.** It is pinned to a fingerprint of the event, matcher, command, arguments and shell *and of the content of every project file the command names* (the scripts it runs), kept in `~/.atrox/hooks/trust.json` outside every project; any change to the definition or to one of those scripts waits for approval again. See them with `atrox hooks list` and approve with `atrox hooks trust [ID ...]` (the front ends use `Session.pending_hooks()` / `Session.approve_hooks()`; an approval takes effect from the next hook event). A hook (yours too) whose project script changes during a session is not run and counts as a block. The pin covers only the files the command line names directly (`python3 tools/hook.py`, `$CLAUDE_PROJECT_DIR/scripts/check.sh`): a module such a script imports, a file it sources or reads, or a program it finds on `PATH` is not pinned, so keep hook scripts self-contained or outside the project. Scripts of a hook approved during a session are protected from that moment on. Writing to such a script, or naming it in a shell command, is `builtin.host-executed-file` (always asks).
- **Plugin hooks** (`hooks/hooks.json` of an installed plugin) were approved with the plugin at install, whose whole tree is pinned by hash: they run after your own hooks while the plugin is unchanged, and not at all once any of its files changes (`atrox plugin update` shows the difference and asks again). The check is made right before every run, not only at session start: the files the hook names are hashed again and the rest of the plugin is compared by its file listing (re-hashed in full when that differs), so a plugin changed mid-session is blocked like a changed project hook script. Plugin MCP servers get the same check before every start and restart. A hook gets the plugin's options as `CLAUDE_PLUGIN_OPTION_<KEY>` and `ATROX_PLUGIN_OPTION_<KEY>`, plus `PLUGIN_ROOT` / `PLUGIN_DATA` and their `CLAUDE_` spellings. Sensitive option values are kept in `~/.atrox/plugins/secrets/secrets.json` (owner-only, like the MCP OAuth tokens), never in `installed.json`, and are redacted from hook events.
- **They run on the host,** not in the sandbox: they are your programs. Every program (`bash`, `python3`, ...) is resolved to an absolute path from `PATH` alone; the current directory, relative `PATH` entries and anything inside the project are never searched, so a `bash.bat` planted in a repository never runs. Hooks inherit your environment, as in Claude Code, so a project hook you approve can read the secrets in it; secret-looking values are kept out of hook events. Payload on standard input; environment plus `ATROX_PROJECT_DIR` and `CLAUDE_PROJECT_DIR` (the project root, also the working directory). The shell form runs through bash (Git Bash on Windows, or PowerShell without it; `"shell": "powershell"` chooses it), which expands `$VAR`; the exec form (`"args": [...]`) runs the program directly and ATROX expands `${VAR}` / `${VAR:-default}` per argument. Time limit 60 s by default, at most 600 s; all matching hooks run at once; cancelling (Esc) kills them.
- **A hook can only add restrictions:** `deny` (or exit 2) denies, `ask` asks, `allow` changes nothing (the policy decides as if the hook had not answered). A hook cannot turn a deny or an ask of the policy into a yes.
- **With guardrails off hooks still run.** Their denials hold; an `ask` is allowed, because nothing is asked with guardrails off.
- Other events: `UserPromptSubmit` can block a prompt or add context; `SessionStart` adds context; `PostToolUse` / `PostToolUseFailure` add feedback and context to the result; `Stop` can keep the turn going by blocking with a reason (at most 8 times in a row; context alone does not); `PreCompact` can hold back a compaction; `Notification` fires when an approval is waiting; `SessionEnd` when the session ends. `continue: false` ends the turn. Everything a hook says to the model passes the same output cap as a tool result.
- Every hook decision is published (`hook.blocked`) and written to the audit log (`hook.decision`, actor `hook`).

## The explore helper

The `explore` tool hands a question to a read-only helper agent with a fresh context (`atrox.engine.explore`). The tool itself changes nothing, so it runs in every mode, `plan` included. The helper's own calls are decided like the main agent's, with these restrictions on top:

- **Read-only tools only:** `read`, `grep`, `glob` and a restricted `bash`. That `bash` is an allow-list: `ls`, `cat`, `head`, `tail`, `wc`, `file`, `stat`, `tree`, `grep`, `rg`, `find` (no `-exec`, `-execdir`, `-ok`, `-delete`, `-fprint*`, `-fls`), `git log`/`show`/`diff`/`status`/`grep`/`ls-files`/`blame`/`rev-parse` (no option before the subcommand such as `-c`, no aliases, no `--output`, `--ext-diff`, `--textconv` or pager), `cd` and `pwd`, called by bare name from the sandbox's `PATH` (`./ls`, `bin/grep` and `/tmp/cat` are refused), joined by pipes, `&&` or `;`. No `sed`, `awk`, pagers, interpreters or network tools, no redirection into a file, no variable assignment. git's repository settings that run programs (fsmonitor, pager, external diff, textconv, hooks) are switched off for its commands. Anything else is denied before the policy is asked (rule `explore.read_only` or `explore.read_only_command`) with a message that lists what the helper can use. It has no `explore` tool of its own and no memory tools.
- **No shell on the host:** with the host backend the helper has `read`, `grep` and `glob` only. Its `bash` is decided as a shell command in any case, never by the read-only default: on the host a shell command asks.
- **Your PreToolUse hooks run for the helper's calls too**, and can only deny: a hook's deny, its ask, a replacement of the arguments or `continue: false` all deny the call (rule `hook.pre_tool_use`).
- **Nobody is asked:** a call the policy would put before you is denied for the helper (rule of the policy, reason "the explore helper cannot ask"). The main agent can still make that call itself and ask you.

Taint works the same way: the session's taint gates the helper's calls, and what the helper ran taints the session (see [Tainted sessions](#tainted-sessions)). The helper's calls are relayed when its report comes back, so within one exploration a tainting read does not yet gate the helper's later calls; with read-only tools and no network that changes little, and the main session is tainted before it reads the report. Deny rules, always-ask rules and the audit log apply to the helper's calls as to any other: they are recorded under the main session, with the helper's call ids. Configure the helper under `[explore]` (`enabled`, `max_steps`, `max_tokens`, `max_seconds`, `report_max_tokens`, `concurrency`, `agents_md`).

**Plugin agents** run on the same machinery. A plugin's subagent definition runs only if every tool it lists is read-only (`Read`, `Grep`, `Glob`, `LS`, `Bash`; a `Bash(...)` pattern means the restricted `bash` above, whatever the pattern says); the others are listed by the plugins overview as unsupported and never run. The model reaches them through the `agent` tool, which is always deferred in the tool catalogue (find it with `tool_search`, run it with `call_tool`), so the plugins' descriptions never enter the prompt prefix. Each agent gets only the read-only tools its definition names, a fresh context, the helper gate above (denials name the agent: "agent `kit:auditor`"), the `[explore]` caps and the helper slots `explore` uses. Its prompt is the plugin's text and is treated as untrusted: ATROX's own rules come first and the plugin's words follow in a fence (see below), as guidance on how to do the task; they cannot widen the tool set, and the gate, not the prompt, keeps the agent read-only. Unlike `explore`, the `agent` tool's result counts as an untrusted source: a report shaped by third-party instructions taints the session, as an MCP tool's output does (mark it trusted with `trusted_sources = ["agent"]`), and the calls the agent ran are relayed as well. Turn plugin agents off with `[plugins] agents = false`.

**Plugin slash commands** (`/kit:review` in the TUI) are third-party templates too, so their text never reaches the model as your own words. The message says that you ran the command and quotes the rendered template in a fence: `<<< BEGIN PLUGIN-PROVIDED CONTENT from kit:review (plugin command) >>>`, every line prefixed with `| `, then `<<< END PLUGIN-PROVIDED CONTENT >>>`. Inside the fence line endings are normalised, invisible format characters are dropped, and a line that reads like a fence marker after NFKC normalisation, case folding and mapping dash and bracket lookalikes is replaced by a note. The message is kept like that in the session file, so a resumed session shows where it came from. Running a plugin command also taints the session (source `plugin_command:<plugin>:<command>`), like reading an untrusted tool's output; lift it for plugins you trust with `trusted_sources = ["plugin_command:kit:*"]`. The fence makes the provenance plain to the model; it is not a boundary by itself: the gates and the taint are.

## Audit

Every decision is appended to the hash-chained audit log under the ATROX home: the decision, the rule id, the approver (for a person's answer), the mode, the guardrails state, the tool, a bounded description of the target and the SHA-256 of the exact arguments. If the audit log cannot be written while guardrails are on, the call is denied: nothing runs unrecorded. With guardrails off nothing blocks: the failure is published as an `error` event with code `policy.audit_failed` and the call goes ahead.

## Limits

The shell classifier is a tripwire, not a boundary. It reads text; it does not run a shell. It asks about what it does not understand, but some things it cannot see at all: a program it has no entry for (`aws s3 cp`, `hg push`), an alias defined in a file, a script file (`bash push.sh`, `make push`, `python push.py`), code in another language beyond the usual forms above (`importlib.import_module('sub' + 'process')`, a value passed through a function or a data structure, `awk 'BEGIN{system(...)}'`), a path assembled inside such code, and what `git pull`, `git checkout`, `tar xf` or `unzip` put on disk. `curl -G -d` and `curl -H @file` send data in a GET, which the open network allows anyway. It makes the usual form of an outward action visible to you with its exact text. What contains a hijacked model is the sandbox, its network profile, and the absence of your credentials in it.

In a headless run (`atrox -p`) nobody can be asked, so a question is a denial: the model is told that the action needs a person. To let the rest through, add `allow` rules, or set `permissions.unattended = "allow"` if you accept every question unseen.

A path component that looks like a Windows short name (`VSCODE~1`, `WORKFL~1`) always asks, for `write` and `edit` too: on a host file system with 8.3 names it may open a protected directory, and which one cannot be known from the text.

Path checks resolve symbolic links in the sandbox before deciding, but a link swapped in between the check and the write is not seen. Inside the container this gives the model nothing its shell does not already give it. With the host backend there is no container, so shell commands ask by default.
