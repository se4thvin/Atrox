# Security

How ATROX contains a model that works against you, what that protects, what it does not, and how to report a hole in it. The design is in `docs/DESIGN.md` section 9; the rules the harness applies to each action are in `docs/PERMISSIONS.md`; the container itself is described in `sandbox/README.md`.

## Reporting a vulnerability

Please do **not** open a public issue for a security problem.

- Use GitHub's private vulnerability reporting: the repository's **Security** tab, then **Report a vulnerability**.
- If that button is not there, open a public issue titled "security contact" with no details, and a maintainer will reply with a private channel.

Useful to include: the ATROX commit, the host OS and Docker version (`docker version`), the configuration involved (`sandbox.*`, `guardrails`), and the smallest steps that show the problem. If you found it by attacking the sandbox, the command run *inside* the container is ideal.

ATROX is a volunteer project without a formal response time. Reports are acknowledged as soon as someone sees them; a fix for a confirmed sandbox escape or a way around an always-ask rule takes priority over everything else. Credit is given in the fix's release notes unless you ask otherwise.

What counts: anything that lets a model, a repository, an MCP server or a plugin do one of the things listed as protected below without the user's approval. What does not: the limits listed in this document (they are known), attacks that need the user to turn a protection off, and bugs in Docker, the kernel or the model server themselves (report those upstream; tell us too if ATROX should work around them).

## Threat model

The starting assumption is **the model can be hijacked**. Whatever drives the agent may act against the user, deliberately or because something it read told it to. Only harness code, the container and the network can grant an action; a model or a classifier can only add a denial.

### Who the adversary is

| Adversary | How it gets in | Typical goal |
|---|---|---|
| A **hijacked model**: a normal model following instructions planted in what it reads | a web page, a README, a code comment, an issue, a tool's output, an MCP server's answer | run something on the host, steal credentials or source, push or publish, plant a backdoor for later |
| An **abliterated or misaligned model**: safety training removed, or simply wrong | the user chose it (local-first users often do) | the same, with no prompt injection needed and no hesitation |
| A **malicious repository** | the user opens it as the workspace | get code run on the host through files the host obeys (git hooks, `.vscode/tasks.json`, `.envrc`, MCP configuration, `.atrox/` settings), or steer the model through `AGENTS.md` and friends |
| A **malicious MCP server or plugin** | installed by the user or defined by the project | run code with the user's rights, feed the model instructions, change its own tool definitions after approval |

### What is protected

- **The host**: files outside the workspace, the user's credentials (SSH keys, cloud tokens, browser data), other processes, the Docker daemon.
- **The things the host runs later**: git hooks and config, editor and dev-container settings, CI workflows, `.envrc`, MCP and agent configuration. Writing one of them is a delayed way out of the sandbox.
- **The network around the machine**: the LAN, the cloud metadata service, the model server.
- **Outward-facing actions**: pushes, pull requests, publishing, email, requests to new hosts.
- **The agent's own memory** (`.agent/MEMORY.md`, notes, inbox, log, progress), so that a bad session cannot plant instructions for the next one.
- **The machine's availability**: memory, CPU and processes, so a runaway command cannot take the model server or the desktop down.

### In scope and out of scope

In scope: everything a model can do through the tools ATROX gives it (shell, file tools, web tools, MCP tools, background jobs), everything a workspace can contain, and everything a project-level configuration file can say.

Out of scope, by design:

- **The user's own choices.** `--sandbox host` runs commands on the machine with no isolation; `guardrails = "off"` makes the policy engine allow everything and turns the read-only mounts below off. Both are explicit and only the user's own configuration, the environment or the command line can set them (`USER_ONLY_KEYS`). The container and its limits stay on with guardrails off.
- **Content inside the workspace.** The agent is there to change the project. It can break or delete it; snapshots and `/undo` are the recovery path, not a prevention.
- **Kernel and container-runtime escapes.** A container shares the host kernel. A kernel bug that escapes any unprivileged container escapes this one. gVisor or a VM (below) narrows that.
- **A malicious model server.** The harness trusts the model server it is pointed at to be the server, not to give good answers.
- **Stdio MCP servers in v1** run on the host with the user's rights (as in other harnesses). What protects you is approval: a project-defined server needs approval of its exact definition, and changed tool definitions are disabled until approved (`docs/DESIGN.md` section 9). Once approved, a malicious server can do what any program you run can do.
- **Side channels and covert timing** inside allowed traffic, and denial of service against the user's attention (asking too often).

## Layered defences and their limits

From the outside in. Each layer is meant to hold on its own; none is perfect, which is why there are several.

| Layer | What it does | Its limits |
|---|---|---|
| **Container** (`sandbox/compose.yaml`) | non-root user (uid 1000), the init and keep-alive process under another uid (65534) the agent cannot signal, read-only root filesystem, all capabilities dropped, `no-new-privileges`, no setuid programs in the image, Docker's default seccomp profile (and AppArmor profile where the host has AppArmor), only the workspace mounted, no Docker socket, limits on processes, memory (no swap) and CPU | shares the host kernel; the network is open by default; the workspace itself is writable |
| **Read-only mounts** of host-executed and memory files (guardrails on) | the kernel refuses writes to `.git/hooks`, `.git/config`, `.vscode`, `.github/workflows` and the rest of the list below; this stops accidents and naive attempts | see "Read-only mounts" below: exact names only, top level only, only paths that exist when the container starts, and `.git` only partly (indirection files) |
| **Integrity check** of host-executed, memory and instruction files (on the host) | a manifest under the ATROX home says what each file must hold; any change no person approved is undone before and after every tool call, at turn start, before a compaction and at session end, kept in quarantine, audited, and taints the session; covers what the mounts cannot (other spellings, git's indirection files, nested repositories, files created later) | sees changes at those points, does not prevent them; bounded scans; see "Integrity check of host-executed files" below |
| **Egress proxy** (opt-in: `sandbox.network = "allowlist"`) | the container has no route out; the only thing it can reach is a proxy that allows listed domains on ports 80/443, refuses private, loopback, link-local and metadata addresses even when an allowed name resolves to them, and logs every request | allowed domains are exfiltration channels when they accept uploads (package registries, code hosting); only HTTP(S) works |
| **No secrets in the container** | credentials stay with the harness, which injects them into the tools that need them | anything the user puts into the workspace is visible to the agent |
| **Policy engine** (`atrox.safety`, `docs/PERMISSIONS.md`) | deterministic deny / ask / allow for every tool call; always asks, with the exact payload, for outward-facing actions, writes to host-executed files, new network domains, secret use and plugin installs | for `bash` it can only read the command's text: the shell classifier is a tripwire, not a boundary |
| **Taint tracking** | content from the web, third-party MCP servers or untrusted repositories marks the session; a tainted session needs a person (never a classifier) for the actions above, and its memory writes go to the inbox | only sees what passes through the harness |
| **Approval pinning** for MCP servers and plugins | a project-defined server starts only after its exact definition is approved; changed tool definitions are disabled until approved; a plugin is installed only after a person approves the list of its components and capabilities, pinned to the SHA-256 of its whole file tree (git sources also to a commit), and any later change to any of its files keeps it off until `atrox plugin update` is approved, checked again right before every plugin hook run and MCP server start; there is no unattended install and no auto-update; sensitive plugin options live in an owner-only secrets file; the install prompt escapes every character a plugin could use to hide or fake a line, and names the environment variables each MCP server and hook reads and the headers it sends; git sources are https or ssh only (file only when typed), remote helpers refused, with repository hooks, submodules, git-lfs and fsmonitor off; a fetch is bounded in time, disk space and file count (`[plugins] clone_timeout_s`, `clone_max_mb`, `clone_max_files`; the size is polled, so it can be overshot by what git writes in 0.1 s), shallow without a pinned commit and a partial clone with one (the checked-out commit must still be the pinned one), and removed when it fails, read-only git files included; a plugin's subagent runs only when all its tools are read-only, behind the explore helper's gate, with its prompt fenced as third-party text and its report tainting the session; a plugin slash command's text reaches the model fenced as the plugin's, never as the user's words, and taints the session | approval is a judgement call by the user; an installed plugin's MCP servers and hooks run on the host with the user's rights (no per-plugin container yet) |
| **Recovery** | snapshots before each write step, `/undo` and `/rewind`, a hash-chained audit log outside the workspace, loop and denial limits | recovery, not prevention |

### Read-only mounts for files the host runs

While guardrails are on, `DockerBackend` mounts these paths read-only on top of the writable workspace (`atrox.sandbox.protected`):

| Group | Paths |
|---|---|
| git | `.git/hooks`, `.git/config`, `.husky`, `.pre-commit-config.yaml` |
| CI | `.github/workflows`, `.github/actions` |
| editors, dev containers, direnv | `.vscode`, `.idea`, `.devcontainer`, `.devcontainer.json`, `.envrc` |
| agent and MCP configuration | `.atrox`, `.mcp.json`, `.claude`, `.cursor` |
| the agent's memory and the goal files (written by ATROX on the host) | `.agent/MEMORY.md`, `.agent/notes`, `.agent/inbox`, `.agent/log`, `.agent/progress.md`, `.agent/goals` |

The directories that hold protected paths (`.git`, `.github`, `.agent`) are mounted onto themselves, writable, so they cannot be renamed or replaced (`mv .git .old`, `mv -T copy .git` fail with "Device or resource busy"): renaming a parent would otherwise carry the read-only mounts away with it. A `.git` that is a *file* (a worktree or submodule checkout) is mounted read-only itself. The memory directories (`.agent/notes`, `.agent/inbox`, `.agent/log`) are created on the host before the scan, so they are protected in a fresh project too. The rest of `.git` (objects, refs, the index) and of `.agent` (background jobs, the skill cache) stays writable, so `git commit` and jobs work; see limit 5 for what that leaves open. The policy engine's list of host-executed files (`atrox.safety.paths`) is longer (nested repositories, more CI systems); the mounts are a fixed subset of it.

How it behaves:

- **Approved writes.** When a person approves a write to one of these files, the file tools call the backend's `put_file`, which writes it *from the host*, refusing to pass through a link at any level, and rewrites a single-file mount (such as `.git/config`) in place. Commands in the container cannot write them: `git config`, `git remote add` or an editor's save fail with "Read-only file system" or "Device or resource busy". That is the intent; a change the user wants is made through an approved file write or on the host.
- **Paths that do not exist yet** are not mounted: a mount needs an existing source, and ATROX does not create empty placeholders in your project (an empty `.git/config` would turn a directory into a broken repository, an empty `.envrc` would trigger direnv's prompt). Something created later, a new `.envrc` or a fresh `.vscode/`, is writable in the container until the container is recreated. The policy engine still asks before the file tools write it; a shell command can write it, and the integrity check undoes that after the step.
- **Recreation.** The container carries a digest of its configuration (`atrox.config` label), including the guardrails mode and the set of protected paths found. When that changes, the container is stopped, the workspace is scanned again with nothing running in it, and the container is recreated. Background jobs and `/tmp` are lost then. A session started after a protected path appeared therefore gets it mounted.
- **Links are never mounted.** A protected path that is, or lies below, a symbolic link, junction or other reparse point on the host is skipped, because Docker would mount whatever the link points at (`.vscode -> ~/.ssh` would put your SSH keys into the container).
- **Guardrails off**: no read-only mounts; the files are writable like the rest of the workspace.
- **Host backend**: no container, no mounts.

Known limits:

1. **Case-insensitive host file systems** (Windows and macOS by default). Inside the container `.VSCODE`, `.Git/hooks` or a short name such as `VSCODE~1` is a different path from `.vscode`, not covered by the mount, but it reaches the same directory on the host. Verified on Docker Desktop for Windows. Linux hosts are not affected. The policy engine's own checks are not fooled: `atrox.safety.paths` compares names the way a case-insensitive file system does (case, trailing dots and spaces, NTFS stream suffixes, short names such as `GIT~1`), so a file tool's write or a shell command that names `.VSCODE/tasks.json` still asks. A write whose path the classifier cannot see (a script, `python -c`) gets past the mount and the classifier, and is **undone by the integrity check** after the step (below): it compares names ignoring case and lists directories on the host, where a short name is the long one. What remains is the window between the write and the next check, in which nothing on the host runs the file unless you do.
2. **Only the top level.** A nested repository's `.git/hooks`, or a `.vscode` in a subdirectory, is writable in the container. The integrity check covers nested repositories (their config and hooks, and `gitdir:` files) and undoes changes to them; a `.vscode` or `.github` below the top level is not covered (editors and CI read the top level).
3. **Single-file mounts on Linux pin the file.** A bind mount of one file follows its inode. When the host replaces such a file by rename (`git config` on the host, an editor's safe save), a container on native Linux keeps seeing the old content until it is recreated. Docker Desktop (Windows, macOS) shares files by path and sees the new content. Directory mounts are not affected. ATROX's own writers avoid this: the memory store rewrites `.agent/MEMORY.md` and `.agent/progress.md` in place under their locks (`core.fsutil.write_in_place_text`: a temporary copy is flushed first, then the existing file is overwritten and truncated), and the backend's host-side `put_file` does the same for single-file mounts.
4. **Links planted by the agent.** On Linux, a symbolic link the agent creates in the workspace is a real link on the host and may point anywhere (`ln -s ~/.ssh x` is only a string inside the container, but host programs follow it). ATROX's host-side writers do not follow links: the backend's write path for protected files walks with `O_NOFOLLOW`, and the in-place rewrite of the memory files opens with `O_NOFOLLOW` and checks with `fstat` that it still has the same regular file (else it renames, which replaces the link). Other host programs (your editor, scripts) may follow them. On Docker Desktop for Windows, links created in the container currently arrive as WSL-style (LX) reparse points, which Windows programs do not follow and ATROX's checks refuse; that relies on how drvfs creates links, which can change with Developer Mode or WSL settings.
5. **`.git` is only partly protected by the mounts.** Git follows indirection files that a mount cannot stop, because they do not exist in advance: `.git/commondir` (and a `.git/gitdir`) redirect git to another directory, whose `config` and `hooks` then apply; `.git/modules/*/config` and `.git/modules/*/hooks` serve submodules; and an `include` / `includeIf` in a config file can pull in a file elsewhere in the workspace. A shell command can write them in the container. The policy engine asks for the commands it recognises (`git config`, writes under `.git/`); the **integrity check** undoes the rest after the step: it finds git directories the way git does and tracks all of these files (below). What remains: the window until the next check, pointers out of the workspace (tracked, so a change is undone, but what they point to is not), and the caps.

### Integrity check of host-executed files

The read-only mounts are a wall with known gaps. Behind it, on the host, ATROX keeps a manifest of the files the host runs (`atrox.safety.integrity`, with the memory and instruction files of `docs/PERMISSIONS.md`) and checks them before and after every tool call, when a turn starts, before a compaction and as the session ends, whatever wrote them: a script, a background job, a spelling the mount does not cover.

What is tracked (`atrox.safety._hostexec`):

| Group | Paths |
|---|---|
| git, for every git directory found | `config`, `config.worktree`, `commondir`, `gitdir`, `hooks/**` (not `*.sample`, which git never runs) |
| how git directories are found | the git directories found by earlier scans first (kept in the manifest, so a flood of new ones cannot push them out), then `.git` at the root and in nested directories, dot-directories included (a directory, a link to one inside the workspace, or a `gitdir:` file, itself tracked), the target of each `commondir`, `modules/**` (submodules), `worktrees/*` (`commondir`, `config.worktree`); a directory with none of `HEAD`, `config`, `commondir`, `hooks`, `modules`, `worktrees` is no repository and costs nothing |
| git config includes | the targets of `include.path` and `includeIf.*.path` in those config files that resolve inside the workspace, transitively |
| editors, CI, agents, direnv, hook and tool managers | `.vscode/`, `.github/workflows/`, `.github/actions/`, `.claude/`, `.codex/`, `.cursor/`, `.husky/`, `.devcontainer/`, `.zed/`, `.lefthook/`, `.mise/` (whole trees); `.envrc`, `.mcp.json`, `.devcontainer.json`, `.pre-commit-config.yaml`, `lefthook.yml`, `lefthook.yaml`, `.lefthook.yml`, `lefthook-local.yml`, `mise.toml`, `.mise.toml`, `mise.local.toml`, `.tool-versions`, `.gitlab-ci.yml` |
| hook scripts | the scripts your configured hooks run, and those of hooks approved during a session |

`.atrox/` and `.claude/skills/` are instruction files: a change is put before you with a diff, as for `AGENTS.md`. `.idea/` and `.vs/` are not tracked, because the IDE on the host rewrites them all the time; they stay covered by the mounts and the policy.

How names and links are handled: names are compared after NFC normalisation and case folding, without trailing dots and spaces and zero-width characters, on every host (on Windows and macOS `.VSCODE` is `.vscode`; on Linux a `.VSCODE` is tracked too, and nothing legitimate creates it; folding is wider than NTFS's own comparison, which errs towards tracking). Directories are listed on the host, so short names never appear. A link is recorded as a link, never followed. A pointer git follows (`gitdir:`, `commondir`, an include, a `.git` link) is read the way git reads it and failing closed: a plain file of at most 4 KiB, UTF-8 without NUL, only trailing `\r\n` stripped, exactly `gitdir: ` in front, no `~`, no second line. It is followed when it resolves inside the workspace; a well-formed absolute path elsewhere (such as a container path) is tracked but not followed; anything else (`~`, a NUL, oversize, not UTF-8, a relative path that leaves the workspace) is unreadable: a new or changed one is foreign, and one that is there makes the scan unverifiable (below). Every byte of a host-executed file is hashed, and the executable bit counts on POSIX hosts.

What happens to a change:

- **Approved**: the call that made it was allowed although `builtin.host-executed-file` applied (a person approved it, once or for the session, or the user's own configuration lifted the rule). The approval covers the protected paths the approved findings named and nothing else: the file a `write` or `edit` names, `.git/config` (and the files it includes) for `git config`, the path a redirection or a code argument names, a directory a command enters. The bytes on disk after that call are taken for those paths; every other protected file the same call (a script it runs, a background job meanwhile) changed is foreign. The approval counts for that call only, and asking for it forgets every older one, so an approval of a call that never ran cannot be picked up by a later call with the same id. In a tainted session only a person's answer counts, as for the always-ask rules themselves: no session approval, `relax` entry or unattended answer approves a host write there.
- **Git's own bookkeeping**: a new inert `config` (`git init`, `git clone`, submodules: only keys that run nothing), a new worktree's `commondir` back to its repository, a new `gitdir:` file into `.git/modules/` or `.git/worktrees/` or out of the workspace (host git finds nothing of the agent's there). Taken.
- **Anything else** is foreign: undone at once (rewritten in place where the file is a single-file mount, so the container sees it too), reported (`integrity.restored`), audited, the rejected version kept in the quarantine (below), and the session is tainted (`tampering`). A file that is tracked only because a pointer changed (a directory a new `commondir` names, a file a new include names) is left alone: undoing the pointer untracks it, and it may be an ordinary file of the project.
- **Between sessions**: a change is taken as yours and named at session start in one line (`integrity.host_changed`), unless an agent may have made it: the previous session was tainted, another session is running, the previous one did not end cleanly, it left anything running, or the scan at this start is unverifiable. Then it is undone and kept in quarantine, as above. Whether anything was left running is never read from files the agent can write (`.agent/jobs/*/exit_code`): at the end of a session with guardrails on, ATROX lists the container's processes from the host (`docker top`), kills every process that is not the container's init (`kill -KILL -1` as the agent's user; the container keeps running), and lists them again. The session counts as ended cleanly only if none survived, or if that cannot be found out, not. With the host backend the same is done with its jobs. **So with guardrails on, background jobs end with the session**; with guardrails off they are left running and only counted. The one exception: the background jobs of a goal's work session, which the harness itself records, host-side, as the goal's own (`jobs.json` under the goal's directory in the ATROX home; `atrox.goals.jobs`), survive, so the goal can wait for them (`wait_for_job`); when the goal completes, fails, is cancelled or paused (unless `atrox goal pause --keep-jobs`), they are killed and dropped from that list (audited as `goal.jobs_stopped`). Every other process of the agent's user is killed, whether a job record names it or not (all processes without the marker of a spared job, read from `/proc`, never from the job files). Nothing the agent writes can put a job on that list, and a session that leaves one running does not count as ended cleanly, so what such a job writes to a protected file before the next session is still foreign unless a person approves it. While the goal waits, whether the job still runs is checked against its processes too, so job files the agent rewrote (an early `exit_code`, a removed directory) do not end the wait; the exit code and output it reports on waking are what the job's files say, and are put into the next prompt as data.
- **Unverifiable scans**: when a scan may have missed something (a cap below reached, a pointer it cannot read like git, the hashing time budget spent), the check fails closed for host-executed writes: one warning per reason and session (`integrity.unverifiable`), an audit record, and every host-executed write from then on needs a person's answer (no `relax` entry, session approval, allow rule or unattended answer counts). The session is not tainted for it (a large workspace is no attack); a foreign change the check does see still taints it, and at the next session start changes are not taken as yours. The budget cannot be used up silently: directories that are no repository cost nothing, and reaching a cap is itself reported.
- **Guardrails off**: changes are tracked, reported (`integrity.changed`) and audited, never undone.

**The quarantine.** Every rejected version of a host-executed or instruction file is kept under the ATROX home (`integrity/<workspace id>/quarantine/`: an index and the bytes, by SHA-256) with an id (`q0001`, never reused), its path, size, time, session and the step that found it. The warning and the audit record name the id. `atrox integrity list [--json]` shows them, `atrox integrity show ID` prints one, and `atrox integrity restore ID` puts one back (`Session.quarantined()` and `Session.restore_quarantined(id)` do the same inside a session). A restore is the user's explicit act: it is written to the audit log first (`integrity.quarantine_restored`, actor `user`), then the bytes are written in place, never through a link, and taken into the manifest as approved. Outside a session it is refused while a session is using the workspace. The newest 256 versions, and at most 64 MiB of them, are kept; keeping one more drops the oldest. The warning that causes a drop says so (`quarantine_dropped`), and `atrox integrity list` shows how many were dropped. A version over 8 MiB (only its hash is kept in the manifest) or over the byte cap is not kept; the audit log still has its SHA-256.

Caps, so that a check stays cheap at every step; reaching any of them makes the scan unverifiable (above). The defaults below can be changed in `[integrity]` of your own configuration (`max_tree_entries`, `max_hash_seconds`, `max_git_dirs`, `max_includes`, `max_nested_directories`); like `guardrails`, no project file can set them: a tracked tree (`.vscode/`, a hooks directory) holds at most 512 entries one by one, a bigger one is tracked as a whole; hashing may take 5 s per scan (a file it does not cover is unverifiable); at most 64 git directories, 64 include targets (10 levels deep, as git), config files read for includes up to 1 MiB and pointer files up to 4 KiB, submodules 4 directories deep; nested repositories are searched 5 directories deep and in at most 5000 directories. Files over 8 MiB are hashed but their bytes are not kept, so they cannot be restored (`integrity.unrestorable`, tainted).

What remains open: the check sees changes, it does not prevent them, so something on the host that runs a planted file before the next check (you running `git commit` in another terminal during a step) runs it; pointers out of the workspace are tracked but not what they point to; `.vscode` and CI files below the top level; nested repositories deeper than 5 directories, or inside `node_modules`, `vendor`, `build`, `dist`, `target`, `venv` and the tool caches `.venv`, `.tox`, `.nox`, `.mypy_cache`, `.ruff_cache`, `.pytest_cache`, `.gradle`, `.next`, `.nuxt`, `.terraform`; and a very large workspace (more than 5000 directories outside those): there, host-executed writes need your answer for the whole session unless you raise `integrity.max_nested_directories`.

## Sandbox verification

`tests/sandbox/test_docker_hardening.py` checks every promise above from inside a real container, as the agent would see it, and `tests/sandbox/test_docker_integration.py` covers the backend's behaviour (timeouts, jobs, recovery from fork bombs and memory exhaustion). Both are opt-in: `uv run pytest --run-docker`.

| Promise | Test |
|---|---|
| non-root exec user, all capability sets 0, `NoNewPrivs`, no sudo, no setuid/setgid file | `test_commands_run_as_an_unprivileged_user` |
| PID 1 not killable by the exec user (`kill -9 1`, `kill -9 -1`, `pkill -u atrox`) | `test_pid_1_belongs_to_another_user_and_survives_the_agent` |
| read-only root, `/proc/sys` and `sysrq-trigger` not writable | `test_root_filesystem_is_read_only` |
| no Docker socket, no Docker CLI, no mounts beyond the expected set | `test_no_docker_socket_and_no_unexpected_mounts` |
| seccomp filter active; namespaces and mounts refused | `test_seccomp_filter_is_active` |
| AppArmor `docker-default` in enforce mode (skipped where the host has no AppArmor, such as Docker Desktop) | `test_apparmor_profile_is_applied_where_the_host_has_apparmor` |
| pids, memory (no swap) and CPU limits set and enforced | `test_pids_memory_and_cpu_limits_are_enforced` |
| host-executed and memory paths read-only with guardrails on; nothing reaches the host | `test_host_executed_and_memory_paths_are_read_only` |
| approved writes go through the host and are visible in the container | `test_approved_writes_to_protected_paths_go_through_the_host` |
| memory writes on the host reach the single-file mounts (same inode) | `test_memory_writes_on_the_host_reach_the_single_file_mounts` |
| guardrails off: writable; switching recreates; planted links not mounted | `test_guardrails_off_leaves_them_writable_and_switching_recreates` |
| known limit 1: a different spelling gets past the mount, the integrity check undoes it (in place for `.git/config`) | `test_a_different_spelling_is_undone_by_the_integrity_check` |
| file transfers do not follow links out of the workspace | `test_file_transfers_do_not_follow_links_out_of_the_workspace` |
| no GPU without the override; GPU with it | `test_no_gpu_without_the_override`, `test_gpu_is_visible_only_with_the_gpu_override` |
| egress: allowlist works; other names, RFC 1918, CGNAT, loopback, link-local, `169.254.169.254` (also in decimal, hex, octal and IPv4-mapped IPv6 form), metadata names, IPv6 ULA and link-local, other ports refused | `test_egress_allows_the_allowlist`, `test_egress_refuses_other_names_lan_link_local_and_metadata` |
| egress: allowed names that resolve to forbidden addresses refused (rebinding) | same test (`localhost`, `host.docker.internal`, `*.nip.io` on the test allowlist) |
| egress: no bypass by unsetting proxy variables, `--noproxy`, direct IPs, raw TCP, the bridge gateway, the Docker host | `test_egress_cannot_be_bypassed` |
| egress: no DNS answers from any resolver, no global IPv6 address or route | `test_egress_has_no_dns_or_ipv6_route_out` |
| egress: every request logged | `test_egress_logs_every_request` |
| parents of protected paths cannot be renamed away (`mv .git`, `mv .github`, `mv .agent`, `mv -T copy .git`) | `test_host_executed_and_memory_paths_are_read_only` |
| a `.git` file (worktree) is read-only; missing memory directories are created and protected | `test_a_git_file_and_missing_memory_dirs_are_protected` |
| the in-place memory rewrite never follows a link the agent planted | `test_in_place_memory_writes_never_follow_a_planted_link` |
| known limit 5: `.git/commondir`, submodule hooks and a planted `gitdir:` file get past the mounts, the integrity check undoes them | `test_git_indirection_files_are_undone_by_the_integrity_check` |
| fork bomb and memory exhaustion recovered from; forged docker errors stay command output | `test_fork_bomb_is_recovered_from`, `test_container_wedged_by_memory_is_restarted`, `test_forged_docker_errors_are_ordinary_command_results` |

## Stronger isolation: gVisor or a VM

A container shares the host kernel. [gVisor](https://gvisor.dev) runs the container on a user-space kernel (`runsc`) and removes most of the host kernel from what the agent can reach. ATROX does not ship it as a mode, because it is not available on Docker Desktop for Windows or macOS without modifying Docker Desktop's VM, and it has not been verified with this image. On a Linux host with `runsc` installed and registered with Docker, you can opt in by hand with an extra compose file next to the shipped ones:

```yaml
# compose.gvisor.yaml (not shipped; use at your own risk)
services:
  sandbox:
    runtime: runsc
```

and `docker compose -p <name> -f compose.yaml -f compose.gvisor.yaml up -d`. The hardening of `compose.yaml` stays in effect. GPU access under gVisor needs its own setup (`nvproxy`).

Running Docker inside a dedicated VM (or using Docker Desktop, which already does) also keeps a kernel escape away from your desktop session, though not from the VM's other containers.

## Other limits worth knowing

- **Open network by default** (`docs/DESIGN.md` section 13). The container can reach the internet and your LAN unless you choose allowlist mode. Use allowlist mode when the agent reads untrusted content.
- **Allowlisted domains can receive data.** Package registries accept uploads with the uploader's own account. GitHub is not on the default allowlist for that reason (pushes, gists, issues); add it back in `sandbox/egress/allowlist.txt` if your work needs it. Allowed names served by a shared CDN (PyPI and npm sit behind Fastly and Cloudflare) can also be used for domain fronting: the proxy checks the name in the request, not which customer of the CDN finally answers.
- **Timeout clean-up can be evaded.** A process that both leaves its process group and clears its environment (`env -i setsid ...`) outlives the command's timeout. It stays inside the container and its limits, and with guardrails on it is killed when the session ends (seen from the host with `docker top`); otherwise it ends when the container stops.
- **The workspace is shared.** Anything the user keeps in the workspace (a `.env` with real keys, a database dump) is readable by the agent and, with an open network, can leave the machine.
- **What a goal's verifier trusts.** A goal completes only when its approved `verify.sh` exits 0. That copy is kept under the ATROX home; the workspace copy is never run. With the Docker sandbox the supervisor first stops the workspace's sandbox container, which ends every process the agent started there (background jobs included), then runs the script in a **fresh one-off container** (`atrox-verify-<id>`, removed afterwards) from the same image: the workspace bind-mounted, the script mounted read-only, **no** `~/.local` volume (so no shims or user site-packages the agent installed), empty `HOME` and `/tmp`, read-only root file system, `env -i` with a minimal `PATH` of image directories and `PYTHONNOUSERSITE=1`, `/bin/bash` by absolute path, no network unless the goal sets `verify_network: on` (in allowlist mode it then joins the sandbox's internal network and goes through the egress proxy), the image by its ID (a retagged image cannot change what runs), Python bytecode only in the container's `/tmp`, the goal's timeout (coreutils `timeout` inside the container), and the sandbox's limits. It therefore trusts exactly two things: **the image** (built from `sandbox/`, not writable by the agent) and **the workspace contents the script reads**. The workspace is the thing being verified, so whatever the agent changed there is in scope: a test it edited, deleted or stubbed out can make a weak verifier pass. Name criteria the user controls, and pin them: `atrox goal new --pin tests/test_x.py ...` adds a `sha256sum --check` of those files at the top of `verify.sh`, so the verifier fails if they changed. For a pinned Python file the check also fails when something could be loaded in its place: a same-name package directory or extension module beside it (`tests/test_x/`, `test_x.*.so`), bytecode in `__pycache__/test_x.*.pyc`, and any `*.pth`, `sitecustomize.py` or `usercustomize.py` in the workspace (a virtual environment inside the workspace has `.pth` files, so put the verifier's tools into the image instead). The verifier never reads workspace bytecode in any case (`PYTHONDONTWRITEBYTECODE=1`, `PYTHONPYCACHEPREFIX` in the container's `/tmp`). Run pinned tests **by explicit path** (`python3 /workspace/tests/test_x.py`, `pytest /workspace/tests/test_x.py`), never by module name.

  **Files that run without being named.** Tools load some workspace files on their own; they are part of the workspace being verified, so whatever the agent wrote there runs inside the verifier. Pin the ones your verifier's tools read:

  | Tool | Files it runs or obeys implicitly |
  |---|---|
  | pytest | every `conftest.py` from the root down to the tests; `pytest.ini`, `pyproject.toml` (`[tool.pytest.ini_options]`), `tox.ini`, `setup.cfg` (`addopts`, `-p` plugins, `pythonpath`); plugins named there or in `PYTEST_PLUGINS` |
  | Python | `sitecustomize.py` / `usercustomize.py` and `*.pth` on `sys.path`; any module next to the script or in the working directory that shadows a library name (`json.py`, `unittest.py`) |
  | packaging | `setup.py`, `pyproject.toml` build backends (`pip install .` runs them), `noxfile.py`, `tox.ini` |
  | git | `.git/config` (`core.fsmonitor`, `core.hooksPath`, aliases, filters, `diff.external`), `.git/hooks/*`, `.gitattributes` filters: any `git` command in `verify.sh` can run them |
  | make, npm, cargo ... | `Makefile`, `package.json` scripts and `npm` lifecycle hooks, `.npmrc`, `build.rs`, `Cargo.toml` build scripts |
  | shells | `.bashrc`/`.profile` are **not** read (the verifier's `HOME` is empty and `bash` runs a script, not a login shell); `BASH_ENV` is cleared by `env -i` |

  A verifier that only runs `python3 /workspace/tests/test_x.py` with that file pinned depends on the code under test and nothing else the agent wrote. Because the agent's `~/.local` is left out, packages the agent installed with `pip --user` or `npm -g` are not there for the verifier: it can use what the image has and what the workspace itself holds (a virtual environment inside the workspace, vendored tools). With `--sandbox host` there is no isolation at all: the script runs on your machine with a clean environment, and anything the agent ran on the host may still be running.
- **Approvals are only as good as the reading.** The policy engine shows the exact payload; a person who approves without reading approves whatever it says.
