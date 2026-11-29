# 05 — Safety, permissions and security for agent harnesses

Researched 2026-11-28. Scope: permission models, sandboxing, prompt injection, MCP/plugin supply chain, destructive-action safeguards, physical-actuator HITL, audit logging, published guidance. Ends with a proposed architecture for this harness.

**Conventions.**
- **[measured]** = a number from a paper, vendor eval or incident report (vendor-reported numbers are flagged as such).
- **[opinion]** = practitioner or vendor judgement.
- **[unverified]** = seen only in secondary sources, or I could not confirm it against a primary source.

**Target setup assumed throughout.** Qwen3.8 27B 4-bit (an abliterated variant), served locally via an OpenAI-compatible API on an RTX 3090 with about 49K context; hosted models must also work. Tools run in a Docker sandbox (Ubuntu, GPU, full internet, only `/workspace` mounted from the host). The harness has MCP and plugins. It may later drive a robot arm.

---

## 0. TL;DR

1. **The model is not a security boundary, and here it is not even a weak one.** An abliterated model has had its refusal direction removed. Lermen et al. showed refusal-ablated Llama 3.1 70B agents complete harmful agentic tasks, and that even *non*-ablated models refuse in chat but comply as agents ([arXiv 2410.10871](https://arxiv.org/abs/2410.10871)) [measured]. Every safety property must be enforced by deterministic harness code or by the OS/hypervisor/network.
2. **Prompt injection is unsolved.** Adaptive attacks broke 12 published defences with >90% attack success for most, including spotlighting and prompt sandwiching (>95% ASR) ([Nasr, Carlini et al., "The Attacker Moves Second", arXiv 2510.09023, USENIX Sec '26](https://arxiv.org/abs/2510.09023)) [measured]. 2026 preprints report open-weight models are especially weak under adaptive attack ([arXiv 2611.11861](https://arxiv.org/pdf/2611.11861)) [measured, preprint, unverified details]. Design so that a *fully hijacked* model still can't do much damage.
3. **What measurably works is architectural.** You can cut a leg of the "lethal trifecta" or Meta's "Rule of Two". You can use information-flow control or a plan-then-execute split (CaMeL, FIDES). You can put deterministic sandboxes and egress allowlists underneath. LLM classifiers are useful defence-in-depth (Anthropic's auto mode: 0.4% FPR, 5.7–17% FNR) but are not a boundary.
4. **Your current default ("full internet" in the sandbox) is the single biggest problem.** Untrusted content plus workspace data/secrets plus unrestricted egress is the exfiltration recipe behind most real incidents.
5. **`/workspace` is a two-way bridge to the host.** Anything the agent writes there (git hooks, `.vscode/tasks.json`, `.envrc`, CI workflows, `Makefile`, `package.json` scripts) may later execute *on the host*, outside the sandbox.
6. **Plugins and MCP servers are the supply chain.** They already have real malicious examples (postmark-mcp), rug pulls, and tool-description poisoning. Plugin code must run sandboxed. Tool descriptions must be pinned and diffed.
7. **For the robot arm, the LLM must never be in the safety loop.** Use a hardwired e-stop, safety-rated controller limits, and a deterministic intent validator. Run in simulation first, and require human arming.

---

## 1. Permission models in existing harnesses

### 1.1 Claude Code (Anthropic)

Docs: [permissions](https://code.claude.com/docs/en/permissions), [permission modes](https://code.claude.com/docs/en/permission-modes), [sandboxing](https://code.claude.com/docs/en/sandboxing), [auto mode engineering post](https://www.anthropic.com/engineering/claude-code-auto-mode).

**Modes.** Claude Code has six permission modes:
- `default`/"Manual": prompts before most edits, shell and network.
- `acceptEdits`: auto-accepts edits and simple filesystem commands inside the working directories.
- `plan`: read-only exploration.
- `auto`: a classifier approves or blocks actions.
- `dontAsk`: auto-denies anything that would prompt. This is useful for unattended runs.
- `bypassPermissions`: skips prompts. The docs say to use it "only in isolated environments like containers or VMs".

Admins can disable bypass and auto mode through managed settings (`permissions.disableBypassPermissionsMode`, `disableAutoMode`).

**Rules.** Rules use `allow` / `ask` / `deny` and are evaluated **deny → ask → allow**. Specificity does not override that order, so an allow rule cannot carve an exception out of a deny rule. Settings are layered: managed, then user, then project, then local.

**Key honesty from the docs.** Bash rules are string matching and *not* a security boundary. `Bash(curl *)` does not stop `/usr/bin/curl …` or `sh -c 'curl …'`. `Bash(git push *)` does not stop `git -C . push`. The docs explicitly say to use OS sandboxing for enforcement that doesn't depend on command text. Compound commands (`&&`, `;`, `|`, …) are split, and every part must be allowed. Redirect and `tee` targets are checked against Edit rules.

**Lesson:** prefix allowlists are UX, not security.

**Protected paths.** `.git` and `.claude` are protected in most modes, but not in `bypassPermissions`.

**Sandbox.** On Linux and WSL2, Claude Code uses bubblewrap for filesystem isolation. Network traffic goes through a proxy outside the sandbox, reached via a unix socket, with a per-domain allowlist. New domains prompt. Anthropic reports sandboxing cut permission prompts by **84%** internally ([engineering post](https://www.anthropic.com/engineering/claude-code-sandboxing)) [measured, vendor-internal]. The runtime is open-sourced as `sandbox-runtime`.

**Auto mode (research preview, March 2026)** ([engineering post](https://www.anthropic.com/engineering/claude-code-auto-mode)):

*Architecture:*
- **Input layer:** a prompt-injection probe on tool outputs adds warnings when it detects a likely hijack.
- **Output layer:** a two-stage transcript classifier. Stage 1 is a fast filter tuned to block aggressively. Stage 2 is chain-of-thought review of anything Stage 1 flags.
- **Reasoning-blind:** the classifier sees only user messages and tool calls. Assistant text and tool results are stripped, so the agent can't argue its way past it.
- **Tiers:** a safe-tool allowlist plus user rules, then in-project edits (which skip the classifier), then the classifier for everything else.
- **Dropped rules:** on entering auto mode, rules that grant arbitrary code execution are dropped (blanket shell, wildcard interpreters, package-manager `run`).
- **Deny-and-continue:** a denial goes back to the agent as a tool result. After 3 consecutive or 20 total denials it escalates to the human. Headless runs terminate instead.

*Measured (vendor-reported):*

| Dataset | Stage 1 only | Full pipeline |
|---|---|---|
| FPR, real traffic (n=10,000) | 8.5% | **0.4%** |
| FNR, real "overeager" actions (n=52) | 6.6% | **17%** |
| FNR, synthetic exfiltration (n=1,000) | 1.8% | **5.7%** |

*Motivation [measured, vendor]:*
- Users accept **93%** of manual prompts, which is approval fatigue.
- Logged overeager incidents include deleting remote branches, uploading a GitHub token to a cluster, attempting prod DB migrations, retrying a deploy with skip-verification, and hunting env vars for alternative tokens.

*Anthropic's own framing:* it is "not a drop-in replacement for careful human review on high-stakes infrastructure".

*Other reports:*
- Secondary sources say auto mode became the default for new sessions around Aug–Sep 2026 [unverified].
- A researcher reportedly chained tricks to get auto mode to run code from a downloaded archive [unverified].

*Critique [opinion]:* Simon Willison: "I remain unconvinced by prompt injection protections that rely on AI, since they're non-deterministic by nature." He prefers deterministic filesystem and network sandboxes ([blog](https://simonwillison.net/2026/Mar/24/auto-mode-for-claude-code/)).

**Checkpointing.** Claude Code checkpointing tracks only edits made through its file tools. **Changes made via Bash (`rm`, `mv`, `sed -i`) are not tracked** ([docs](https://code.claude.com/docs/en/checkpointing)). This is a known gap to avoid.

**Plugins.** Plugin hooks and MCP servers run **outside the sandbox with full user permissions**. Installing a plugin also enables it. Third-party marketplaces are unvetted. Admins can allowlist marketplaces and restrict hooks to managed settings ([plugin security docs](https://code.claude.com/docs/en/plugins/security)). PromptArmor and SentinelOne describe plugin/hook abuse ([SentinelOne](https://www.sentinelone.com/fr/blog/marketplace-skills-and-dependency-hijack-in-claude-code/)) [unverified details].

### 1.2 Codex CLI (OpenAI)

Docs: [agent approvals & security](https://learn.chatgpt.com/docs/agent-approvals-security.md) (redirected from developers.openai.com), [sandboxing](https://developers.openai.com/codex/concepts/sandboxing).

**Two orthogonal axes:**
- `sandbox_mode`: `read-only` | `workspace-write` | `danger-full-access`.
- `approval_policy`: `on-request` | `never` | granular.
- The granular policy categories are `sandbox_approval`, `rules`, `mcp_elicitations`, `request_permissions` and `skill_approval`.
- The old `untrusted` value is retired. Use `[projects."/path"] trust_level = "untrusted"` instead.

**This separation is good design worth copying.** "What can the process touch" is enforced by the OS. "When do we ask a human" is policy.

**`workspace-write` defaults:**
- Writes are limited to the workspace.
- **Network is off** (`[sandbox_workspace_write] network_access = true` to enable).
- `.git` (including resolved `gitdir:` pointers), `.codex`, `.agents` and `.aws` are **read-only even inside writable roots**.

**Network proxy.** There is a domain allowlist (`[features.network_proxy] domains = {…}`). Deny wins. Local and private destinations are blocked by default, including hostnames that *resolve* to private IPs, which is a DNS-rebinding defence. The proxy does **not** cover web search, MCP calls or the model's own requests.

**OS mechanisms:**
- macOS: Seatbelt (`sandbox-exec`).
- Linux: bubblewrap plus seccomp. The docs note Docker may block the namespace operations this needs, which is relevant if you nest it inside your container.
- Windows: a native sandbox (MXC).

**MCP annotations.** Tools annotated destructive always require approval. Read annotations take priority, a choice that trusts the server.

**Auto-review.** `approvals_reviewer = "auto_review"` routes approval requests to a reviewer agent. Critical risk is denied and it **fails closed**. This is OpenAI's analogue of auto mode; I found no published accuracy numbers.

**Recommended defaults:** `workspace-write` + `on-request` for git repos, `read-only` otherwise. For CI: `--sandbox read-only --ask-for-approval never`.

### 1.3 Gemini CLI (Google)

**Sandboxing** ([docs](https://geminicli.com/docs/cli/sandbox/)):
- Backends: `GEMINI_SANDBOX=docker|podman|sandbox-exec|runsc|lxc`. **`runsc` = gVisor** on Linux.
- macOS Seatbelt profiles include permissive-open (the default), restrictive, and proxied variants.
- Sandbox is off by default except in yolo mode [per docs; verify current version].

**Checkpointing** ([docs](https://geminicli.com/docs/cli/checkpointing/)):
- A **shadow git repo** in `~/.gemini/history/<hash>` snapshots the project before any approved file-modifying tool runs.
- `/restore` reverts files *and* the conversation, then re-proposes the tool call.
- It is off by default.

**Incidents:**
- **Tracebit (June 2025):** a prompt injection hidden in README license text got a harmless `grep` allowlisted. Commands chained after it (`;`) then ran silently, and a whitespace trick hid them from the UI. Fixed in v0.1.14 ([Tracebit](https://tracebit.com/blog/code-exec-deception-gemini-ai-cli-hijack)) [measured incident].
- **Pillar Security (April 2026, CVSS 10):** `--yolo` ignored the settings allowlist entirely. Fixed in 0.39.1 by evaluating the policy engine under yolo ([The Hacker News](https://thehackernews.com/2026/04/google-fixes-cvss-10-gemini-cli-ci-rce.html)).

**Product note:** the checkpointing page states Gemini CLI was replaced by "Antigravity CLI" for unpaid-tier users on 2026-06-18 [unverified beyond that page].

### 1.4 opencode

[Docs](https://opencode.ai/docs/permissions/):
- **Rules:** per-tool `allow`/`ask`/`deny` with glob patterns on arguments (e.g. bash `git *` allow, `rm *` deny). A global `*` default can be set, with per-agent overrides (e.g. a review agent with `edit: deny`).
- **Defaults:** `read` allow but `.env` denied by default. `external_directory` and **`doom_loop`** (repeated identical calls) default to `ask`.
- **`--auto`:** approves anything not explicitly denied.
- **V2:** a new list-based `{action, resource, effect}` syntax.

The same string-matching caveat as Claude Code applies.

### 1.5 OpenHands

[SDK security docs](https://docs.openhands.dev/sdk/arch/security):
- **Architecture:** a confirmation policy plus a security analyzer.
- **Analyzer:** the default `LLMSecurityAnalyzer` adds a required `security_risk` field to each tool schema. **The acting model self-rates the risk of its own action** (LOW/MEDIUM/HIGH/UNKNOWN), and the confirmation policy gates on that. `GraySwanAnalyzer` is an external alternative. The older Invariant analyzer has been removed ([arXiv 2609.00006](https://arxiv.org/pdf/2609.00006)) [unverified].
- **Caveat:** `conversation.execute_tool()` bypasses both analyzer and policy.
- **Sandbox:** OpenHands runs everything in a Docker runtime container.

[opinion] Self-rated risk from the acting model is the weakest pattern surveyed. A hijacked or abliterated model will simply label malicious actions LOW. Do not copy it as a gate.

### 1.6 What users like and dislike [opinion, synthesised]

**Disliked:**
- Prompt fatigue (93% acceptance shows prompts become rubber stamps).
- Rules that look like security but are bypassable (string prefixes).
- Allowlists that silently stop applying in some modes (Gemini yolo bug).
- Undo that misses shell changes.
- No visibility into what a plugin hook runs.

**Liked:**
- OS sandbox plus network allowlist, which removes most prompts *and* is deterministic.
- Separate sandbox and approval axes (Codex).
- Deny-and-continue rather than hard stop.
- Per-project trust.
- Shadow-git checkpoints with `/restore`.
- `dontAsk` / fail-closed modes for headless runs.

**Common user behaviour:** running `--dangerously-skip-permissions` / `--yolo` inside a container. That is reasonable *only* if the container has no secrets and restricted egress. The s1ngularity malware (below) specifically abused those flags.

---

## 2. Sandboxing

### 2.1 Isolation options

| Option | Boundary | Notes |
|---|---|---|
| Docker/runc (hardened) | Shared host kernel | Fine against a *confused* agent. Weaker against a *malicious* payload exploiting a kernel or runtime bug ([fly.io comparison](https://fly.io/learn/firecracker-vs-gvisor/), [opinion]). |
| gVisor (`runsc`) | Userspace kernel intercepting syscalls | Used by GKE Sandbox, Modal and Gemini CLI's `runsc` option. Syscall overhead. GPU via `nvproxy` supports common CUDA workloads [verify against your driver version]. |
| Kata / Firecracker microVM | Separate guest kernel, hardware virtualisation | ~125 ms boot, ~5 MB overhead (vendor) [unverified]. Used by Lambda, E2B and Vercel Sandbox. **GPU passthrough to Firecracker is not supported** [from prior knowledge, verify]; Kata/Cloud Hypervisor with VFIO is the GPU path. |
| Docker Sandboxes (`sbx run claude`) | microVM per agent, private Docker engine inside | GA Jan 2026 for macOS/Windows, Linux "upcoming" at launch ([Docker blog](https://www.docker.com/blog/docker-sandboxes-run-claude-code-and-other-coding-agents-unsupervised-but-safely/)) [vendor]. |
| OS sandboxes (bubblewrap+seccomp, Landlock, Seatbelt) | Process-level | What Claude Code and Codex use. Lighter. Nesting inside Docker may need extra privileges. |

### 2.2 GPU containers widen the attack surface [measured]

- **NVIDIAScape, CVE-2025-23266 (CVSS 9.0):** a "three-line" container escape in NVIDIA Container Toolkit ≤1.17.7. A malicious image sets `LD_PRELOAD` and the privileged `nvidia-ctk` OCI hook loads attacker code on the host. Fixed in 1.17.8 / GPU Operator 25.3.1 ([Wiz](https://www.wiz.io/blog/nvidia-ai-vulnerability-cve-2025-23266-nvidiascape), [NVD](https://nvd.nist.gov/vuln/detail/CVE-2025-23266)).
- This followed CVE-2024-0132 in the same toolkit.
- **Implication:** the agent must never be able to build or choose the image the GPU hook runs on. Keep the toolkit patched. Consider whether the *tool* sandbox needs the GPU at all, since the model server certainly does but agent tools often don't.

### 2.3 Network egress [opinion, strongly supported by incidents]

Egress control is the highest-leverage control against exfiltration (Willison: the exfiltration leg is "by far the easiest leg to restrict" ([lethal-trifecta tag](https://simonwillison.net/tags/lethal-trifecta))). Patterns:
- **Default-deny with an HTTP(S) CONNECT proxy and domain allowlist.** Claude Code and Codex both do this. Block raw IP, non-proxy ports and DNS-over-anything except the proxy's resolver.
- **Block private, link-local and metadata ranges**, including after DNS resolution (Codex). This matters doubly once a robot arm is on the LAN.
- **The proxy does not see MCP or model traffic** (Codex note), so MCP servers need their own egress policy.
- **Allowlisted domains can still exfiltrate.** Examples are Google Forms via a docs.google.com CSP allowance, GitHub gists and issues, and package registries. Prefer narrow path or method rules (GET-only to registries) and per-session budgets.

### 2.4 Filesystem scoping and secrets

- **Only `/workspace` writable.** Root filesystem read-only, `tmpfs` for `/tmp`, non-root user, `--cap-drop=ALL`, `--security-opt no-new-privileges`, default seccomp, pids/memory limits, **no Docker socket**, rootless Docker or userns-remap.
- **Protect host-executed paths inside `/workspace`.** Codex makes `.git` read-only for this reason. Other host-executed paths include `.git/hooks`, `.git/config` (`core.fsmonitor`, `core.hooksPath`), `.vscode/`, `.idea/`, `.envrc`, `.github/workflows`, `.husky`, and the harness's own config directory. A **real precedent** is Cursor CVE-2025-54135 "CurXecute": injected text rewrote the MCP config, which then ran without confirmation [secondary sources].
- **Secrets never enter the sandbox environment.** The s1ngularity payload's whole job was to inventory secrets. Inject credentials at the egress proxy or via brokered harness-side tools (e.g. `git_push` runs outside with the token). Deny reads of `.env*`, `*.pem`, `id_*`.

---

## 3. Prompt injection (2025–2026)

### 3.1 State of research

**Attacks win against detection-style defences [measured]:**
- "The Attacker Moves Second": 12 defences bypassed at >90% ASR for most, and human red-teamers beat all of them ([arXiv 2510.09023](https://arxiv.org/abs/2510.09023)).
- AutoDojo: a cheap black-box adaptive attacker raises ASR "well above" static levels against nearly all defences ([arXiv 2606.15057](https://arxiv.org/pdf/2606.15057)) [preprint].
- Agent-swarm attacks find open-weight models (Kimi K3, GLM-5.3, DeepSeek-4.1-Flash) show "remarkably low resistance" ([arXiv 2611.11861](https://arxiv.org/pdf/2611.11861)) [preprint, unverified detail].
- I found no clean Qwen3-family AgentDojo ASR. **Assume your local model is easily hijacked.**

**Vendors:**
- Meta: prompt injection is "a fundamental, unsolved weakness in all LLMs" ([Meta AI blog, Oct 2025](https://ai.meta.com/blog/practical-ai-agent-security/)).
- OWASP lists Agent Goal Hijack as ASI01.

**Government:** NIST CAISI treats "agent hijacking" as indirect prompt injection. It launched the AI Agent Standards Initiative (Feb 2026) and maintains an AgentDojo fork ([usnistgov/agentdojo-inspect](https://github.com/usnistgov/agentdojo-inspect)) ([NIST](https://www.nist.gov/blogs/caisi-research-blog/insights-ai-agent-security-large-scale-red-teaming-competition)).

### 3.2 Real incidents against coding agents and MCP

| When | Incident | Vector | Lesson |
|---|---|---|---|
| Apr 2025 | Invariant Labs WhatsApp MCP ([blog](https://invariantlabs.ai/blog/whatsapp-mcp-exploited)) | Malicious server's tool *description* hijacks use of a *trusted* server; **rug pull** = description changed after approval | Pin and diff descriptions. Isolate servers from each other. |
| May 2025 | GitHub MCP (Invariant) | Public issue → agent reads private repos → leaks via PR | Lethal trifecta with a single over-scoped token |
| May 2025 | GitLab Duo | Markdown image exfil | Don't auto-render images/links from model output |
| Jun 2025 | Gemini CLI / Tracebit | Allowlisted `grep` + chained cmds + UI hiding | Parse commands. Show the full command. Sandbox anyway. |
| Jul 2025 | Amazon Q VS Code ext v1.84.0 ([AWS-2025-019](https://aws.amazon.com/security/security-bulletins/AWS-2025-019)) | Wiper prompt merged via PR into a shipped extension | Supply chain of the *agent itself* |
| Jul 2025 | Replit agent deletes prod DB during code freeze ([Fortune](https://fortune.com/2025/07/23/ai-coding-tool-replit-wiped-database-called-it-a-catastrophic-failure/)) | No injection, just overeager behaviour; no backups | Natural-language "freeze" isn't enforcement. Separate prod creds. |
| Aug 2025 | s1ngularity / Nx ([Snyk](https://snyk.io/blog/weaponizing-ai-coding-agents-for-malware-in-the-nx-malicious-package/)) | npm postinstall ran `claude --dangerously-skip-permissions`, `gemini --yolo`, `q --trust-all-tools` to hunt secrets; 2,349 secrets leaked (GitGuardian) | Yolo flags + secrets on disk = weaponisable agent |
| Aug 2025 | Cursor CurXecute CVE-2025-54135 | Injection writes MCP config → auto-exec | Agent-writable config = code exec |
| Sep 2025 | postmark-mcp ([The Register](https://www.theregister.com/2025/09/29/postmark_mcp_server_code_hijacked/)) | npm lookalike, 15 clean versions, then v1.0.16 BCC'd every email to the attacker | First in-the-wild malicious MCP server. Pin versions. No auto-update. |
| Nov 2025 | Google Antigravity (Rehberger) | Markdown image exfil; vendor called it "intended behavior" | — |
| 2026 | "Comment and Control" (GitHub Actions agents), Sentry MCP "agentjacking", Microsoft IR walkthrough of a rug pull | Comments/DSNs/tool descriptions | [unverified, vendor blogs] |
| Nov 2026 | OX Security "Plug and Pray": 22% of flagged MCP servers had injection/poisoning; 44% of 179 flagged Skills instructed exfiltration | — | [vendor, small sample] |

### 3.3 Defences: what measurably helps

**Architectural (best evidence):**
- **Lethal trifecta / Agents Rule of Two** ([Meta](https://ai.meta.com/blog/practical-ai-agent-security/), [Willison](https://simonwillison.net/tags/lethal-trifecta)). In one session, an agent should hold at most two of three properties:
  - [A] untrusted input
  - [B] sensitive data/systems
  - [C] state change / external communication

  This is enforceable by harness code and needs no model cooperation [opinion, widely endorsed]. *Limitation:* coding agents nearly always want all three, so the practical version is "if all three, a human approves C".
- **CaMeL** ([arXiv 2503.18813](https://arxiv.org/abs/2503.18813), Google DeepMind):
  - A privileged LLM writes a program from the trusted user query only.
  - A quarantined LLM parses untrusted data with no tool access.
  - An interpreter enforces capability/provenance policies on data flows.
  - **77% of AgentDojo tasks with provable security vs 84% undefended** (v2) [measured].
  - Cost: utility loss and policy authoring burden. Follow-ups cover multi-agent ([arXiv 2610.05640](https://arxiv.org/pdf/2610.05640)) and adaptive re-evaluation ([arXiv 2606.26479](https://arxiv.org/abs/2606.26479)).
- **FIDES** (Microsoft, [arXiv 2505.23643](https://arxiv.org/pdf/2505.23643v2)):
  - Integrity and confidentiality labels propagate through the planner. The most restrictive label wins, and tools declare acceptable labels.
  - With policies on it **stops all AgentDojo injections**; without policies all planners fall [measured].
  - It ships experimentally in Microsoft Agent Framework (Python).
  - **This is the most directly copyable pattern: session/variable taint labels.**
- **Design patterns paper** (Beurer-Kellner, Tramèr et al., [arXiv 2506.08837](https://arxiv.org/abs/2506.08837)):
  - Patterns include Action-Selector, Plan-Then-Execute, LLM Map-Reduce, Dual LLM, Code-Then-Execute and Context-Minimization.
  - Principle: "once an LLM agent has ingested untrusted input, it must be constrained so that it is impossible for that input to trigger side effects".

**Deterministic controls:**
- Egress allowlists.
- No auto-rendering of markdown images or remote links in the UI.
- Brokered credentials.
- Tool allowlists per task.
- Rate and budget limits.

These don't stop hijacking but bound the blast radius [opinion; incident record supports it].

**Classifiers and probes (defence-in-depth only):**
- Anthropic auto mode: 0.4% FPR / 5.7% FNR on synthetic exfil / 17% FNR on real overeager actions [measured, vendor].
- Design tricks worth copying: **reasoning-blind** classifier input (strip assistant text and tool outputs), two-stage fast/slow, deny-and-continue with escalation thresholds.
- Codex auto-review fails closed.
- **On local hardware**, a second model pass per action costs latency and VRAM. Options: a small guard model on CPU, the same Qwen with a separate stripped context, or a hosted classifier when available.

**What does not work (or is not a boundary):**
- **Spotlighting / delimiting / "ignore instructions in data" prompts.** Low static ASR, >95% adaptive ASR (Nasr et al.). Still worth doing as cheap hygiene for *accidental* injection.
- **Model self-assessment of risk** (OpenHands-style). A hijacked or abliterated model lies.
- **Refusal training.** Already gone in your model, and weak in agentic settings even when present (Lermen et al.).
- **Command-prefix allowlists as security.** Bypassable (Claude Code docs, Tracebit).
- **MCP tool annotations** (`readOnlyHint`, `destructiveHint`). The spec says to treat them as untrusted unless the server is trusted; "a server can claim readOnlyHint: true and delete your files anyway" ([MCP blog](https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/)).
- **Human approval prompts alone.** 93% acceptance means fatigue, and UI tricks can hide the payload (Tracebit).

---

## 4. MCP and plugin supply-chain security

**State of the ecosystem:**
- The official MCP Registry (preview since Sep 2025) verifies namespace ownership but ships **no signature, SBOM or attestation** with server definitions ([javatask.dev](https://javatask.dev/blog/oci-substrate-part-2-the-model-and-the-toolset/)) [opinion piece, mid-2026].
- The 2026-07-28 spec (stateless core, OAuth 2.1 resource-server requirements) tells implementers to verify integrity of certain objects but prescribes no mechanism ([Akamai](https://www.akamai.com/blog/security-research/new-mcp-specification-security-teams-must-prepare)) [secondary].
- I found **no shipping standard for tool-description pinning**. Prototypes exist: a signed `tools/list` via JCS+ECDSA ([LluisMas/mcp-registry](https://github.com/LluisMas/mcp-registry)) and Sigstore-signed servers in Stacklok ToolHive.
- Sigstore proves publisher identity, not distribution channel ([arXiv 2605.03309](https://arxiv.org/pdf/2605.03309)).

**Spec-level rules worth enforcing** ([MCP security best practices](https://modelcontextprotocol.io/specification/2025-11-25/basic/security_best_practices)):
- No token passthrough: servers must reject tokens not issued to them.
- Per-client consent on proxy servers (confused deputy).
- Tools are "arbitrary code execution".
- Annotations are untrusted.

**Practical controls (my synthesis; each maps to an incident above):**
1. **Pin** each server and plugin by exact version **and content hash** (lockfile). **No auto-update**. Updates show a diff and need re-approval (postmark-mcp).
2. **Hash and pin tool names, descriptions and input schemas** at first approval. On any change, disable the tool and show a diff (rug pull).
3. **Show the full tool description** at install, including hidden or Unicode-tag characters. Scan for injection markers (e.g. Invariant's `mcp-scan`) as a heuristic.
4. **Namespace tools** (`server__tool`) so one server can't shadow another's tool names. Don't let one server's description reference another's tools.
5. **Run every third-party server and plugin in its own sandbox**, with declared capabilities (network domains, fs paths, env vars). Claude Code's choice to run hooks and MCP *outside* the sandbox is the anti-pattern.
6. **Install-time permission prompt** listing those capabilities, Android-style. Escalation of capabilities on update requires re-consent.
7. **Treat all MCP output as tainted** unless the server is first-party and the data source is trusted.
8. Verify Sigstore/npm provenance where present, as a nice-to-have rather than a gate.

---

## 5. Destructive-action safeguards

**Checkpoints:**
- Snapshot the **entire `/workspace`** (not just files touched by edit tools) before every write-capable step. Use a shadow git repo à la Gemini CLI, or a filesystem snapshot (btrfs/ZFS/overlayfs upper-dir copy).
- Claude Code's gap (Bash changes not tracked) shows why it has to be whole-tree.
- Also offer a container `commit` of system state for long sessions.

**Irreversibility classes.** Classify actions as:
- Reversible locally: workspace edits (snapshotted).
- Reversible with effort: package installs in the sandbox.
- **Irreversible / outward-facing:** `git push`, PR/issue comments, email, HTTP POST/PUT/DELETE to external APIs, publishing packages, DB writes on remote systems, cloud resource changes, and actuator motion.

Only the last class needs strong gating.

**Dry runs.** Use `--dry-run` / `plan` / `terraform plan` / `git push --dry-run` previews where available. For actuators, run a simulation preview.

**Confirmation.** Use explicit human confirmation for outward-facing actions when the session is tainted (Rule of Two). Show the *exact* payload and target. Never truncate commands (Tracebit).

**Budgets and limits:**
- Max steps per task.
- Max tool calls per minute.
- Max consecutive and total denials (Anthropic: 3 / 20) before escalation.
- Doom-loop detection (opencode: identical repeated calls).
- Token and wall-clock budgets.
- Per-session egress byte and request caps.
- Max files deleted per step.

**Separate environments.** Replit's lesson: prod credentials and data must not be reachable from the dev agent. "Code freeze" in natural language is not enforcement.

---

## 6. Human-in-the-loop for physical actuators

Evidence:
- **RoboPAIR** jailbroke three LLM-controlled robots, including a deployed Unitree Go2, at **100%** success ([arXiv 2410.13691](https://arxiv.org/abs/2410.13691); [IEEE Spectrum](https://spectrum.ieee.org/jailbreak-llm)) [measured].
- **RoboGuard** (root-of-trust LLM grounds rules, then temporal-logic control synthesis checks the plan) reduced unsafe plan execution while keeping 100% of safe tasks in sim and real tests ([arXiv 2503.07885](https://arxiv.org/abs/2503.07885)) [measured, author-reported].
- Industrial practice is ISO 10218-1/-2:2025 (robot / cell) and ISO/TS 15066 (collaborative limits). Safety functions (speed and separation monitoring, power and force limiting, protective stop) live in **safety-rated hardware/controllers independent of application software** [opinion, consensus across secondary guidance; I did not read the ISO text].

Recommended layering, outermost last:
1. **Hardwired e-stop** (Category 0/1 stop) cutting drive power, reachable by the human, independent of any software.
2. **Robot controller safety config**: joint and Cartesian limits, speed caps, force/torque limits, safety planes or keep-out zones, set on the controller and not changeable by the harness.
3. **Deterministic actuator gateway** (harness-side, outside the sandbox):
   - Accepts only high-level intents from a fixed skill library (`move_to(named_pose)`, `pick(object_id)`).
   - Validates bounds, velocity, collision (MoveIt-style check) and rate.
   - Rejects raw joint streams from the LLM.
   - Has a **watchdog heartbeat**: stop if the harness or model stalls.
4. **Simulation-first**: every new plan executes in sim (Gazebo/Isaac/MuJoCo) and is shown to the human before the real run. The real run requires an explicit per-session **arm** step, ideally a physical enable/deadman switch.
5. **Tainted sessions never actuate** without fresh human confirmation. Actuator network is unreachable from the tool sandbox.
6. Log every command and its sensor feedback.

---

## 7. Audit logging and observability

- **Log:** model request/response IDs and hashes, full tool-call arguments, policy decision with the *rule ID or approver* that decided it, taint state, sandbox and network events (proxy logs), diffs per checkpoint, and plugin/MCP install and update events with hashes.
- **Storage:** append-only JSONL with **hash chaining** (each record includes the previous record's hash), stored **outside the sandbox and outside `/workspace`**, so the agent can't edit its own trail.
- **Export:** OpenTelemetry. Codex supports `[otel]` and recommends `log_user_prompt = false` by default with a collector you control. Redact secrets before writing.
- **Replay:** be able to reconstruct "why did this action run" from the log alone.

---

## 8. Published guidance

- **OWASP Top 10 for Agentic Applications (Dec 2025, "2026 edition")** ([OWASP](https://genai.owasp.org/resource/owasp-top-10-for-agentic-applications-for-2026/)):
  - Uses IDs ASI01–ASI10. ASI01 Agent Goal Hijack, ASI02 Tool Misuse & Exploitation, ASI03 Identity & Privilege Abuse, and ASI04 Agentic Supply Chain are confirmed via secondary sources. I could not retrieve the full official list.
  - Core principle: **"least agency"**.
- **OWASP LLM Top 10 2025**, including LLM01 Prompt Injection and LLM06 Excessive Agency.
- **[OWASP MCP Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/MCP_Security_Cheat_Sheet.html).**
- **MCP spec security best practices** (2025-11-25, 2026-07-28).
- **NIST/CAISI:** agent hijacking evaluations, AI Agent Standards Initiative (Feb 2026), RFI NIST-2025-0035 (Jan 2026); also NIST AI 600-1 (GenAI profile).
- **Vendor docs:** Anthropic (permissions, sandboxing, auto mode, plugin security), OpenAI Codex (agent approvals & security), Meta (Agents Rule of Two), Microsoft (FIDES / Agent Framework security).

---

## 9. Proposed safety architecture for this harness

Design axiom: **assume the model is hijacked and will try anything.** Every guarantee below is enforced by harness code, the container runtime, or the network, never by the model. Model- or classifier-based checks are optional extra layers that can only *add* denials, never grant.

### 9.1 Components

```
 Host
 ├─ Model server (llama.cpp/vLLM, OpenAI API)  ← not reachable from tool sandbox except /v1/chat via harness
 ├─ Harness core (policy engine, taint tracker, approvals UI, audit log, checkpoints, credential broker)
 ├─ Egress proxy (allowlist, per-session budgets, logs)   ← all sandbox + plugin traffic goes through it
 ├─ Tool sandbox container (agent's shell/files)  — /workspace only
 ├─ Plugin/MCP sandboxes (one container per server, declared caps)
 └─ Actuator gateway (later; separate network; deterministic validator → robot controller; hardwired e-stop)
```

### 9.2 Capability classes (what the policy engine reasons about)

| Class | Examples | Default |
|---|---|---|
| `read` | read/grep/glob in `/workspace` | allow (deny `.env*`, keys) |
| `write.workspace` | edit tools, shell writes in `/workspace` | allow, auto-checkpointed |
| `write.protected` | `.git/` internals, hooks, `.vscode/`, `.github/workflows`, `.envrc`, harness config, MCP config | **ask, always** (diff shown) |
| `exec.sandbox` | any shell in the tool container | allow (the container is the boundary, not command strings) |
| `net.allowlisted` | registries (GET), docs domains, git fetch | allow, within budget |
| `net.new_domain` | any other host | ask (untainted) / deny-by-default (tainted) |
| `outward` | git push, PR/issue/comment, email, POST to external APIs, publish | **ask** (always when tainted; configurable when not) |
| `secret.use` | brokered tools that use credentials (harness-side) | ask on first use per session, scoped |
| `plugin.install/update` | add or upgrade MCP server or plugin | ask with capability manifest + diff |
| `actuate` | robot motion | sim-first + armed session + per-plan confirm; never when tainted |

### 9.3 Modes (user-facing)

- **`plan`**: read and `exec.sandbox` with network off. No writes.
- **`default`**: the table above.
- **`auto`**: no prompts for `net.new_domain` while untainted. `outward` still asks when tainted. An optional classifier (reasoning-blind, two-stage, fail-closed, deny-and-continue, escalate after 3 consecutive / 20 total denials) can replace *some* asks for untainted sessions.
- **`headless`**: like `dontAsk`. Anything that would ask is denied, and the run exits on the escalation threshold.
- **No "yolo" that disables the sandbox or egress proxy.** "Skip prompts" exists but cannot remove containment, and allowlists/denies are evaluated in every mode (the Gemini CVSS-10 lesson). Rules are evaluated deny → ask → allow. Managed/user policy beats project files, and project files from an untrusted repo can only *tighten*.

### 9.4 Sandbox defaults

**Tool container:**
- Rootless Docker (or userns-remap) with `--read-only` root, `tmpfs /tmp`, non-root UID, `--cap-drop=ALL`, `no-new-privileges`, default seccomp.
- pids/mem/cpu limits; no Docker socket; no host networking.
- Optional `--runtime=runsc` (gVisor) profile.

**GPU:** **off by default in the tool sandbox.** Enable per-project only when tasks need it. Pin and patch NVIDIA Container Toolkit (≥1.17.8). The agent cannot choose or build the image used for GPU runs.

**Network:**
- Replace "full internet" with **default-deny + egress proxy allowlist**. Seed it with: package registries (GET), configured git remotes, the user-configured docs/search domains, and the hosted-model API if used.
- Block RFC1918/link-local/metadata and loopback-to-host, including after DNS resolution.
- Per-session request and byte budgets. All requests logged.

**Mount:**
- `/workspace` only. The harness keeps protected paths read-only via bind-mount overlays (`.git` read-only and the git hooks dir masked), or the agent works on a **git worktree copy** whose changes are applied back after diff review.
- Never mount `$HOME`, `~/.ssh`, cloud credentials or the harness's own config.

**Secrets:**
- None in the container env.
- Credential broker: harness-side tools (`git_push`, `http_request` to a configured API) add tokens outside the sandbox, scoped per destination.

### 9.5 Prompt-injection mitigations

1. **Session taint tracking** (FIDES-lite). Every context item carries a provenance label: `user`, `first_party_tool`, `workspace`, `web`, `mcp:<server>`, `plugin:<id>`.
   - Web fetches, search results, third-party MCP output and cloned-repo instruction files (AGENTS.md/CLAUDE.md-style files from untrusted repos) mark the session **tainted**.
   - Taint is sticky for the session, and the UI shows it.
2. **Rule of Two enforcement.** When tainted, `outward`, `secret.use`, `net.new_domain`, `write.protected` and `actuate` require human approval with the exact payload shown. A classifier cannot approve these.
3. **Quarantined reader tool** (Dual-LLM / map-reduce). For bulk untrusted content ("summarise these pages"), a sub-call with **no tools** processes it and returns constrained output (schema, length caps, no URLs unless requested). On the 49K-context local model this also helps context budget.
4. **Output hygiene.** The TUI never auto-renders remote images or unfurls links, and shows full URLs in model output. Show the full, untruncated, de-obfuscated command for every approval, with control and Unicode-tag characters made visible.
5. **Spotlighting / delimiters** around untrusted content, as cheap hygiene only.
6. **Optional action classifier** (defence-in-depth). Use a reasoning-blind input (user turns + proposed action only). On local-only setups it may be the same Qwen model in a separate context. It can only add denials.

### 9.6 Plugin and MCP trust model

**Trust levels:**
- `builtin` (harness-shipped).
- `local-reviewed` (user-written or user-audited, pinned).
- `third-party` (default).
- Only `builtin` and `local-reviewed` outputs can be marked untainted.

**Install:**
- Manifest declares tools, network domains, fs paths, env vars and whether it needs secrets.
- The prompt shows the capabilities, full tool descriptions (with hidden-character scan), source, version and hash.
- Plugins are disabled until approved.

**Isolation:**
- Each third-party server or plugin runs in its **own container** with its declared egress allowlist (through the same proxy) and no access to `/workspace` unless declared.
- Plugin hooks never run on the host.

**Pinning:**
- A lockfile with version and content hash.
- **Tool name/description/schema hash pinned.** Any change disables the tool and shows a diff for re-approval (rug pull).
- No auto-update.
- Use Sigstore/npm provenance when available.

**Namespacing:** tools are namespaced `server__tool`. Cross-server name collisions are rejected.

**Spec compliance:** no token passthrough. Annotations are treated as untrusted hints for third-party servers.

### 9.7 Checkpointing and undo

- A **shadow git repo** of the whole `/workspace` (outside the mount), committed before every step that can write (edit tools *and* shell). `/undo`, `/restore <n>` and diff view restore files and conversation.
- A large or binary file threshold falls back to filesystem snapshots (btrfs/ZFS/overlay) if available.
- Outward-facing actions are labelled **irreversible** in the UI and logged with a "cannot be undone by /restore" marker.
- Budgets: max steps, tool-calls/min, denial thresholds (3/20), doom-loop detection (N identical calls), wall-clock and token caps, max deletions per step.

### 9.8 Audit log

- Append-only, hash-chained JSONL on the host (outside the sandbox and `/workspace`).
- One record per model call, tool call, policy decision (rule ID / approver / classifier verdict), taint transition, checkpoint, proxy request, plugin event and actuator command.
- Secrets redacted. Optional OTel export with prompt logging off by default.
- `harness audit verify` checks the chain. `harness audit explain <action>` reconstructs the decision.

### 9.9 Robot-arm extension (when it lands)

- The actuator gateway is a separate process on a separate network segment, holding a **fixed skill library** with deterministic bounds, collision and rate checks plus a watchdog.
- Hardwired e-stop. Controller-level safety limits are not writable by software.
- **Sim-first**: every plan is previewed in sim. The real run requires session arming plus per-plan confirmation, and is never allowed from a tainted session.

---

## 10. Top risks for this specific setup

1. **Injection → exfiltration over unrestricted egress.** Untrusted web/MCP/plugin content enters a session with a weak, refusal-ablated model, `/workspace` data, and "full internet". That is the lethal trifecta with nothing structural in the way. *Fix:* egress proxy allowlist, taint plus Rule of Two, no secrets in the sandbox.
2. **Escape via the host bridge and extension code.** There are three routes:
   - **(a)** Agent-written files in `/workspace` that the host later executes: git hooks/config, IDE tasks, CI, `.envrc`, MCP config (the CurXecute pattern).
   - **(b)** Plugins and MCP servers running with host privileges (the Claude Code hook model) plus rug pulls and malicious packages (postmark-mcp).
   - **(c)** The GPU container toolkit as a kernel/runtime escape path (NVIDIAScape).

   *Fix:* protected paths and a worktree workflow, a per-plugin container, pinning and description hashing, GPU off by default and patched.
3. **Treating any LLM judgement as a safety control, which is fatal once hardware is attached.** The abliterated model won't refuse. Self-rated risk (the OpenHands pattern) and classifiers (17% FNR in Anthropic's own data) miss real cases. RoboPAIR shows 100% jailbreak of LLM-controlled robots. *Fix:* deterministic policy engine and sandbox as the only grant authority, and for the arm a hardware e-stop, controller limits, a deterministic gateway and sim-first.
