# 04 — Extensibility and interoperability standards

Researched 2026-11-28. Sources are cited inline, and the dated claims were checked against live docs or registries today. Anything marked **[unverified]** comes from memory or secondary sources and could not be confirmed against a primary source in this pass.

Target context: a local Qwen3.8 27B model (4-bit) with about 49K context, served by LM Studio or llama.cpp, plus hosted APIs. The user requires the harness to plug into existing ecosystems and not invent its own.

---

## TL;DR

| Standard | Status (Nov 2026) | v1 action |
|---|---|---|
| **MCP** spec `2026-07-28` (stateless core) plus `2025-11-25` legacy | Current. SDKs at Python `mcp` 2.3.0 and TS `@modelcontextprotocol/client` 2.4.0 | **Native client, both revisions** |
| **Agent Skills** (`SKILL.md`) | De-facto universal | **Native** |
| **AGENTS.md** (plus a `CLAUDE.md` fallback) | AAIF project, 60k+ repos | **Native** |
| **Claude Code plugin layout** (`.claude-plugin/plugin.json`, `.claude-plugin/marketplace.json`) | Largest plugin corpus. Codex reads it as "legacy-compatible" | **Native loader, a subset of it** |
| **Agent Plugins 1.0** (`plugin.json` at the root, `skills/`, `mcp.json`, reverse-DNS extension dirs) | New vendor-neutral spec (Aug 2026) from Amazon, Cursor, Microsoft, OpenAI and Vercel | **Native: our own package format** |
| **Hooks** in the Claude Code JSON shape | Claude, Codex and Gemini have converged on near-identical event names and payloads | **Native, core event subset** |
| **OpenAI Chat Completions** (model side) | Every local server supports it | **Native: primary wire format** |
| **Responses / Open Responses, Anthropic Messages** | LM Studio and llama.cpp now serve both | Anthropic native in v1. Responses in v1.x |
| **ACP** (Zed / JetBrains editor protocol) | Registry live since Jan 2026, about 50 agents | v1.x (expose the harness as an ACP agent) |
| **A2A** 1.0 | Joined AAIF Aug 2026 | Later / optional |
| **MCP Registry** | API frozen at v0.1, pre-GA | Later (search and install UX) |

---

## 1. Model Context Protocol (MCP)

### 1.1 Spec versions and what changed in 2025–2026

The current revision is **`2026-07-28`**, released 28 Jul 2026.
- Changelog: https://modelcontextprotocol.io/specification/2026-07-28/changelog.md
- Release blog: https://blog.modelcontextprotocol.io/posts/2026-07-28/

The revision history in brief:
- `2025-03-26` added Streamable HTTP (replacing HTTP+SSE), OAuth 2.1 auth, tool annotations, and JSON-RPC batching. Batching was later removed.
- `2025-06-18` added structured tool output (`outputSchema` / `structuredContent`) and elicitation, made servers OAuth resource servers (RFC 8707 resource indicators), added resource links in tool results, and removed batching.
- `2025-11-25` added experimental Tasks, URL-mode elicitation, Client ID Metadata Documents (CIMD), icons, and tool calling inside sampling. **[unverified detail: from memory, consistent with what the 2026 changelog references]**

**`2026-07-28` is a large break.** The changes below are verified from the changelog.

- **Stateless core.** The `initialize` / `notifications/initialized` handshake and the `Mcp-Session-Id` header are gone (SEP-2567, SEP-2575).
  - Every request carries `_meta` keys `io.modelcontextprotocol/protocolVersion` and `io.modelcontextprotocol/clientCapabilities`, and SHOULD also carry `clientInfo`.
  - Servers MUST implement **`server/discover`**. Clients may also use it as a backward-compatibility probe on stdio.
  - Cross-call state now uses explicit server-minted handles passed as ordinary tool arguments.
- **`subscriptions/listen`** replaces the HTTP GET stream and `resources/subscribe`. It is a single long-lived POST stream that clients opt into per notification type (`toolsListChanged`, etc.).
- **Removed:** `ping`, `logging/setLevel`, `notifications/roots/list_changed`, and SSE resumability (`Last-Event-ID`).
  - Log level is now set per request via `_meta`.
  - A broken stream means the client must re-issue the request.
- **Multi Round-Trip Requests (MRTR, SEP-2322)** replace server-initiated requests (`sampling/createMessage`, `elicitation/create`, `roots/list`).
  - The server returns `resultType: "input_required"` with `inputRequests`.
  - The client retries the original request with `inputResponses`.
  - Every result now has a required **`resultType`** (`complete` or `input_required`). Results that omit it are treated as `complete` for old servers.
- **Tasks moved into an official extension**, `io.modelcontextprotocol/tasks` (SEP-2663). Results are polled with `tasks/get`, client input goes through `tasks/update`, and `tasks/list` is gone.
- **Extensions framework.** An `extensions` field is added to client and server capabilities. Named official extensions are Tasks, **MCP Apps** (interactive UI, announced Jan 2026 per a secondary source) and Enterprise Managed Authorization.
- **Caching.** List and read results carry `ttlMs` and `cacheScope`. Servers SHOULD return tools in a deterministic order, explicitly "to improve LLM prompt cache hit rates". This matters for llama.cpp prefix caching.
- **HTTP headers.** `Mcp-Method` and `Mcp-Name` are required on Streamable HTTP POSTs. `x-mcp-header` maps tool parameters to headers.
- **Schemas.** `inputSchema` and `outputSchema` accept any JSON Schema 2020-12 keyword. `structuredContent` may be any JSON value. `$ref` resolution rules were added.
- **Auth.** RFC 9207 `iss` validation is now required of clients. Credentials are keyed by issuer. DCR gives way to **Client ID Metadata Documents**.
- **Deprecated, with a 12-month minimum window:**
  - **Roots, Sampling and Logging** (SEP-2577).
  - The HTTP+SSE transport.
  - `includeContext: thisServer|allServers`.
  - Dynamic Client Registration.
  - The guidance is to pass directories as tool parameters instead of using roots, and to call LLM APIs directly instead of sampling.
- **Error codes renumbered** into a reserved range of -32020 to -32099. Resource-not-found is now `-32602`.

**Transports still in the spec:**
- **stdio**, for local subprocesses.
- **Streamable HTTP**, for remote servers.
- HTTP+SSE, deprecated.
- WebSocket is *not* an MCP standard transport. Claude Code supports `ws` as an extension.

**Tool annotations** (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`, `title`) are still part of the Tool type. **[unverified: not re-checked in the 2026 schema, but nothing in the changelog removes them]** The harness should map them onto its permission system as hints only, never as security guarantees.

### 1.2 Official SDKs

**Python: `mcp` on PyPI.** The latest is **2.3.0**, and pip installs 2.x by default. The last 1.x is 1.29.1 (24 Aug 2026).
- Sources: https://pypi.org/pypi/mcp/json, migration guide https://py.sdk.modelcontextprotocol.io/migration/index.md, and https://py.sdk.modelcontextprotocol.io/whats-new/index.md
- 2.0 shipped stable around 27/28 Jul 2026, alongside the spec. The exact day is conflicting in secondary sources.

**Confirmed: FastMCP was renamed to MCPServer.** Breaking changes in 2.x:

*Server classes and errors*
- `mcp.server.fastmcp.FastMCP` becomes `mcp.server.mcpserver.MCPServer`, with **no alias or shim**. Old imports fail with `ModuleNotFoundError`.
- `FastMCPError` becomes `MCPServerError`, and `ctx.fastmcp` becomes `ctx.mcp_server`. The default server name is now `mcp-server`.
- `McpError` becomes `MCPError(code, message, data)`, exported from top-level `mcp`. An `MCPError` raised in a tool now becomes a JSON-RPC error, not an `isError: true` result.
- Constructor positional order changed (`title` and `description` were inserted), so pass everything after `name` by keyword.

*Configuration and context*
- Transport options (`host`, `port`, `json_response`, `stateless_http`, paths) moved from the constructor to `run()` / `streamable_http_app()`. `mount_path` was removed.
- `MCP_*` env vars and `.env` files are no longer read.
- `mcp.get_context()` was removed. Inject a `ctx: Context` parameter instead.
- `ctx.report_progress()` takes absolute values.
- Sync handlers run in a worker thread.
- Streamable HTTP request bodies are capped at 4 MiB by default.

*Types and dependencies*
- Types moved to a separate **`mcp-types`** package (`mcp_types`). `mcp.types` remains a permanent alias.
- Pydantic attributes are now **snake_case** (`input_schema`, `is_error`, `structured_content`, and so on). Wire format needs `model_dump(by_alias=True)`.
- `Content` becomes `ContentBlock`, and URIs are `str` instead of `AnyUrl`.
- `httpx` is replaced by `httpx2`. The `websockets` extra was removed. `opentelemetry-api` is now a required dependency.

*Low-level `Server` and client*
- The low-level `Server` swaps decorators for `on_*` constructor kwargs with `(ctx, params)` signatures, and you build result objects yourself.
- Client side: a single **`Client`** (`async with Client(url | StdioServerParameters | server)`) replaces `ClientSession` plus a manual `initialize()`. `streamablehttp_client` was removed. Timeouts are float seconds.
- `SUPPORTED_PROTOCOL_VERSIONS` is replaced by `HANDSHAKE_PROTOCOL_VERSIONS` and `MODERN_PROTOCOL_VERSIONS`.

*Compatibility*
- One server serves **both** 2025-era clients and 2026-07-28 clients.
- `ctx.elicit()` works for legacy clients but raises `NoBackChannelError` on 2026 connections. Use `InputRequiredResult` / `Resolve(...)` for both.

The standalone `fastmcp` project (jlowin) is a separate package. 3.x pins `mcp<2`, and 4.0 (beta per secondary sources) requires `mcp>=2`. **[partially verified]**

**TypeScript: split packages.** The new packages are `@modelcontextprotocol/client`, `@modelcontextprotocol/server` and `@modelcontextprotocol/core`. Framework adapters are separate: `@modelcontextprotocol/node`, `/express`, `/hono` and `/fastify`.
- `@modelcontextprotocol/server` `latest` is **2.4.0** (23 Oct 2026) per https://registry.npmjs.org/@modelcontextprotocol/server
- The v1 monolith `@modelcontextprotocol/sdk` is still published at 1.32.2.
- Migration guide: https://ts.sdk.modelcontextprotocol.io/v2/migration/upgrade-to-v2.md
- Breaking changes:
  - Node 20+ required. ESM-first, with a CJS build.
  - Zod v3 dropped. Use Standard Schema (Zod 4.2+, Valibot, ArkType) or `fromJsonSchema()`.
  - `McpError` becomes `ProtocolError`.
  - The variadic `.tool()` is removed in favour of `registerTool`.
  - `SSEServerTransport` and `WebSocketClientTransport` were removed, and stdio moved to `/stdio` subpaths.
  - A codemod handles the migration: `npx @modelcontextprotocol/codemod@latest v1-to-v2 .`
- v1 and v2 can be installed side by side.
- A v2 client negotiates 2025-11-25 with older peers. Serving 2026-07-28 requires `serveStdio` / `createMcpHandler`.

Go, C# and TS/Python are Tier 1 for 2026-07-28. Rust supports it in beta (per the release blog).

### 1.3 MCP Registry

https://registry.modelcontextprotocol.io (repo: https://github.com/modelcontextprotocol/registry)
- Preview since 2025-09-08, with the API now **frozen at v0.1** ahead of a v1 GA. Not yet GA.
- Servers publish `server.json` via the `mcp-publisher` CLI.
- Namespaces are verified by GitHub OAuth/OIDC (`io.github.<user>/…`) or by DNS/HTTP challenge (`com.example/…`).
- It is meant as an upstream that sub-registries and clients mirror.

For the harness, this is a good later-phase source for a `/mcp search` / install UX. It is not needed for v1.

---

## 2. How harnesses expose MCP

### 2.1 Config formats

**Claude Code** (https://code.claude.com/docs/en/mcp)
- Config lives in `.mcp.json` (project) or `~/.claude.json` (user/local), under the shape `{"mcpServers": {name: {...}}}`.
- `type` is one of `stdio` (the default when omitted), `http` (alias `streamable-http`), `sse` (deprecated) or `ws`.
- Fields: `command`, `args`, `env`, `url`, `headers`, `headersHelper`, `alwaysLoad`, `timeout`.
- Env expansion supports `${VAR}` and `${VAR:-default}`. Credential variables are blanked in remote URLs and headers.
- Precedence: local > project > user > plugin > connectors, using whole-entry replacement.
- Project `.mcp.json` servers need interactive approval.

**Codex** (https://learn.chatgpt.com/docs/extend/mcp)
- TOML tables in `~/.codex/config.toml` or `.codex/config.toml`, e.g. `[mcp_servers.<name>]`.
- Fields: `command`, `args`, `env`, `env_vars`, `cwd`, `url`, `bearer_token_env_var`, `http_headers`, `enabled_tools`, `disabled_tools`, `startup_timeout_sec` (10), `tool_timeout_sec` (60), `default_tools_approval_mode`, and per-tool `output_token_limit`.
- Lazy stdio start-up from a cached tool list.

**Gemini CLI / Antigravity**: `mcpServers` in `settings.json` or `gemini-extension.json`.

**opencode**: an `mcp` key in `opencode.json`. **[unverified field names]**

**Goose** (https://goose-docs.ai/docs/guides/config-files)
- `extensions:` in `config.yaml`, with types `builtin`, `platform`, `stdio` (`cmd`/`args`) and `streamable_http` (`uri`).
- SSE is no longer supported.
- Fields include `available_tools` and `timeout` (120s).

**Agent Plugins 1.0**: `mcp.json` with `mcpServers` and a **mandatory `type`** (`stdio` | `streamable-http` | `sse`).

The `mcpServers` JSON map (Claude/Cursor/VS Code-style) is the lingua franca. Accept it from `.mcp.json`, `mcp.json` and the harness settings, and add an importer for Codex TOML.

### 2.2 Tool-name namespacing

| Harness | Format |
|---|---|
| Claude Code | `mcp__<server>__<tool>`. Plugin servers use `mcp__plugin_<plugin>_<server>__<tool>`. Characters outside `[A-Za-z0-9_-]` become `_`, and names over 128 chars are dropped (the API limit). MCP prompts appear as `/server:prompt` or `/mcp__server__prompt`. |
| Codex | Tools are keyed per server in config (`enabled_tools`). The internal model-facing name is **[unverified]**. |
| Hooks/permissions | Claude, Codex and Gemini all match on the namespaced tool name with regex matchers (`mcp__memory__.*`). |

**Recommendation:** adopt Claude Code's `mcp__<server>__<tool>` exactly. Existing hook matchers, permission rules, skill `allowed-tools` lists and agent `tools:` lists then work unchanged. Enforce the 64-char OpenAI function-name limit (`^[a-zA-Z0-9_-]{1,64}$`) with a deterministic hash-truncation fallback, since many OpenAI-compatible servers enforce it. **[unverified: whether llama.cpp/LM Studio enforce 64]**

### 2.3 Many tools vs a small context (critical for a 49K local model)

What the ecosystem does:
- **Claude Code tool search** is on by default. MCP tools are *deferred* and found via a `ToolSearch` tool (`ENABLE_TOOL_SEARCH=true|false|auto|auto:N`). `auto` loads tools upfront until they exceed 10% of context. Per-server `alwaysLoad` and per-tool `_meta["anthropic/alwaysLoad"]` exempt tools. It relies on Anthropic API server-side `defer_loading` plus `tool_reference` blocks, and Claude Code falls back to upfront loading when a gateway rejects them. Output is capped by `MAX_MCP_OUTPUT_TOKENS`, and results over 50K chars spill to a file.
- **OpenAI Responses `tool_search`** (https://developers.openai.com/api/docs/guides/tools-tool-search) uses `defer_loading: true` on functions or MCP servers, plus namespaces. It has hosted and `execution: "client"` modes, and is gpt-5.4+ only.
- **Codex** uses per-server `enabled_tools` / `disabled_tools` allowlists and lazy start-up.
- **Goose** uses `available_tools` allowlists.
- **Skills** themselves are progressive disclosure: about 100 tokens of metadata per skill, the body loaded on activation, and resources on demand.

**Local models cannot use server-side tool search**, so the harness must implement it client-side and provider-agnostically:
1. Keep a fixed **core tool set** (read, write, edit, shell, grep/glob, plus `tool_search` and `skill`) always loaded. Order it deterministically to protect the llama.cpp/LM Studio prompt cache.
2. Represent every other MCP tool in the system prompt as a **one-line catalogue entry** (`mcp__github__create_issue — Create an issue`), or by server name only when there are many.
3. Give the model a **`tool_search(query)`** tool. It uses BM25 or regex over names and descriptions, and optionally a small embedding model. It returns full JSON schemas and *activates* those tools for the following turns. This mirrors Claude's ToolSearch / OpenAI client-executed tool_search, so for hosted models with native support the harness can pass through `defer_loading`.
4. Budget it: an `auto:N%` threshold like Claude Code, a per-tool output cap, and spill-to-file for large results.
5. Honour `alwaysLoad` (server config) and `_meta["anthropic/alwaysLoad"]` so existing server configs behave the same way.
6. Strip `outputSchema`, long descriptions and examples for the local profile, and simplify JSON Schema. Qwen-class models handle flat schemas better. **[engineering judgement]**

---

## 3. Agent Skills (`SKILL.md`)

Spec: https://agentskills.io/specification (repo: https://github.com/agentskills/agentskills). Originated at Anthropic and published as an open standard. Governance is open on GitHub. **[unverified: whether it has moved under AAIF; the AAIF Aug 2026 blog links it separately]**

**Format:**
- A directory `skill-name/` containing `SKILL.md`, with optional `scripts/`, `references/` and `assets/`.
- YAML frontmatter fields:
  - `name` (required): ≤64 chars, `[a-z0-9-]`, no leading, trailing or double hyphens, and **must match the directory name**.
  - `description` (required): ≤1024 chars. Says what the skill does and when to use it.
  - Optional: `license`, `compatibility` (≤500 chars), `metadata` (a string→string map) and `allowed-tools` (space-separated, experimental, e.g. `Bash(git:*) Read`).
- Progressive disclosure: metadata is about 100 tokens per skill at start-up. The body is loaded on activation (<5000 tokens recommended, under 500 lines). Referenced files are loaded on demand, one level deep.
- Validator: `skills-ref validate ./my-skill`.

**Claude Code extensions** to the frontmatter: `disable-model-invocation`, `user-invocable`, `argument-hint`, `model`, `context: fork`, `agent`, `hooks`, and `$ARGUMENTS` substitution. **[unverified this pass, from memory]** Skills double as slash commands in Claude Code, and `commands/*.md` is legacy.

**Adoption and discovery paths (verified):**
- **opencode** (https://opencode.ai/docs/skills/) reads `.opencode/skills`, **`.claude/skills`**, **`.agents/skills`** and the global `~/.config/opencode/skills`, `~/.claude/skills` and `~/.agents/skills`. It walks up to the filesystem root and exposes skills through a `skill` tool (`{"id": …}`).
- **Goose** (https://goose-docs.ai/docs/guides/context-engineering/using-skills) recommends `.agents/skills/` and `~/.agents/skills/`, and also reads `.goose/skills/`, `.claude/skills/` and `~/.claude/skills/`.
- **Codex** uses `skills/<name>/SKILL.md` in plugins and invokes them explicitly with `$skill-name`.
- **Gemini CLI / Antigravity** supports `skills/` in extensions.
- **Claude Code / Claude apps** were the originator.
- Also listed on the AGENTS.md and agentskills showcase pages: VS Code/Copilot, Cursor, Kiro (via Agent Plugins), Docker Agent and Cloudflare Agents. **[showcase page did not render its list]**

`.agents/skills/` is the emerging vendor-neutral location, and `.claude/skills/` is the compatibility location everyone also reads.

---

## 4. AGENTS.md

https://agents.md is plain Markdown with no required schema or frontmatter.
- The **nearest file in the directory tree wins**, and explicit user prompts override it.
- Stewarded by the **Agentic AI Foundation (Linux Foundation)**. It was a founding AAIF project (9 Dec 2025) alongside MCP and goose: https://www.linuxfoundation.org/press/linux-foundation-announces-the-formation-of-the-agentic-ai-foundation
- Over 60k repos use it. Listed supporters include Codex, Jules, Factory, Aider, goose, opencode, Zed, Warp, VS Code, Devin, Junie, Amp, Cursor, RooCode, Gemini CLI, Kilo Code, Copilot coding agent, Windsurf and Augment.
- Claude Code reads `CLAUDE.md`, not AGENTS.md natively. **[unverified whether this changed in late 2026]** The convention is a symlink or an `@AGENTS.md` import.

**Harness behaviour:**
- Load `AGENTS.md` hierarchically: global `~/.config/<harness>/AGENTS.md`, then the repo root, then nested directories, injected when files in those directories are touched.
- Fall back to `CLAUDE.md` / `GEMINI.md` when no AGENTS.md exists.
- Budget it carefully, because 49K context means instruction files must be trimmed or summarised.

---

## 5. Plugin and marketplace systems

### 5.1 Claude Code plugins (largest corpus)

Reference: https://code.claude.com/docs/en/plugins-reference

**Layout**, all at the plugin root except the manifest:
```
plugin/
├── .claude-plugin/plugin.json   # optional; only "name" required
├── skills/<name>/SKILL.md       # preferred
├── commands/*.md                # legacy slash commands
├── agents/*.md                  # subagents (frontmatter: name, description, tools, model)
├── hooks/hooks.json             # {"hooks": {Event: [...]}}
├── .mcp.json                    # {"mcpServers": {...}}  (also .mcpb/.dxt bundles)
├── .lsp.json                    # LSP servers
├── output-styles/, themes/, workflows/, monitors/monitors.json
├── bin/                         # added to Bash PATH
└── scripts/
```

**Manifest fields:** `name` (kebab-case, namespaces every component as `plugin:component`), `displayName`, `version`, `description`, `author`, `homepage`, `repository`, `license`, `keywords`, `defaultEnabled`, `engines`, `dependencies`, `network.hosts`, `userConfig` (typed prompts; `sensitive` values go to the keychain), `channels`, and component path overrides.

**Variables:**
- `${CLAUDE_PLUGIN_ROOT}`, `${CLAUDE_PLUGIN_DATA}` (persistent across updates) and `${CLAUDE_PROJECT_DIR}`.
- `${user_config.KEY}`, plus `CLAUDE_PLUGIN_OPTION_<KEY>` in hook environments.

**Marketplace:** `.claude-plugin/marketplace.json` in a git repo, listing plugin entries with `source` (relative path, GitHub, git URL, etc.).
- Install with `/plugin marketplace add owner/repo` then `/plugin install name@marketplace`.
- Enabled state lives in `enabledPlugins` in `settings.json`.
- Validate with `claude plugin validate`.

### 5.2 Codex plugins (OpenAI)

Reference: https://developers.openai.com/codex/plugins/build/
- `.codex-plugin/plugin.json` is the "compatibility manifest". The **preferred format is now the portable root `plugin.json` (Agent Plugins)**, with OpenAI-specific data under `extensions["com.openai"]` (interface, `apps` → `.app.json`, hooks, `onboardingSkill`).
- Components: `skills/<name>/SKILL.md`, `.mcp.json` (legacy) or `mcp.json` (portable, `type` required), and `hooks/hooks.json`.
- Hook commands get `PLUGIN_ROOT` / `PLUGIN_DATA` **and `CLAUDE_PLUGIN_ROOT` / `CLAUDE_PLUGIN_DATA`** "so existing plugin hooks still work".
- Marketplaces live at `.agents/plugins/marketplace.json` (repo) or `~/.agents/plugins/marketplace.json`. Entries have `source` types `local|url|git-subdir|npm`, plus `policy` and `category`. Codex **also reads `.claude-plugin/marketplace.json`** as "legacy-compatible".
- "OpenAI also accepts legacy and Claude-compatible manifests."
- CLI: `codex plugin marketplace add owner/repo [--ref] [--sparse]`. Config: `[plugins."name@marketplace"] enabled = false`.

### 5.3 Agent Plugins 1.0 (new cross-vendor package spec)

https://agent-plugins.org. Guide: https://vercel.com/kb/guide/agent-plugins.md. AAIF commentary: https://aaif.io/blog/from-skills-and-tools-to-portable-agent-plugins (6 Aug 2026).
- TSC from **Amazon, Cursor, Microsoft, OpenAI and Vercel**. It is independently governed, **not** an AAIF project.
- Listed compatible clients: VS Code, Cursor, GitHub Copilot, OpenAI Codex and Kiro. **Claude Code is not a launch client.** Vercel's `npx plugins add` CLI reportedly translates packages into Claude's native plugin format. **[secondary source]**
- Layout:
  ```
  my-plugin/
  ├── plugin.json          # required: "$schema" + "name"; optional version, description, author, license, keywords, extensions
  ├── skills/<name>/SKILL.md
  ├── mcp.json             # mcpServers with explicit type: stdio | streamable-http | sse
  └── com.example.client/  # reverse-DNS client-specific dir (e.g. hooks)
  ```
- The schema is at `https://agent-plugins.org/schemas/1.0.0/plugin.schema.json`.
- v1 covers **only skills and MCP**. Hooks, agents, commands, distribution, install and permissions are client-specific, by design.
- Broken components are skipped without failing the whole plugin.
- Critiques: "Packaged, But Not Portable" (arXiv 2609.23809), and TheNewStack on portability gaps (secrets, client capabilities).

### 5.4 Gemini CLI extensions, now Antigravity plugins

Reference: https://geminicli.com/docs/extensions/reference/
- **Gemini CLI was replaced by Antigravity CLI** (`agy`) for free and consumer tiers on 18 Jun 2026: https://developers.googleblog.com/an-important-update-transitioning-gemini-cli-to-antigravity-cli/
  - Extensions are now called "Antigravity plugins".
  - Skills, hooks and subagents carry over.
  - Secondary sources describe an `agy plugin import gemini` command. **[unverified]**
- Gemini format: `gemini-extension.json` (`name`, `version`, `description`, `mcpServers`, `contextFileName`, `excludeTools`, `settings[]` with `envVar`/`sensitive`, `themes`, `plan`).
- Directories: `commands/*.toml` (nested folders give `/ns:cmd`), `skills/`, `agents/*.md`, `hooks/hooks.json` and `policies/*.toml`.
- Variables: `${extensionPath}`, `${workspacePath}` and `${/}`.
- Install with `gemini extensions install <github-url|path>` or `link`. No documented Claude compatibility, beyond a `CLAUDE_PROJECT_DIR` alias in hooks.

### 5.5 opencode plugins

Reference: https://opencode.ai/docs/plugins/
- **Code plugins** (JS/TS modules) are listed in an `opencode.json` `plugins` array (npm, git or local dirs), or auto-loaded from `.opencode/plugins/` and `~/.config/opencode/plugins/`. Managed with `opencode plugin add|list|update|remove`.
- Hook API names: `tool.execute.before/after`, `session.*`, `permission.ask`, `chat.params`, `shell.env`. **[unverified: the "build a plugin" page 404'd and these names are from memory]**
- Not a declarative package format, so it cannot be cross-loaded. Skills (`.claude/skills`, `.agents/skills`) are the interoperable layer.

### 5.6 Goose extensions

- Goose's "extensions" are essentially **MCP servers** (`stdio` / `streamable_http`) plus `builtin`/`platform` extensions in `config.yaml`.
- Recipes are YAML workflow files, and they can be bound to `slash_commands`.
- Skills come from `.agents/skills`.
- goose is an AAIF project (repo `aaif-goose/goose`) and is also an ACP agent and client. **[partially verified]**

### 5.7 Cross-harness compatibility, summarised

| Artifact | Claude Code | Codex | Agent Plugins clients | Gemini/Antigravity | opencode | Goose |
|---|---|---|---|---|---|---|
| `SKILL.md` | ✔ | ✔ | ✔ | ✔ | ✔ (reads `.claude/skills`) | ✔ (reads `.claude/skills`) |
| `mcpServers` JSON | ✔ `.mcp.json` | ✔ `.mcp.json` / `mcp.json` (TOML for user config) | ✔ `mcp.json` | ✔ (in manifest) | own key | YAML |
| `.claude-plugin/` manifest | native | **accepted (legacy)** | ✘ (translated by `npx plugins`) | ✘ | ✘ | ✘ |
| `.claude-plugin/marketplace.json` | native | **read** | ✘ | ✘ | ✘ | ✘ |
| `hooks/hooks.json` (Claude shape) | native | ✔ similar shape, `CLAUDE_PLUGIN_ROOT` set | client ext. | ✔ similar | ✘ (JS) | ✘ |
| `agents/*.md` subagents | native | ✘ | ✘ | ✔ (preview) | own format | ✘ |
| AGENTS.md | via CLAUDE.md | ✔ | n/a | ✔ (config) | ✔ | ✔ |

**Conclusion:** the de-facto interop surface is **Skills + MCP JSON + Claude-shaped hooks**. The *package* level is split between Claude's `.claude-plugin/` and the new portable root `plugin.json`, and Codex reads both. A new harness that loads both covers nearly all published plugins.

---

## 6. Hooks

### Claude Code

Reference: https://code.claude.com/docs/en/hooks. This is the reference implementation.

**Events:**
- Session lifecycle: `SessionStart`, `SessionEnd`, `Setup`.
- Prompts: `UserPromptSubmit`, `UserPromptExpansion`.
- Tools: `PreToolUse`, `PermissionRequest`, `PermissionDenied`, `PostToolUse`, `PostToolUseFailure`, `PostToolBatch`.
- Agents and tasks: `SubagentStart`, `SubagentStop`, `Stop`, `StopFailure`, `TaskCreated`, `TaskCompleted`, `TeammateIdle`.
- Compaction: `PreCompact`, `PostCompact`.
- Environment changes: `InstructionsLoaded`, `ConfigChange`, `CwdChanged`, `FileChanged`, `DirectoryAdded`, `WorktreeCreate`, `WorktreeRemove`, `PreModelSwitch`, `PostModelSwitch`.
- Other: `Notification`, `MessageDisplay`, `Elicitation`, `ElicitationResult`, `PreSkillShellCommand`.

**Config shape:** `{"hooks": {Event: [{"matcher": "Edit|Write" | regex, "hooks": [{"type": "command"|"http"|"mcp_tool"|"prompt"|"agent", "command", "args", "timeout", "if": "Bash(git *)", "async", "onFailure"}]}]}}`.

**Input** is JSON on stdin (or the POST body for `http` hooks):
- Common fields: `session_id`, `transcript_path`, `cwd`, `permission_mode`, `hook_event_name`, `agent_id`, `agent_type`.
- Tool events add `tool_name`, `tool_input` and `tool_use_id`. `PostToolUse` adds `tool_response` and `duration_ms`.
- `SessionStart.source` is one of `startup|resume|clear|compact|fork`.
- `UserPromptSubmit` adds `prompt`.
- `Stop` adds `stop_hook_active`. **[the Codex docs confirm this field; the Claude section was truncated]**

**Exit codes:** `0` means OK, and stdout is parsed as JSON if it is a JSON object, otherwise used as context on some events. `2` means block, with stderr as the reason. Anything else is a non-blocking error.

**JSON output:**
- Universal fields: `continue`, `stopReason`, `systemMessage`, `suppressOutput`.
- `decision: "block"` with `reason`.
- `hookSpecificOutput`: `{hookEventName, permissionDecision: allow|deny|ask|defer, permissionDecisionReason, updatedInput, additionalContext, updatedToolOutput}`.
- When hooks disagree, precedence is deny > defer > ask > allow.

### Codex

Reference: https://learn.chatgpt.com/docs/hooks. **Near-clone of Claude's.**
- Events: `PreToolUse`, `PermissionRequest`, `PostToolUse`, `PreCompact`, `PostCompact`, `UserPromptSubmit`, `SubagentStart`, `SubagentStop`, `Stop`, `SessionStart`, `SessionEnd`, `PreModelRequest`, `PostModelRequest`, `Interrupt`.
- Config: `hooks.json` (system, user, `.codex/`, or a plugin) or `[hooks]` in `config.toml`. Handler types are `command` and `mcp_tool`.
- Same stdin fields (`session_id`, `transcript_path`, `cwd`, `hook_event_name`, `tool_name`, `tool_input`, `tool_response`, `stop_hook_active`, …).
- Same exit-2 rule and the same `hookSpecificOutput.permissionDecision` / `updatedInput` / `additionalContext`. `ask` is not supported yet.
- Hooks need explicit user trust via `/hooks`.

### Gemini CLI

Reference: https://geminicli.com/docs/hooks/
- Events: `SessionStart`, `SessionEnd`, `BeforeAgent`, `AfterAgent`, `BeforeModel`, `AfterModel`, `BeforeToolSelection`, `BeforeTool`, `AfterTool`, `PreCompress`, `Notification`.
- Same matcher/hooks nesting. Only `command` handlers. The timeout is in ms.
- Exit 2 blocks, and the JSON `decision` uses `deny`/`allow`.
- Sets `CLAUDE_PROJECT_DIR` as an alias.

### opencode

In-process JS hooks (`tool.execute.before/after`, …). **[unverified]**

**Takeaway:** the Claude/Codex hook contract is the de-facto standard. Implement it verbatim for the core events. Gemini's `BeforeTool`/`AfterTool` names can be mapped as aliases if desired.

---

## 7. Editor, agent and model protocols

### 7.1 Agent Client Protocol (ACP)

https://agentclientprotocol.com. Built by Zed and JetBrains, Apache-2.0, and modelled on LSP.
- JSON-RPC 2.0 over **stdio**, with the agent as a subprocess of the editor. HTTP/WebSocket remote support is still a work in progress.
- **Agent methods:** `initialize`, `authenticate`, `session/new`, `session/prompt`, `session/cancel` (a notification), and optionally `session/load`, `session/set_mode` and `logout`.
- **Client methods:** `session/request_permission`, `fs/read_text_file`, `fs/write_text_file`, `terminal/create|output|wait_for_exit|kill|release` and `elicitation/create`.
- **Streaming:** `session/update` notifications carry message chunks, tool calls, diffs and plans.
- It reuses MCP JSON types. `session/new` passes the editor's MCP server list to the agent. **[unverified: param name `mcpServers` from memory]**
- An **ACP Registry** went live on 28 Jan 2026 (https://zed.dev/blog/acp-registry, https://blog.jetbrains.com/ai/2026/01/acp-agent-registry/) and is integrated into JetBrains IDEs and Zed. Cursor joined in Mar 2026, and about 50 agents existed by mid-2026. **[secondary]**
- SDKs exist in TS, Rust, Python and Kotlin. **[unverified list]**

**For the harness:** implement an `--acp` mode in which the harness is an ACP *agent*. That buys Zed, JetBrains and Neovim integration with no editor-specific code. The internal event bus should map 1:1 onto `session/update` from day one.

### 7.2 A2A (Agent2Agent)

https://a2a-protocol.org/latest/specification/. Version **1.0.0**, with JSON-RPC, gRPC and HTTP+JSON bindings and an `A2A-Version` header.
- Uses Agent Cards (`/.well-known/agent-card.json`; **[path not re-verified]**) and Tasks (send, stream, get, list, cancel, subscribe, push config).
- **Joined AAIF in Aug 2026.**
- Relevant for remote multi-agent delegation, not for a local coding harness v1.

### 7.3 Model-side APIs

**OpenAI Chat Completions** (`/v1/chat/completions`) is the universal denominator. LM Studio, llama.cpp (`--jinja` is on by default for tool calling), vLLM, Ollama, OpenRouter and most providers support it.
- llama.cpp returns reasoning in `message.reasoning_content` (`--reasoning-format auto|deepseek|deepseek-legacy`): https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md

**OpenAI Responses** (`/v1/responses`) is OpenAI's primary API, with stateful items, reasoning items, hosted tools, `tool_search` and MCP connectors.
- **Open Responses** (https://www.openresponses.org/) is the open spec based on it.
- **LM Studio** serves `/v1/responses` (since 0.3.29) and is Open Responses-compatible since 0.3.39 (Jan 2026): https://lmstudio.ai/blog/openresponses
- **llama.cpp `llama-server`** now lists `/v1/responses` **and Anthropic-compatible `/v1/messages`** in its features (README, Nov 2026). The completeness of either is **[unverified]**.

**Anthropic Messages** (`/v1/messages`) is needed for Claude: prompt caching, extended thinking blocks, and server-side tool search (`defer_loading`, `tool_reference`).

**Recommendation:** use an internal provider-neutral message and tool IR, with adapters for (1) Chat Completions, the default for local models, (2) Anthropic Messages, and (3) Responses in v1.x. Do not depend on hosted-only features like server tool search, hosted MCP or `previous_response_id` state. The harness must own state, tool search and MCP execution itself so local models get parity.

---

## 8. Recommendation

### 8.1 Implement natively in v1

1. **MCP client:**
   - Use the official SDK: Python `mcp>=2.3` (`Client`) or TS `@modelcontextprotocol/client@^2.4`.
   - Speak **2026-07-28 with automatic fallback to the 2025-11-25 handshake**, which the SDKs negotiate.
   - Transports: stdio and Streamable HTTP. Legacy SSE stays a read-only compatibility fallback.
   - Features: tools (including `structuredContent` and annotations as hints), resources (exposed via `@`-mention or a `read_resource` tool), prompts (as `/server:prompt` slash commands), MRTR / elicitation surfaced as a UI prompt, and OAuth (CIMD with a DCR fallback, plus `iss` validation).
   - Skip Sampling and Roots, both deprecated. Pass the cwd as config instead.
2. **Client-side tool search and deferred loading** as described in §2.3, with `tool_search` and a catalogue in the prompt, `alwaysLoad` honoured, `auto:N%` thresholds, output caps and spill-to-file. This is the single most important feature for a 49K local model.
3. **Claude-compatible MCP config:**
   - Read `mcpServers` JSON from `.mcp.json` (project, with an approval prompt), `~/.config/<h>/mcp.json` (user) and plugin `mcp.json` / `.mcp.json`.
   - Support `${VAR}` and `${VAR:-default}` expansion.
   - Tool names use the `mcp__server__tool` format.
   - Add a `harness mcp import` that pulls from `~/.claude.json`, Codex `config.toml`, Cursor/VS Code `mcp.json`, and Goose `config.yaml`.
4. **Agent Skills:**
   - Follow the spec exactly, with a `skill` tool plus a metadata catalogue.
   - Discovery paths: `.agents/skills`, `.claude/skills`, `~/.agents/skills`, `~/.claude/skills`, our own `~/.config/<h>/skills`, and plugin `skills/`.
   - Tolerate the Claude frontmatter extras (`disable-model-invocation`, `argument-hint`, `allowed-tools`) and treat skills as slash commands.
5. **AGENTS.md**, hierarchical, with a `CLAUDE.md` / `GEMINI.md` fallback and a token budget.
6. **Hooks, using the Claude/Codex contract verbatim** for `SessionStart`, `SessionEnd`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, `Stop`, `SubagentStart`, `SubagentStop`, `PreCompact` and `Notification`.
   - Handler types `command` (shell and exec form) and `http`.
   - Same stdin JSON, exit-2 semantics and `hookSpecificOutput` fields.
   - Set **both** `HARNESS_PLUGIN_ROOT` and `CLAUDE_PLUGIN_ROOT` / `CLAUDE_PLUGIN_DATA` / `CLAUDE_PROJECT_DIR`, as Codex does.
   - Require trust before project or plugin hooks run.
7. **Plugin loader for both package formats** (see §8.3), plus marketplaces: read `.claude-plugin/marketplace.json` and `.agents/plugins/marketplace.json` from git repos or local paths.
8. **Model side:** Chat Completions adapter (primary, local) and Anthropic Messages adapter, behind a neutral IR.

### 8.2 Later (v1.x / v2)

- **ACP agent mode** (`--acp`), in v1.x. It is high value, and the event bus should be designed for it now.
- **Responses / Open Responses adapter**, for OpenAI reasoning models, hosted `tool_search` passthrough, and the LM Studio Responses endpoint.
- **Claude subagent `agents/*.md`** and **`commands/*.md`** loading. Cheap to add, but they depend on the harness having subagents.
- **MCP Tasks extension**, needed for long-running tools.
- **MCP Apps** extension, as UI resources (TUI-limited).
- **MCP Registry** search and install, once v1 GA ships.
- **Exposing the harness itself as an MCP server**, in the manner of `claude mcp serve`.
- **A2A**, for remote delegation, low priority.
- Hook types `prompt`/`agent`/`mcp_tool`, plus the long tail of Claude events (`FileChanged`, `ConfigChange`, worktrees, …).
- LSP servers (`.lsp.json`) from plugins.
- Ignore Claude-only items such as output styles, themes, monitors, workflows and channels. Log and skip them, as Agent Plugins does.

### 8.3 Proposed plugin package layout

Our canonical format **is Agent Plugins 1.0**, and the harness's own extras go in a reverse-DNS namespace. The loader **also accepts Claude Code plugins unchanged**.

```
my-plugin/
├── plugin.json                    # Agent Plugins 1.0: {"$schema": ".../1.0.0/plugin.schema.json",
│                                  #   "name", "version", "description", "author", "license",
│                                  #   "extensions": {"dev.<harness>": {...}}}
├── skills/<skill-name>/SKILL.md   # Agent Skills spec (portable)
│        ├── scripts/ references/ assets/
├── mcp.json                       # {"mcpServers": {name: {"type": "stdio"|"streamable-http", ...}}}
├── hooks/hooks.json               # Claude/Codex-shaped hooks (de-facto standard; outside AP core)
├── agents/*.md                    # Claude-format subagents (v1.x)
├── commands/*.md                  # legacy slash commands (v1.x)
├── bin/                           # optional: added to shell-tool PATH
├── assets/                        # icons etc.
├── dev.<harness>/                 # harness-specific extras (AP reverse-DNS dir), e.g. model profiles,
│   └── ...                        #   local-model tool-schema simplifications, tool-search hints
└── .claude-plugin/plugin.json     # OPTIONAL dual manifest so the same package installs in Claude Code
```

**Loader resolution order:**
1. Root `plugin.json` (Agent Plugins) wins.
2. Otherwise use `.claude-plugin/plugin.json`.
3. Otherwise use `.codex-plugin/plugin.json`.
4. Otherwise infer from the standard dirs, as Claude does with no manifest.

**MCP resolution:**
- Merge `mcp.json` then `.mcp.json`, with later names winning.
- An entry without `type` defaults to `stdio` only in the Claude-legacy path.

**Variables:** expand `${PLUGIN_ROOT}`, `${PLUGIN_DATA}`, `${CLAUDE_PLUGIN_ROOT}`, `${CLAUDE_PLUGIN_DATA}`, `${CLAUDE_PROJECT_DIR}`, `${user_config.KEY}` and `${extensionPath}`, the last for Gemini-converted extensions.

**Namespacing:** use `plugin-name:component` for skills, commands and agents, and `mcp__plugin_<plugin>_<server>__<tool>` for plugin MCP tools. This matches Claude, so existing matchers keep working.

**`userConfig`:** support Claude's `userConfig` schema, storing sensitive values in the OS keychain.

**Unknown components:** skip them with a warning and never fail the whole plugin.

**Install sources:**
- A local path.
- A git URL or `owner/repo` (with `--ref`).
- A marketplace (`.claude-plugin/marketplace.json` or `.agents/plugins/marketplace.json`).
- Later, npm.

**State:** keep it in `~/.config/<harness>/plugins/{cache,data}/` with an `enabledPlugins` map in settings, the same shape as Claude.

**Result:** one loader runs native Agent Plugins packages (Codex, Cursor and VS Code ecosystem), existing **Claude Code plugins and marketplaces** (skills, MCP and hooks in v1; agents and commands in v1.x), bare skill folders, and bare MCP configs. Nothing proprietary is invented. Our own extras sit only under `extensions["dev.<harness>"]` and the `dev.<harness>/` folder.
