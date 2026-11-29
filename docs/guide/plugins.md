# Plugins

A plugin bundles skills, MCP servers, hooks, slash commands and subagents. ATROX
reads three layouts with one loader: Agent Plugins 1.0, Claude Code
(`.claude-plugin/`) and Codex (`.codex-plugin/`). Components are namespaced
`plugin:component`, and `${CLAUDE_PLUGIN_ROOT}` and the related variables are set,
so existing plugins work.

## Installing

```bash
atrox plugin install ./my-plugin                       # a directory
atrox plugin install https://github.com/owner/repo.git#v1.2.0   # a git URL (#branch, #tag or #commit)
atrox plugin install github:owner/repo
atrox plugin install review-kit@my-market              # from an added marketplace
atrox plugin install ./my-plugin --set api_url=https://...      # a value for a plugin option
```

Installing needs a terminal: ATROX shows **every** component the plugin adds (skills,
MCP servers with their commands, hooks, commands, agents) and asks. The whole tree is
pinned by hash. Nothing updates on its own:

```bash
atrox plugin list                  # (--json)
atrox plugin update NAME           # fetch again, show what changed, ask
atrox plugin disable NAME | enable NAME | remove NAME
```

A plugin whose files change after installation stays off until `atrox plugin update`
is approved. Git fetches are bounded by `[plugins] clone_timeout_s`, `clone_max_mb`
and `clone_max_files`.

## Marketplaces

A marketplace is a catalogue of plugins (`.claude-plugin/marketplace.json` or
`.agents/plugins/marketplace.json`):

```bash
atrox plugin marketplace add https://github.com/owner/plugins.git   # or a directory; again: refresh
atrox plugin marketplace list
atrox plugin marketplace remove NAME
```

## What each component does in ATROX

| Component | Behaviour |
|---|---|
| Skills | Listed like your own skills, as `plugin:skill`. |
| MCP servers | Started like yours, re-checked against the pinned tree before every start. |
| Hooks | Run after your own hooks while the plugin is unchanged. |
| Slash commands | Complete in the TUI as `/plugin:command`. The rendered prompt is sent fenced as the plugin's text, and the session is marked tainted. |
| Subagents | Run only if every tool they list is read-only; reached through the deferred `agent` tool, with a fresh context and the same read-only gate as `explore`. Their reports taint the session. Turn them off with `[plugins] agents = false`. |

Sensitive option values are kept in `~/.atrox/plugins/secrets/` (owner-only), not in
the install record. More: [PERMISSIONS.md](../PERMISSIONS.md#the-explore-helper).
