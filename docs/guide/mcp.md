# MCP servers

ATROX is a [Model Context Protocol](https://modelcontextprotocol.io) client: stdio and
Streamable HTTP servers, tools, resources, prompts, user-input requests and OAuth.
Web search and fetch, issue trackers and databases come in this way rather than as
built-in tools.

## Configuring servers

The format is the Claude-compatible `mcpServers` JSON. Your own servers go in
`~/.atrox/mcp.json`:

```json
{
  "mcpServers": {
    "files":  {"command": "uvx", "args": ["mcp-server-files", "${HOME}"],
               "env": {"LOG": "${LOG_LEVEL:-warn}"}},
    "issues": {"type": "http", "url": "https://mcp.example.com/mcp",
               "headers": {"Authorization": "Bearer ${ISSUES_TOKEN}"},
               "alwaysLoad": true},
    "old":    {"command": "old-server", "disabled": true}
  }
}
```

- `command` makes a stdio server (`args`, `env`, `cwd`); `type: "http"` or a `url`
  makes a Streamable HTTP server (`headers`, optional `oauth`). The retired HTTP+SSE
  transport is not supported.
- `${VAR}` and `${VAR:-default}` are expanded from the environment.
- `alwaysLoad` keeps the server's tools in the prompt; `disabled` keeps the
  definition without starting it; `startupTimeoutSec` / `toolTimeoutSec` override
  the time limits.

Copy servers you already set up elsewhere:

```bash
atrox mcp import claude --dry-run     # also: codex, cursor, goose, lmstudio
atrox mcp import claude
```

## Project servers need approval

A project's `.mcp.json` (shared with Claude Code) and `.atrox/mcp.json` can start
arbitrary commands on your machine, so a project server runs only after you approve
**that exact definition**. The approval is pinned to a fingerprint of the command,
arguments, environment, working directory, URL, headers and OAuth settings, kept
outside the project; any change needs approval again.

```bash
atrox mcp list                 # every server and its state (--probe: connect and count tools)
atrox mcp trust                # what waits for approval, with the definition each would pin
atrox mcp trust NAME           # approve one (--all: every waiting server)
atrox mcp trust NAME --fingerprint FP   # approve without a prompt (scripts)
atrox mcp trust --revoke NAME
atrox mcp login NAME           # complete a server's OAuth sign-in
```

`atrox mcp trust NAME` asks for confirmation on a terminal. Without one (a script,
CI), it refuses unless you pass `--fingerprint` with the fingerprint that
`atrox mcp trust` printed for that server; the approval is refused if the definition
is no longer that one.

In the TUI: `/mcp` and `/mcp approve NAME`.

Each tool's definition is hashed as well. When a server changes a tool's description
or schema, that tool is disabled until you approve the change
(`atrox mcp trust --tool NAME`).

## How the model sees MCP tools

To keep a small model's context and the server's prompt cache intact, most MCP tools
are **deferred**: the prompt carries a one-line catalogue, the model finds a tool
with `tool_search` and runs it with `call_tool`. The tool list sent with each
request never changes during a session. Servers with at most three tools, servers
marked `alwaysLoad`, and tools matching `[tool_search] always_load` patterns are
loaded directly. Settings: `[tool_search]` and `[mcp]` in the
[reference](config-reference.md#tool_search).

## Safety

- stdio servers run **on the host** with your rights (not in the sandbox), with a
  reduced environment: the SDK's allowlist plus the configured `env`.
- Every MCP tool call is a built-in always-ask action (`builtin.outward-tool`) unless
  you allow the tool in your own `permissions.allow` (`mcp__github__get_*`).
- MCP tool output **taints** the session unless you list the tool in
  `permissions.trusted_sources`.
- Annotations such as `readOnlyHint` are hints and are not trusted.
