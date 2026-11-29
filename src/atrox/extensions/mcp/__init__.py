"""The MCP client of ATROX (``docs/DESIGN.md`` section 8).

Built on the official Python SDK (``mcp`` 2.x), which is imported nowhere else in
ATROX. Targets protocol ``2026-07-28`` and falls back to ``2025-11-25`` (and the
older handshake-era versions the SDK still speaks) per server.

* ``config`` / ``trust``: the Claude-compatible ``mcpServers`` format,
  ``${VAR:-default}`` expansion, user and project files; a project server runs
  only once the user has approved that exact definition (pinned by fingerprint).
* ``importers``: definitions from Claude Code, Codex, Cursor, Goose and LM Studio.
* ``lifecycle`` / ``connection``: one supervised connection per server, as a state
  machine with exponential-backoff restarts and a time limit on every request.
* ``manager``: all servers of a session; tools in a deterministic order, resources,
  prompts, status.
* ``tools``: each MCP tool as an ATROX tool named ``mcp__<server>__<tool>``, with
  a normalised argument schema and a hash of its definition.
* ``userinput`` / ``auth``: the protocols a front end implements to answer a
  server's questions and to take the user through OAuth.

The names below are the public API; import them from ``atrox.extensions.mcp``.
"""

from atrox.extensions.mcp._sdk import SdkSettings, sdk_session_factory
from atrox.extensions.mcp.auth import (
    FileTokenStorage,
    LoopbackOAuthHandler,
    OAuthCallback,
    OAuthHandler,
)
from atrox.extensions.mcp.config import (
    HttpServerConfig,
    LoadedMcpConfig,
    McpConfigProblem,
    McpServerConfig,
    OAuthSettings,
    PendingServer,
    StdioServerConfig,
    definition_fingerprint,
    expand_variables,
    load_mcp_config,
    parse_mcp_servers,
)
from atrox.extensions.mcp.connection import (
    ConnectionSettings,
    McpConnection,
    SessionContext,
    SessionFactory,
)
from atrox.extensions.mcp.errors import (
    McpAuthorizationError,
    McpCallError,
    McpConnectionLost,
    McpError,
    McpTimeout,
    McpUnavailable,
)
from atrox.extensions.mcp.importers import (
    IMPORT_SOURCES,
    ImportResult,
    ImportSource,
    SkippedServer,
    import_servers,
)
from atrox.extensions.mcp.lifecycle import (
    CONNECTION_TRANSITIONS,
    BackoffPolicy,
    ConnectionState,
    new_connection_machine,
)
from atrox.extensions.mcp.manager import (
    McpManager,
    McpPrompt,
    McpResource,
    ServerStatus,
    ToolProblem,
)
from atrox.extensions.mcp.model import (
    CallResult,
    ContentReference,
    McpSession,
    PromptArgument,
    PromptMessage,
    PromptResult,
    RemotePrompt,
    RemoteResource,
    RemoteTool,
    ResourceContent,
    ServerIdentity,
)
from atrox.extensions.mcp.naming import qualified_names, sanitize_name_part
from atrox.extensions.mcp.schema import normalize_input_schema
from atrox.extensions.mcp.tools import McpTool, definition_hash, tool_result
from atrox.extensions.mcp.trust import McpTrustStore
from atrox.extensions.mcp.userinput import UserInputHandler, UserInputRequest, UserInputResponse

__all__ = [
    "CONNECTION_TRANSITIONS",
    "IMPORT_SOURCES",
    "BackoffPolicy",
    "CallResult",
    "ConnectionSettings",
    "ConnectionState",
    "ContentReference",
    "FileTokenStorage",
    "HttpServerConfig",
    "ImportResult",
    "ImportSource",
    "LoadedMcpConfig",
    "LoopbackOAuthHandler",
    "McpAuthorizationError",
    "McpCallError",
    "McpConfigProblem",
    "McpConnection",
    "McpConnectionLost",
    "McpError",
    "McpManager",
    "McpPrompt",
    "McpResource",
    "McpServerConfig",
    "McpSession",
    "McpTimeout",
    "McpTool",
    "McpTrustStore",
    "McpUnavailable",
    "OAuthCallback",
    "OAuthHandler",
    "OAuthSettings",
    "PendingServer",
    "PromptArgument",
    "PromptMessage",
    "PromptResult",
    "RemotePrompt",
    "RemoteResource",
    "RemoteTool",
    "ResourceContent",
    "SdkSettings",
    "ServerIdentity",
    "ServerStatus",
    "SessionContext",
    "SessionFactory",
    "SkippedServer",
    "StdioServerConfig",
    "ToolProblem",
    "UserInputHandler",
    "UserInputRequest",
    "UserInputResponse",
    "definition_fingerprint",
    "definition_hash",
    "expand_variables",
    "import_servers",
    "load_mcp_config",
    "new_connection_machine",
    "normalize_input_schema",
    "parse_mcp_servers",
    "qualified_names",
    "sanitize_name_part",
    "sdk_session_factory",
    "tool_result",
]
